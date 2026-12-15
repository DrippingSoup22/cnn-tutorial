"""Training harness: seeds, one cached run, one experiment (all seeds, both label sets), summaries."""

import dataclasses
import hashlib
import inspect
import json
import re
import shutil
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import keras
import numpy
import pandas
import torch

from cnn_tutorial.data import DATA_DIR, build_data_loaders

LABEL_TYPES = ("coarse", "fine")
DEFAULT_RUNS_DIR = DATA_DIR / "runs"


@dataclasses.dataclass(frozen=True)
class RunResult:
    """One finished run: the kept model's validation scores, the per-epoch history and metadata."""

    experiment_name: str
    label_type: str
    seed: int
    fingerprint: str
    num_classes: int
    validation_loss: float
    validation_accuracy: float
    epochs_run: int
    median_seconds_per_epoch: float
    parameter_count: int
    history: dict[str, list[float]]
    keras_version: str
    torch_version: str
    date: str


@dataclasses.dataclass(frozen=True)
class ExperimentResult:
    """All runs of one experiment (every seed, both label types)."""

    experiment_name: str
    runs: tuple[RunResult, ...]

    def runs_for(self, label_type: str) -> tuple[RunResult, ...]:
        """Return the runs of one label type ("coarse" or "fine")."""
        return tuple(run for run in self.runs if run.label_type == label_type)

    def mean_validation_accuracy(self, label_type: str) -> float:
        """Return the mean over seeds of the final validation accuracy."""
        return statistics.fmean(run.validation_accuracy for run in self.runs_for(label_type))

    def std_validation_accuracy(self, label_type: str) -> float:
        """Return the sample standard deviation (ddof=1) over seeds; NaN with a single seed."""
        accuracies = [run.validation_accuracy for run in self.runs_for(label_type)]
        return statistics.stdev(accuracies) if len(accuracies) > 1 else float("nan")


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (through Keras) so a run is reproducible."""
    keras.utils.set_random_seed(seed)


class _EpochTimer(keras.callbacks.Callback):
    """Records the wall-clock seconds of every epoch."""

    def __init__(self):
        super().__init__()
        self.seconds_per_epoch = []

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds_per_epoch.append(time.perf_counter() - self._start)


def _build_fresh_model(build_model: Callable, num_classes: int) -> keras.Model:
    # clear_session resets Keras's layer-name counters ("conv2d_7"), which would otherwise
    # change model.to_json() (and so the fingerprint) depending on what was built before.
    keras.backend.clear_session()
    return build_model(num_classes)


def _callback_settings(callback) -> dict:
    """Class name plus the constructor arguments that are plain values (patience, factor, ...)."""
    settings = {"class": type(callback).__name__}
    for name in inspect.signature(type(callback).__init__).parameters:
        value = getattr(callback, name, None)
        if isinstance(value, (bool, int, float, str, type(None))):
            settings[name] = value
    return settings


def _compute_fingerprint(model, optimizer, loss, callbacks, epochs, batch_size, datasets) -> str:
    """Hash everything that defines a run except its seed."""
    # A default object repr contains a memory address, which differs between processes.
    transform_description = re.sub(r" at 0x[0-9a-fA-F]+", "", repr(datasets["train"].transform))
    definition = {
        "model": model.to_json(),
        "optimizer": optimizer.get_config(),
        "loss": loss.get_config() if hasattr(loss, "get_config") else str(loss),
        "callbacks": [_callback_settings(callback) for callback in callbacks],
        "epochs": epochs,
        "batch_size": batch_size,
        "training_transform": transform_description,
        "training_images": len(datasets["train"]),
    }
    encoded = json.dumps(definition, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_run_result(seed_dir: Path) -> RunResult:
    result = json.loads((seed_dir / "result.json").read_text())
    history = json.loads((seed_dir / "history.json").read_text())
    return RunResult(history=history, **result)


def train_one_run(
    experiment_name: str,
    label_type: str,
    seed: int,
    build_model: Callable[[int], keras.Model],
    build_optimizer: Callable[[], keras.optimizers.Optimizer],
    loss,
    build_callbacks: Callable[[], list],
    datasets: dict,
    epochs: int,
    batch_size: int = 128,
    retrain: bool = False,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    num_workers: int = 8,
) -> RunResult:
    """Train one model on one label type with one seed, or load the cached run.

    The model, optimizer and callbacks come from factories, so nothing leaks between runs, and
    the loaders are built here from the seed, so a seed's result does not depend on which other
    runs happened. Results are saved under runs_dir/experiment_name/label_type/seed_N/. The
    result is the validation score of the kept model (after any EarlyStopping restore), not the
    best epoch. A cached run is returned only if its fingerprint matches the definition given
    now; otherwise this raises an error instead of returning stale numbers.

    Args:
        experiment_name: folder name of the experiment.
        label_type: "coarse" or "fine".
        seed: seeds initialization, shuffling and augmentation.
        build_model: builds a fresh model given the number of classes.
        build_optimizer: builds a fresh optimizer.
        loss: a Keras loss object (stateless, so shared between runs).
        build_callbacks: builds a fresh list of callbacks.
        datasets: dict with "train", "validation" and "test" datasets (from build_datasets).
        epochs: number of epochs (early stopping may end sooner).
        batch_size: batch size of the loaders.
        retrain: train again and overwrite even if a cached run exists.
        runs_dir: folder holding all experiments.
        num_workers: workers of the training loader.

    Returns:
        The RunResult, with its history.
    """
    seed_dir = Path(runs_dir) / experiment_name / label_type / f"seed_{seed}"
    num_classes = datasets["train"].num_classes
    model = _build_fresh_model(build_model, num_classes)
    optimizer = build_optimizer()
    callbacks = build_callbacks()
    fingerprint = _compute_fingerprint(model, optimizer, loss, callbacks, epochs, batch_size, datasets)

    if (seed_dir / "result.json").exists() and not retrain:
        cached = _read_run_result(seed_dir)
        if cached.fingerprint != fingerprint:
            raise ValueError(
                f"The definition of experiment '{experiment_name}' ({label_type}, seed {seed}) changed "
                f"since it was run: pass retrain=True to overwrite it, or use a new experiment name."
            )
        return cached

    set_global_seed(seed)
    model = _build_fresh_model(build_model, num_classes)  # rebuilt after seeding: the seed fixes the weights
    loaders = build_data_loaders(datasets, batch_size=batch_size, num_workers=num_workers, seed=seed)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    timer = _EpochTimer()
    history = model.fit(
        loaders["train"],
        validation_data=loaders["validation"],
        epochs=epochs,
        shuffle=False,  # the DataLoader shuffles; Keras only warns about its own flag
        callbacks=callbacks + [timer],
        verbose=2,
    ).history
    validation_scores = model.evaluate(loaders["validation"], return_dict=True, verbose=0)
    del loaders  # stops the persistent workers

    result = RunResult(
        experiment_name=experiment_name,
        label_type=label_type,
        seed=seed,
        fingerprint=fingerprint,
        num_classes=num_classes,
        validation_loss=validation_scores["loss"],
        validation_accuracy=validation_scores["accuracy"],
        epochs_run=len(history["loss"]),
        median_seconds_per_epoch=statistics.median(timer.seconds_per_epoch),
        parameter_count=model.count_params(),
        history={name: [float(value) for value in values] for name, values in history.items()},
        keras_version=keras.__version__,
        torch_version=torch.__version__,
        date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )

    # Write into a temporary folder next to the final one and rename it at the end, so an
    # interrupted run never leaves a half result that looks finished.
    seed_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{seed_dir.name}_", dir=seed_dir.parent))
    try:
        model.save_weights(temporary_dir / "model.weights.h5")
        (temporary_dir / "history.json").write_text(json.dumps(result.history))
        summary = {key: value for key, value in dataclasses.asdict(result).items() if key != "history"}
        (temporary_dir / "result.json").write_text(json.dumps(summary, indent=2))
        shutil.rmtree(seed_dir, ignore_errors=True)  # only reached with retrain=True or a broken leftover
        temporary_dir.rename(seed_dir)
    except BaseException:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise
    return result


def run_experiment(
    experiment_name: str,
    build_model: Callable[[int], keras.Model],
    build_optimizer: Callable[[], keras.optimizers.Optimizer],
    loss,
    build_callbacks: Callable[[], list],
    datasets_by_label_type: dict[str, dict],
    epochs: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    batch_size: int = 128,
    retrain: bool = False,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    num_workers: int = 8,
) -> ExperimentResult:
    """Run (or load from the cache) every seed on both label sets.

    Args:
        experiment_name: folder name of the experiment.
        build_model, build_optimizer, loss, build_callbacks, epochs, batch_size, retrain,
            runs_dir, num_workers: as in train_one_run.
        datasets_by_label_type: maps "coarse" and "fine" to the dict from build_datasets.
        seeds: one run per seed and label type.

    Returns:
        An ExperimentResult with all runs.
    """
    runs = [
        train_one_run(
            experiment_name, label_type, seed, build_model, build_optimizer, loss, build_callbacks,
            datasets_by_label_type[label_type], epochs, batch_size, retrain, runs_dir, num_workers,
        )
        for label_type in LABEL_TYPES
        for seed in seeds
    ]
    return ExperimentResult(experiment_name, tuple(runs))


def load_weights_for_evaluation(
    experiment_name: str,
    label_type: str,
    seed: int,
    build_model: Callable[[int], keras.Model],
    runs_dir: Path = DEFAULT_RUNS_DIR,
) -> keras.Model:
    """Rebuild a model and load the weights saved by a run, e.g. for the final test evaluation.

    Args:
        experiment_name, label_type, seed: identify the run.
        build_model: the same factory the run used.
        runs_dir: folder holding all experiments.

    Returns:
        The model with the saved weights (not compiled).
    """
    seed_dir = Path(runs_dir) / experiment_name / label_type / f"seed_{seed}"
    result = _read_run_result(seed_dir)
    model = _build_fresh_model(build_model, result.num_classes)
    model.load_weights(seed_dir / "model.weights.h5")
    return model


def summarize_experiments(results: list[ExperimentResult]) -> pandas.DataFrame:
    """Tabulate experiments, one row each.

    Args:
        results: the experiments to show.

    Returns:
        A DataFrame indexed by experiment name with the mean and sample std over seeds of the
        coarse and fine validation accuracy, the parameter count per label type and the mean
        over runs of the median seconds per epoch.
    """
    rows = {}
    for result in results:
        row = {}
        for label_type in LABEL_TYPES:
            row[f"{label_type}_accuracy_mean"] = result.mean_validation_accuracy(label_type)
            row[f"{label_type}_accuracy_std"] = result.std_validation_accuracy(label_type)
        for label_type in LABEL_TYPES:
            row[f"{label_type}_parameters"] = result.runs_for(label_type)[0].parameter_count
        row["seconds_per_epoch"] = numpy.mean([run.median_seconds_per_epoch for run in result.runs])
        rows[result.experiment_name] = row
    return pandas.DataFrame.from_dict(rows, orient="index")
