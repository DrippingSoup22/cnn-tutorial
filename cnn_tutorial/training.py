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
import numpy as np
import pandas as pd
import torch

from cnn_tutorial.data import DATA_DIR, build_data_loaders

LABEL_TYPES = ("coarse", "fine")
DEFAULT_RUNS_DIR = DATA_DIR / "runs"


@dataclasses.dataclass(frozen=True)
class RunResult:
    """One finished run: the kept model's validation scores, the per-epoch history and metadata.

    Attributes:
        experiment_name: Name of the experiment folder.
        label_type: "coarse" or "fine".
        seed: Seed of the run.
        fingerprint: Hash of the run's definition (everything except the seed); see
            `train_one_run`.
        num_classes: Number of classes of the label type.
        validation_loss, validation_accuracy: Scores of the model that was kept, measured on the
            validation set after training (after any EarlyStopping restore). Not the best epoch.
        epochs_run: Epochs actually trained (early stopping may end before `epochs`).
        median_seconds_per_epoch: Median wall-clock seconds of an epoch, validation pass
            included. The first epoch also pays for the worker start-up, which the median hides.
        parameter_count: Weights of the model, trainable or not.
        history: Per-epoch values of every metric Keras logged ("loss", "accuracy", "val_loss",
            "val_accuracy", ...).
        keras_version, torch_version: Library versions the run used.
        date: UTC time the run finished, ISO 8601.
    """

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
    """All runs of one experiment (every seed, both label types).

    Attributes:
        experiment_name: Name of the experiment.
        runs: The runs, one per seed and label type.
    """

    experiment_name: str
    runs: tuple[RunResult, ...]

    def runs_for(self, label_type: str) -> tuple[RunResult, ...]:
        """Return the runs of one label type ("coarse" or "fine"), one per seed."""
        return tuple(run for run in self.runs if run.label_type == label_type)

    def mean_validation_accuracy(self, label_type: str) -> float:
        """Return the mean over seeds of the kept model's validation accuracy for a label type."""
        return statistics.fmean(run.validation_accuracy for run in self.runs_for(label_type))

    def std_validation_accuracy(self, label_type: str) -> float:
        """Return the sample standard deviation (ddof=1) over seeds of the validation accuracy.

        It is NaN with a single seed.
        """
        accuracies = [run.validation_accuracy for run in self.runs_for(label_type)]
        return statistics.stdev(accuracies) if len(accuracies) > 1 else float("nan")


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and torch (through Keras) so a run is reproducible.

    This also fixes the augmentation randomness of a loader without workers (`num_workers=0`).
    On a GPU the same seed gives the same run only approximately, not bit for bit: cuDNN picks
    algorithms and atomic operations reorder sums. The differences are tiny in a short run (a
    tiny model over 3 epochs: validation losses a few 1e-3 apart) but grow over tens of epochs,
    with or without batch normalization (20 epochs: final validation accuracies a point or two
    apart). Deterministic algorithms would cost speed and are not worth it here; the cache on
    disk is what makes a finished experiment reproducible.

    Args:
        seed: The seed.
    """
    keras.utils.set_random_seed(seed)


class _EpochTimer(keras.callbacks.Callback):
    """Keras callback that records the wall-clock seconds of every epoch (validation pass included)."""

    def __init__(self):
        super().__init__()
        self.seconds_per_epoch = []

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds_per_epoch.append(time.perf_counter() - self._start)


def _build_fresh_model(build_model: Callable, num_classes: int) -> keras.Model:
    """Build a model after `keras.backend.clear_session()`.

    `clear_session` resets Keras's global state (layer-name counters, seed generators) for the
    whole Python process, so call this only between runs: models built earlier keep working,
    but new layers are named from scratch.
    """
    # The name counters ("conv2d_7") end up in model.to_json(), and so in the fingerprint,
    # unless they are reset: the same model would get a different fingerprint after other runs.
    keras.backend.clear_session()
    return build_model(num_classes)


def _without_addresses(text: str) -> str:
    """Remove ` at 0x...` memory addresses, which differ between processes."""
    return re.sub(r" at 0x[0-9a-fA-F]+", "", text)


def _callback_settings(callback) -> dict:
    """Describe a callback: its class name, its constructor arguments that are plain values
    (patience, factor, ...), and those that are functions (a learning-rate schedule) as source code.

    Arguments of any other kind are not part of the description.
    """
    settings = {"class": type(callback).__name__}
    for name in list(inspect.signature(type(callback).__init__).parameters)[1:]:  # skip self
        value = getattr(callback, name, None)
        if isinstance(value, (bool, int, float, str, type(None))):
            settings[name] = value
        elif inspect.isfunction(value):
            try:
                settings[name] = _without_addresses(inspect.getsource(value))
            except OSError:  # no source file, e.g. a function typed into a console
                settings[name] = value.__qualname__
    return settings


def _compute_fingerprint(
    model, optimizer, loss, callbacks, epochs, batch_size, datasets, num_workers, batch_transform=None,
    jit_compile=False,
) -> str:
    """Hash everything that defines a run except its seed.

    The hash covers the model architecture, optimizer and loss settings, callbacks, epochs,
    batch size, the training transform, the training and validation images and labels, and
    whether loader workers are used and the batch transform. Weights are left out: they depend
    on the seed. The batch transform enters only when there is one, and compiled training only
    when it is on, so the fingerprints of runs made without them stay what they were.
    """
    data_hash = hashlib.sha256()
    for name in ("train", "validation"):
        data_hash.update(datasets[name].images.numpy().tobytes())
        data_hash.update(datasets[name].labels.numpy().tobytes())
    definition = {
        "model": model.to_json(),
        "optimizer": optimizer.get_config(),
        "loss": loss.get_config() if hasattr(loss, "get_config") else getattr(loss, "__name__", str(loss)),
        "callbacks": [_callback_settings(callback) for callback in callbacks],
        "epochs": epochs,
        "batch_size": batch_size,
        "training_transform": _without_addresses(repr(datasets["train"].transform)),
        "data": data_hash.hexdigest(),
        "loader_uses_workers": num_workers > 0,  # the augmentation randomness differs
    }
    if batch_transform is not None:
        definition["batch_transform"] = _without_addresses(repr(batch_transform))
    if jit_compile:
        definition["jit_compile"] = True
    encoded = json.dumps(definition, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_run_result(seed_dir: Path) -> RunResult:
    """Load a saved run (`result.json` and `history.json`) from its seed folder."""
    result = json.loads((seed_dir / "result.json").read_text())
    history = json.loads((seed_dir / "history.json").read_text())
    return RunResult(history=history, **result)


def train_one_run(
    experiment_name: str,
    label_type: str,
    seed: int,
    build_model: Callable[[int], keras.Model],
    build_optimizer: Callable[[], keras.optimizers.Optimizer],
    loss: keras.losses.Loss | Callable,
    build_callbacks: Callable[[], list],
    datasets: dict,
    epochs: int,
    batch_size: int = 128,
    retrain: bool = False,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    num_workers: int = 8,
    verbose: int = 2,
    batch_transform: Callable | None = None,
    jit_compile: bool = False,
) -> RunResult:
    """Train one model on one label type with one seed, or load the cached run.

    The model, optimizer and callbacks come from factories, so nothing leaks between runs, and
    the loaders are built here from the seed, so a seed's result does not depend on which other
    runs happened. Results are saved under runs_dir/experiment_name/label_type/seed_N/. The
    result is the validation score of the kept model (after any EarlyStopping restore), not the
    best epoch. A cached run is returned only if its fingerprint matches the definition given
    now (model, optimizer, loss, callbacks, epochs, batch size, augmentation, the training and
    validation data, and whether workers are used); otherwise this raises an error instead of
    returning stale numbers.

    The same seed gives the same run for the same `num_workers`: with workers (any count above 0)
    the augmentation follows the loader's seed, without workers the global seed (see
    `build_data_loaders`). On a GPU runs agree only approximately (see `set_global_seed`).

    Args:
        experiment_name: Folder name of the experiment.
        label_type: "coarse" or "fine".
        seed: Seed of the weight initialization, the shuffling and the augmentation.
        build_model: Builds a fresh model given the number of classes.
        build_optimizer: Builds a fresh optimizer.
        loss: A Keras loss object (stateless, so shared between runs) or a loss function.
        build_callbacks: Builds a fresh list of callbacks.
        datasets: Dict with "train", "validation" and "test" datasets (from `build_datasets`).
        epochs: Number of epochs (early stopping may end sooner).
        batch_size: Batch size of the loaders.
        retrain: Train again and overwrite even if a cached run exists.
        runs_dir: Folder that holds all experiments.
        num_workers: Worker processes of the training loader.
        verbose: Keras's log level during training: 2 prints one line per epoch, 0 nothing.
        batch_transform: Optional `(images, labels) -> (images, labels)` applied to every training
            batch, e.g. `v2.MixUp(alpha=1.0, num_classes=K)` (see `build_data_loaders`). Its `repr`
            enters the fingerprint (so give it one with its settings; the torchvision ones do),
            and only when it is not None.
        jit_compile: Compile the training and validation steps with `torch.compile` (Keras's
            `jit_compile=True`): faster for deep networks of small layers, about 20-120 s of
            compilation per run. Enters the fingerprint only when True.

    Returns:
        The `RunResult`, with its history.

    Raises:
        ValueError: If `epochs` is below 1, or if a cached run exists with a different fingerprint
            and `retrain` is False.
        RuntimeError: If `jit_compile` is True but Keras turned compilation off (it does so
            silently when a layer does not support it).
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, not {epochs}")
    seed_dir = Path(runs_dir) / experiment_name / label_type / f"seed_{seed}"
    num_classes = datasets["train"].num_classes
    model = _build_fresh_model(build_model, num_classes)
    optimizer = build_optimizer()
    callbacks = build_callbacks()
    fingerprint = _compute_fingerprint(
        model, optimizer, loss, callbacks, epochs, batch_size, datasets, num_workers, batch_transform, jit_compile)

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
    loaders = build_data_loaders(
        datasets, batch_size=batch_size, num_workers=num_workers, seed=seed, batch_transform=batch_transform)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"], jit_compile=jit_compile)
    if model.jit_compile != jit_compile:
        raise RuntimeError("Keras turned jit_compile off for this model (a layer does not support it)")
    timer = _EpochTimer()
    history = model.fit(
        loaders["train"],
        validation_data=loaders["validation"],
        epochs=epochs,
        shuffle=False,  # the DataLoader shuffles; Keras only warns about its own flag
        callbacks=callbacks + [timer],
        verbose=verbose,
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
    loss: keras.losses.Loss | Callable,
    build_callbacks: Callable[[], list],
    datasets_by_label_type: dict[str, dict],
    epochs: int,
    seeds: tuple[int, ...] = (0, 1, 2),
    batch_size: int = 128,
    retrain: bool = False,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    num_workers: int = 8,
    verbose: int = 2,
    batch_transform: Callable | None = None,
    label_types: tuple[str, ...] = LABEL_TYPES,
    jit_compile: bool = False,
) -> ExperimentResult:
    """Run (or load from the cache) every seed on both label sets.

    Args:
        experiment_name: Folder name of the experiment.
        build_model, build_optimizer, loss, build_callbacks, epochs, batch_size, retrain,
            runs_dir, num_workers, verbose, batch_transform, jit_compile: As in `train_one_run`.
        datasets_by_label_type: Maps "coarse" and "fine" to the dict from `build_datasets`.
        seeds: One run per seed and label type.
        label_types: The label sets to run, e.g. `("fine",)` for a pilot. An experiment without
            coarse runs must not be given to `summarize_experiments`, `compare_experiments`,
            `plot_training_curves` or `plot_steps`, which need both.

    Returns:
        An `ExperimentResult` with all runs, coarse seeds first.
    """
    runs = [
        train_one_run(
            experiment_name, label_type, seed, build_model, build_optimizer, loss, build_callbacks,
            datasets_by_label_type[label_type], epochs, batch_size, retrain, runs_dir, num_workers, verbose,
            batch_transform, jit_compile,
        )
        for label_type in label_types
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

    It does not check the run's fingerprint: `build_model` must be the factory the run used. It
    only checks that the parameter count matches, which catches most wrong factories.

    Args:
        experiment_name, label_type, seed: Identify the run.
        build_model: The same factory the run used.
        runs_dir: Folder that holds all experiments.

    Returns:
        The model with the saved weights (not compiled).

    Raises:
        ValueError: If the rebuilt model's parameter count differs from the run's.
    """
    seed_dir = Path(runs_dir) / experiment_name / label_type / f"seed_{seed}"
    result = _read_run_result(seed_dir)
    model = _build_fresh_model(build_model, result.num_classes)
    if model.count_params() != result.parameter_count:
        raise ValueError(
            f"The rebuilt model has {model.count_params()} parameters, but the run '{experiment_name}' "
            f"({label_type}, seed {seed}) has {result.parameter_count}: build_model is not the factory it used.")
    model.load_weights(seed_dir / "model.weights.h5")
    return model


def summarize_experiments(results: list[ExperimentResult]) -> pd.DataFrame:
    """Tabulate experiments, one row each.

    Args:
        results: The experiments to show; their names must be unique.

    Returns:
        A DataFrame indexed by experiment name with the mean and sample std over seeds of the
        coarse and fine validation accuracy, the parameter count per label type and the mean
        over runs of the median seconds per epoch.

    Raises:
        ValueError: If two experiments share a name.
    """
    names = [result.experiment_name for result in results]
    if len(set(names)) < len(names):
        raise ValueError(f"experiment names must be unique, got {names}")
    rows = {}
    for result in results:
        row = {}
        for label_type in LABEL_TYPES:
            row[f"{label_type}_accuracy_mean"] = result.mean_validation_accuracy(label_type)
            row[f"{label_type}_accuracy_std"] = result.std_validation_accuracy(label_type)
        for label_type in LABEL_TYPES:
            row[f"{label_type}_parameters"] = result.runs_for(label_type)[0].parameter_count
        row["seconds_per_epoch"] = np.mean([run.median_seconds_per_epoch for run in result.runs])
        rows[result.experiment_name] = row
    return pd.DataFrame.from_dict(rows, orient="index")
