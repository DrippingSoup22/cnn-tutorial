import dataclasses
import subprocess
import sys
from pathlib import Path

import cnn_tutorial  # sets the Keras backend: must come before importing keras
import keras
import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from torchvision.transforms import v2

from cnn_tutorial.data import LabeledImageDataset, build_training_transform
from cnn_tutorial.plotting import plot_experiment_comparison, plot_training_curves, show_image_grid
from cnn_tutorial.training import (
    ExperimentResult, _compute_fingerprint, load_weights_for_evaluation, run_experiment, summarize_experiments,
)

NUM_CLASSES = {"coarse": 4, "fine": 8}


def make_datasets(num_classes, validation_seed=1, augmentation=(), num_images=160):
    def make(seed, transform):
        generator = torch.Generator().manual_seed(seed)
        return LabeledImageDataset(
            torch.randint(0, 256, (num_images, 3, 8, 8), dtype=torch.uint8, generator=generator),
            torch.randint(0, num_classes, (num_images,), generator=generator), num_classes, transform)

    evaluation_transform = build_training_transform([])
    return {"train": make(0, build_training_transform(list(augmentation))),
            "validation": make(validation_seed, evaluation_transform), "test": make(2, evaluation_transform)}


def build_model(num_classes, filters=4):
    return keras.Sequential([
        keras.Input((3, 8, 8)),
        keras.layers.Conv2D(filters, 3),
        keras.layers.BatchNormalization(axis=1),
        keras.layers.ReLU(),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


def build_callbacks(patience=2, schedule=lambda epoch: 0.01):
    return [keras.callbacks.EarlyStopping(patience=patience), keras.callbacks.LearningRateScheduler(schedule)]


def run(tmp_path, name="tiny", epochs=2, seeds=(0, 1), filters=4, learning_rate=0.01,
        loss=keras.losses.CategoricalCrossentropy(), callbacks=build_callbacks, augmentation=(),
        validation_seed=1, batch_size=32, num_workers=0, **arguments):
    return run_experiment(
        name, lambda num_classes: build_model(num_classes, filters),
        lambda: keras.optimizers.Adam(learning_rate), loss, callbacks,
        {label: make_datasets(count, validation_seed, augmentation) for label, count in NUM_CLASSES.items()},
        epochs=epochs, seeds=seeds, batch_size=batch_size, runs_dir=tmp_path, num_workers=num_workers, **arguments)


def test_run_writes_files_and_second_call_is_cached(tmp_path, monkeypatch):
    result = run(tmp_path)
    seed_dir = tmp_path / "tiny" / "fine" / "seed_1"
    assert sorted(path.name for path in seed_dir.iterdir()) == ["history.json", "model.weights.h5", "result.json"]
    assert not [path for path in seed_dir.parent.iterdir() if path.name.startswith(".tmp")]
    assert len(result.runs) == 4 and result.runs[0].epochs_run == 2

    monkeypatch.setattr(keras.Model, "fit", lambda *args, **kwargs: pytest.fail("trained again"))
    cached = run(tmp_path)
    assert cached == result and len(cached.runs[0].history["val_loss"]) == 2


@pytest.fixture(scope="module")
def cached_run_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("cached")
    run(directory, seeds=(0,))
    return directory


@pytest.mark.parametrize("change", [
    dict(filters=6),
    dict(epochs=3),
    dict(learning_rate=0.02),
    dict(loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1)),
    dict(callbacks=lambda: build_callbacks(patience=3)),
    dict(callbacks=lambda: build_callbacks(schedule=lambda epoch: 0.02)),
    dict(augmentation=[v2.RandomHorizontalFlip()]),
    dict(validation_seed=2),  # same sizes, other validation images
    dict(num_workers=2),
], ids=lambda change: next(iter(change)))
def test_changed_definition_raises(cached_run_dir, change):
    with pytest.raises(ValueError, match="retrain=True"):
        run(cached_run_dir, seeds=(0,), **change)


def test_retrain_overwrites_a_changed_definition(tmp_path):
    run(tmp_path, seeds=(0,))
    assert run(tmp_path, seeds=(0,), epochs=3, retrain=True).runs[0].epochs_run == 3


@pytest.mark.parametrize("loss", ["keras.losses.CategoricalCrossentropy()", "keras.losses.categorical_crossentropy"])
def test_fingerprint_is_the_same_in_a_fresh_process(tmp_path, loss):
    run(tmp_path, seeds=(0,), loss=eval(loss))
    script = (
        "import sys, pathlib; sys.path.insert(0, sys.argv[1]); import cnn_tutorial; import test_training as t, keras\n"
        f"t.run(pathlib.Path({str(tmp_path)!r}), seeds=(0,), loss={loss})"  # raises if the fingerprint differs
    )
    subprocess.run([sys.executable, "-c", script, str(Path(__file__).parent)], check=True)


def test_a_seed_result_does_not_depend_on_other_runs(tmp_path):
    options = dict(augmentation=[v2.RandomHorizontalFlip()], num_workers=2)
    both = run(tmp_path / "both", seeds=(0, 1), **options)
    alone = run(tmp_path / "alone", seeds=(1,), **options)
    assert alone.runs_for("fine")[0].history == both.runs_for("fine")[1].history


def test_saved_weights_reload_to_the_same_validation_score(tmp_path):
    result = run(tmp_path, seeds=(0,))
    model = load_weights_for_evaluation("tiny", "fine", 0, build_model, runs_dir=tmp_path)
    model.compile(loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])
    loader = torch.utils.data.DataLoader(make_datasets(8)["validation"], batch_size=32)
    assert model.evaluate(loader, return_dict=True, verbose=0)["accuracy"] == pytest.approx(
        result.runs_for("fine")[0].validation_accuracy)


def test_invalid_arguments_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="epochs"):
        run(tmp_path, epochs=0)
    with pytest.raises(ValueError, match="batch_size"):
        run(tmp_path, batch_size=161)


def fake_experiment(tmp_path, name, accuracies, history_lengths=(2,)):
    base = run(tmp_path, name=name, seeds=(0,)).runs[0]
    runs = tuple(
        dataclasses.replace(
            base, label_type=label_type, seed=seed, validation_accuracy=accuracy,
            history={key: values[:history_lengths[seed % len(history_lengths)]] for key, values in base.history.items()})
        for label_type in ("coarse", "fine") for seed, accuracy in enumerate(accuracies))
    return ExperimentResult(name, runs)


def test_summary_reports_mean_and_sample_std_and_rejects_duplicate_names(tmp_path):
    experiment = fake_experiment(tmp_path, "a", [0.5, 0.6, 0.7])
    table = summarize_experiments([experiment])
    assert table.loc["a", "fine_accuracy_mean"] == pytest.approx(0.6)
    assert table.loc["a", "coarse_accuracy_std"] == pytest.approx(0.1)  # sample std (ddof=1)
    with pytest.raises(ValueError, match="unique"):
        summarize_experiments([experiment, experiment])


def test_plots_show_mean_and_std_or_a_single_seed_and_handle_runs_of_different_length(tmp_path):
    experiment = fake_experiment(tmp_path, "a", [0.5, 0.7], history_lengths=(2, 1))  # seed 1 stopped early
    figure = plot_training_curves(experiment)
    assert figure.axes[0].get_title() == "coarse accuracy: validation 0.600 ± 0.141"
    assert len(figure.axes[0].lines[0].get_xdata()) == 2
    single_seed = fake_experiment(tmp_path, "b", [0.246])
    assert plot_training_curves(single_seed).axes[0].get_title() == "coarse accuracy: validation 0.246 (1 seed)"
    assert len(plot_experiment_comparison([experiment, single_seed]).axes) == 2
    assert show_image_grid(torch.randint(0, 256, (5, 3, 8, 8), dtype=torch.uint8), list("abcde"), columns=3).axes


def fingerprint_of(batch_transform=None, jit_compile=False):
    keras.backend.clear_session()
    return _compute_fingerprint(
        build_model(8), keras.optimizers.Adam(0.01), keras.losses.CategoricalCrossentropy(), build_callbacks(), 2, 32,
        make_datasets(8), 0, batch_transform, jit_compile)


def test_fingerprint_without_a_batch_transform_is_what_commit_c7520e1_computed():
    # Computed once with training.py of c7520e1 (before batch_transform existed) on this very definition.
    assert fingerprint_of() == "43e53727f9e256dcb49ca3e80f2bcb6c546fb827f578113b392759d26ad3e45f"


def test_the_batch_transform_changes_the_fingerprint_through_its_own_settings():
    fingerprints = {fingerprint_of(v2.MixUp(alpha=alpha, num_classes=8)) for alpha in (0.2, 1.0)}
    assert len(fingerprints | {fingerprint_of()}) == 3
    assert fingerprint_of(v2.MixUp(alpha=0.2, num_classes=8)) == fingerprint_of(v2.MixUp(alpha=0.2, num_classes=8))


def test_a_run_with_a_batch_transform_trains_with_workers_and_only_fine_labels(tmp_path):
    result = run(tmp_path, seeds=(0,), num_workers=2, label_types=("fine",),
                 batch_transform=v2.MixUp(alpha=1.0, num_classes=8))
    assert [(r.label_type, r.epochs_run) for r in result.runs] == [("fine", 2)]
    assert not (tmp_path / "tiny" / "coarse").exists()
    with pytest.raises(ValueError, match="retrain=True"):  # the cached run belongs to this batch transform only
        run(tmp_path, seeds=(0,), num_workers=2, label_types=("fine",))


def test_ema_weights_are_what_fit_leaves_in_the_model_and_what_is_saved(tmp_path):
    optimizers = []

    def build_optimizer():
        optimizers.append(keras.optimizers.Adam(0.01, use_ema=True, ema_momentum=0.9))
        return optimizers[-1]

    run_experiment(
        "ema", build_model, build_optimizer, keras.losses.CategoricalCrossentropy(),
        lambda: [keras.callbacks.SwapEMAWeights()], {"fine": make_datasets(8)}, epochs=3, seeds=(0,), batch_size=32, runs_dir=tmp_path, num_workers=0, label_types=("fine",))
    model = load_weights_for_evaluation("ema", "fine", 0, build_model, runs_dir=tmp_path)
    averages = [keras.ops.convert_to_numpy(v) for v in optimizers[-1]._model_variables_moving_average]
    weights = [keras.ops.convert_to_numpy(v) for v in model.trainable_variables]
    assert all(np.allclose(w, a) for w, a in zip(weights, averages))
    raw = run(tmp_path / "raw", seeds=(0,), epochs=3, label_types=("fine",), callbacks=lambda: [])
    raw_model = load_weights_for_evaluation("tiny", "fine", 0, build_model, runs_dir=tmp_path / "raw")
    assert not all(np.allclose(keras.ops.convert_to_numpy(a), keras.ops.convert_to_numpy(b))
                   for a, b in zip(raw_model.trainable_variables, model.trainable_variables))


def test_compiled_training_changes_the_fingerprint_only_when_on():
    assert fingerprint_of(jit_compile=False) == fingerprint_of()
    assert fingerprint_of(jit_compile=True) != fingerprint_of()


def test_a_compiled_run_trains_and_a_layer_without_compile_support_is_refused(tmp_path):
    result = run(tmp_path, seeds=(0,), label_types=("fine",), jit_compile=True)
    assert [(r.label_type, r.epochs_run) for r in result.runs] == [("fine", 2)]

    class NotCompilable(keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.supports_jit = False

        def call(self, x):
            return x

    def build_uncompilable(num_classes):
        return keras.Sequential([keras.Input((3, 8, 8)), NotCompilable(), keras.layers.Flatten(),
                                 keras.layers.Dense(num_classes, activation="softmax")])

    with pytest.raises(RuntimeError, match="jit_compile off"):
        run_experiment("uncompilable", build_uncompilable, lambda: keras.optimizers.Adam(0.01),
                       keras.losses.CategoricalCrossentropy(), lambda: [], {"fine": make_datasets(8)}, epochs=1,
                       seeds=(0,), batch_size=32, runs_dir=tmp_path, num_workers=0, label_types=("fine",),
                       jit_compile=True)
