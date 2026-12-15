import dataclasses
import subprocess
import sys

import cnn_tutorial  # sets the Keras backend: must come before importing keras
import keras
import matplotlib
import numpy
import pytest
import torch

matplotlib.use("Agg")

from cnn_tutorial.data import LabeledImageDataset, build_training_transform
from cnn_tutorial.plotting import plot_experiment_comparison, plot_training_curves, show_image_grid
from cnn_tutorial.training import (
    ExperimentResult, load_weights_for_evaluation, run_experiment, set_global_seed,
    summarize_experiments, train_one_run,
)

NUM_CLASSES = {"coarse": 4, "fine": 8}


def make_datasets(num_classes, num_images=160):
    generator = torch.Generator().manual_seed(0)
    transform = build_training_transform([])
    return {name: LabeledImageDataset(
                torch.randint(0, 256, (num_images, 3, 8, 8), dtype=torch.uint8, generator=generator),
                torch.randint(0, num_classes, (num_images,), generator=generator), num_classes, transform)
            for name in ("train", "validation", "test")}


def build_model(num_classes, filters=4):
    return keras.Sequential([
        keras.Input((3, 8, 8)),
        keras.layers.Conv2D(filters, 3, activation="relu"),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


def run(tmp_path, name="tiny", epochs=2, seeds=(0, 1), filters=4, **arguments):
    return run_experiment(
        name, lambda num_classes: build_model(num_classes, filters), lambda: keras.optimizers.Adam(0.01),
        keras.losses.CategoricalCrossentropy(), lambda: [], {label: make_datasets(count) for label, count in NUM_CLASSES.items()},
        epochs=epochs, seeds=seeds, batch_size=32, runs_dir=tmp_path, num_workers=0, **arguments)


def test_run_writes_files_and_second_call_is_cached(tmp_path, monkeypatch):
    result = run(tmp_path)
    seed_dir = tmp_path / "tiny" / "fine" / "seed_1"
    assert sorted(path.name for path in seed_dir.iterdir()) == ["history.json", "model.weights.h5", "result.json"]
    assert not [path for path in seed_dir.parent.iterdir() if path.name.startswith(".tmp")]
    assert len(result.runs) == 4 and result.runs[0].epochs_run == 2

    monkeypatch.setattr(keras.Model, "fit", lambda *args, **kwargs: pytest.fail("trained again"))
    cached = run(tmp_path)
    assert cached == result and len(cached.runs[0].history["val_loss"]) == 2


def test_changed_definition_raises_unless_retrain(tmp_path):
    run(tmp_path, seeds=(0,))
    with pytest.raises(ValueError, match="retrain=True"):
        run(tmp_path, seeds=(0,), filters=6)
    with pytest.raises(ValueError, match="retrain=True"):
        run(tmp_path, seeds=(0,), epochs=3)
    assert run(tmp_path, seeds=(0,), epochs=3, retrain=True).runs[0].epochs_run == 3


def test_fingerprint_is_the_same_in_a_fresh_process(tmp_path):
    run(tmp_path, seeds=(0,))
    script = (
        "import sys, pathlib; sys.path.insert(0, 'tests'); import cnn_tutorial; import test_training as t, keras\n"
        f"t.run(pathlib.Path({str(tmp_path)!r}), seeds=(0,))"  # raises if the fingerprint differs
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_a_seed_result_does_not_depend_on_other_runs(tmp_path):
    both = run(tmp_path / "both", seeds=(0, 1))
    alone = run(tmp_path / "alone", seeds=(1,))
    assert alone.runs_for("fine")[0].history == both.runs_for("fine")[1].history


def test_same_seed_gives_same_initial_weights():
    initial_weights = []
    for _ in range(2):
        set_global_seed(3)
        initial_weights.append(build_model(4).get_weights())
    assert all(numpy.array_equal(a, b) for a, b in zip(*initial_weights))


def test_saved_weights_reload_to_the_same_validation_score(tmp_path):
    result = run(tmp_path, seeds=(0,))
    model = load_weights_for_evaluation("tiny", "fine", 0, build_model, runs_dir=tmp_path)
    model.compile(loss=keras.losses.CategoricalCrossentropy(), metrics=["accuracy"])
    loader = torch.utils.data.DataLoader(make_datasets(8)["validation"], batch_size=32)
    assert model.evaluate(loader, return_dict=True, verbose=0)["accuracy"] == pytest.approx(
        result.runs_for("fine")[0].validation_accuracy)


def fake_experiment(tmp_path, name, accuracies):
    base = run(tmp_path, name=name, seeds=(0,)).runs[0]
    runs = tuple(dataclasses.replace(base, label_type=label_type, seed=seed, validation_accuracy=accuracy)
                 for label_type in ("coarse", "fine") for seed, accuracy in enumerate(accuracies))
    return ExperimentResult(name, runs)


def test_summary_reports_mean_and_sample_std(tmp_path):
    table = summarize_experiments([fake_experiment(tmp_path, "a", [0.5, 0.6, 0.7])])
    assert table.loc["a", "fine_accuracy_mean"] == pytest.approx(0.6)
    assert table.loc["a", "coarse_accuracy_std"] == pytest.approx(0.1)  # sample std (ddof=1)


def test_plots_run_on_a_tiny_result(tmp_path):
    experiment = run(tmp_path, seeds=(0, 1))
    assert plot_training_curves(experiment).axes
    assert plot_experiment_comparison([experiment, experiment]).axes
    assert show_image_grid(torch.randint(0, 256, (5, 3, 8, 8), dtype=torch.uint8), list("abcde"), columns=3).axes
