import math

import cnn_tutorial  # sets the Keras backend: must come before importing keras
import keras
import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from cnn_tutorial.evaluation import (
    Comparison, _coarse_accuracy, coarse_accuracy_of_fine_runs, compare_experiments, decide_keep, ensemble_accuracy, evaluate_experiment_runs,
    evaluate_final_model, evaluate_run, untrained_loss,
)
from cnn_tutorial.plotting import plot_steps, plot_training_curves
from cnn_tutorial.training import ExperimentResult, RunResult, load_weights_for_evaluation
from test_training import NUM_CLASSES, build_model, make_datasets, run


def fake_experiment(name, coarse, fine, history=None):
    """An experiment whose runs have the given final validation accuracies (one run per value)."""
    history = history or {"accuracy": [0.1, 0.2], "loss": [3.0, 2.0], "val_accuracy": [0.1, 0.2], "val_loss": [3.0, 2.0]}
    runs = tuple(
        RunResult(name, label_type, seed, "fingerprint", 4, 1.0, accuracy, 2, 1.0, 10, history, "k", "t", "date")
        for label_type, accuracies in (("coarse", coarse), ("fine", fine))
        for seed, accuracy in enumerate(accuracies))
    return ExperimentResult(name, runs)


REFERENCE = fake_experiment("reference", [0.50, 0.48, 0.52], [0.30, 0.28, 0.32])  # std 0.02 on both


@pytest.mark.parametrize("coarse, expected_difference, verdict", [
    ([0.52, 0.50, 0.54], 0.02, "same"),    # difference 0.02, threshold 2 * 0.02 = 0.04
    ([0.60, 0.62, 0.58], 0.10, "better"),
    ([0.40, 0.42, 0.38], -0.10, "worse"),
    ([0.55, 0.53, 0.57], 0.05, "better"),  # 0.05 > 0.04
    ([0.45, 0.43, 0.47], -0.05, "worse"),
    ([0.54, 0.52, 0.56], 0.04, "same"),    # exactly the threshold is not better
    ([0.46, 0.44, 0.48], -0.04, "same"),   # and exactly minus the threshold is not worse
])
def test_compare_experiments_on_hand_computed_numbers(coarse, expected_difference, verdict):
    comparison = compare_experiments(fake_experiment("new", coarse, [0.3] * 2 + [0.31]), REFERENCE, "coarse")
    assert comparison.difference == pytest.approx(expected_difference)
    assert comparison.threshold == pytest.approx(0.04)
    assert comparison.verdict == verdict


def test_a_float_zero_difference_is_reported_as_zero():
    new = fake_experiment("new", [0.52, 0.44, 0.57], [0.30, 0.28, 0.32])
    reference = fake_experiment("reference", [0.48, 0.48, 0.57], [0.30, 0.28, 0.32])
    decision = decide_keep(new, reference)
    assert decision.comparisons["coarse"].difference == 0.0
    assert "coarse +0.0 points" in decision.reason


def test_coarse_accuracy_maps_prediction_and_truth_through_the_hierarchy():
    # fine classes 0, 1 are coarse 0 and fine 2, 3 are coarse 1; by hand: right, right, right, wrong
    fine_dataset = type("FakeDataset", (), {"labels": torch.tensor([1, 0, 3, 0])})()
    assert _coarse_accuracy(np.array([0, 1, 2, 3]), [0, 0, 1, 1], fine_dataset) == 0.75


def test_threshold_pools_the_two_standard_deviations():
    new = fake_experiment("new", [0.60, 0.70], [0.5, 0.5])  # std 0.0707
    reference = fake_experiment("reference", [0.5, 0.5], [0.5, 0.5])  # std 0
    assert compare_experiments(new, reference, "coarse").threshold == pytest.approx(2 * math.sqrt(0.0707107 ** 2 / 2))


def test_identical_runs_are_the_same_and_dropped():
    decision = decide_keep(REFERENCE, REFERENCE)
    assert [comparison.verdict for comparison in decision.comparisons.values()] == ["same", "same"]
    assert not decision.keep and decision.reason.endswith("→ drop")


@pytest.mark.parametrize("coarse, fine, keep", [
    ([0.60, 0.62, 0.58], [0.30, 0.28, 0.32], True),   # one better, the other the same
    ([0.60, 0.62, 0.58], [0.40, 0.42, 0.38], True),   # both better
    ([0.50, 0.48, 0.52], [0.30, 0.28, 0.32], False),  # nothing better
    ([0.40, 0.42, 0.38], [0.30, 0.28, 0.32], False),  # one worse
    ([0.60, 0.62, 0.58], [0.20, 0.22, 0.18], False),  # one better, the other worse
])
def test_decide_keep_needs_a_better_label_set_and_no_worse_one(coarse, fine, keep):
    assert decide_keep(fake_experiment("new", coarse, fine), REFERENCE).keep is keep


def test_decision_reason_gives_the_numbers_in_points():
    decision = decide_keep(fake_experiment("new", [0.60, 0.62, 0.58], [0.31, 0.29, 0.33]), REFERENCE)
    assert decision.reason == ("coarse +10.0 points (threshold 4.0): better; "
                               "fine +1.0 points (threshold 4.0): same → keep")
    assert isinstance(decision.comparisons["coarse"], Comparison)


def test_the_rule_needs_two_seeds():
    with pytest.raises(ValueError, match="at least 2 seeds"):
        decide_keep(fake_experiment("one_seed", [0.5], [0.3]), REFERENCE)
    with pytest.raises(ValueError, match="at least 2 seeds"):
        compare_experiments(REFERENCE, fake_experiment("one_seed", [0.5], [0.3]), "fine")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tiny")
    return run(directory, seeds=(0, 1)), directory


def predict_classes(directory, label_type, seed, dataset):
    model = load_weights_for_evaluation("tiny", label_type, seed, build_model, directory)
    return np.argmax(model.predict(torch.utils.data.DataLoader(dataset, batch_size=32), verbose=0), axis=1)


def test_evaluate_run_reproduces_the_saved_validation_accuracy(tiny):
    result, directory = tiny
    validation = make_datasets(NUM_CLASSES["fine"])["validation"]
    for run_result in result.runs_for("fine"):
        accuracy = evaluate_run("tiny", "fine", run_result.seed, build_model, validation, directory)
        assert accuracy == pytest.approx(run_result.validation_accuracy)


def test_fine_models_are_scored_on_the_coarse_classes(tiny):
    result, directory = tiny
    fine_validation = make_datasets(NUM_CLASSES["fine"])["validation"]
    coarse_of_fine = np.arange(8) // 2  # fake hierarchy: 8 fine classes in 4 coarse classes
    accuracies = coarse_accuracy_of_fine_runs(result, build_model, fine_validation, coarse_of_fine, directory)
    assert len(accuracies) == 2
    for seed, accuracy in enumerate(accuracies):
        predicted = predict_classes(directory, "fine", seed, fine_validation)
        assert accuracy == pytest.approx(np.mean(coarse_of_fine[predicted] == coarse_of_fine[fine_validation.labels.numpy()]))
        # mapping can only turn a wrong fine answer into a right coarse one, never the reverse
        assert accuracy >= result.runs_for("fine")[seed].validation_accuracy - 1e-9


def test_final_model_reports_every_seed_on_the_test_sets(tiny):
    result, directory = tiny
    datasets = {label: make_datasets(count) for label, count in NUM_CLASSES.items()}
    scores = evaluate_final_model(result, build_model, datasets, np.arange(8) // 2, directory)
    assert {name: len(values) for name, values in scores.items()} == {"coarse": 2, "fine": 2, "fine_as_coarse": 2}
    assert scores["coarse"][1] == pytest.approx(evaluate_run("tiny", "coarse", 1, build_model, datasets["coarse"]["test"], directory))
    assert all(coarse >= fine - 1e-9 for coarse, fine in zip(scores["fine_as_coarse"], scores["fine"]))


def test_a_factory_with_another_parameter_count_is_rejected(tiny):
    _, directory = tiny
    with pytest.raises(ValueError, match="not the factory"):
        load_weights_for_evaluation("tiny", "fine", 0, lambda num_classes: build_model(num_classes, filters=6), directory)


def test_untrained_loss_is_near_the_log_of_the_class_count():
    validation = make_datasets(NUM_CLASSES["fine"])["validation"]
    loss = untrained_loss(build_model, validation, keras.losses.CategoricalCrossentropy(), seed=0)
    assert loss == pytest.approx(math.log(8), abs=0.3)
    assert loss == untrained_loss(build_model, validation, keras.losses.CategoricalCrossentropy(), seed=0)


def test_curve_and_step_plots_handle_nan_and_a_reference():
    diverged = {"accuracy": [0.1, math.nan], "loss": [3.0, math.nan], "val_accuracy": [0.1, math.nan], "val_loss": [3.0, math.nan]}
    experiment = fake_experiment("new", [0.5, 0.6], [0.3, 0.4], history=diverged)
    figure = plot_training_curves(experiment, reference=REFERENCE)
    labels = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    assert any("reference" in label for label in labels)
    assert np.isnan(figure.axes[0].lines[0].get_ydata()[1])  # a gap, not a crash
    steps = plot_steps([REFERENCE, experiment], [True, False])
    assert [label.get_text() for label in steps.axes[0].get_xticklabels()] == ["reference", "new"]
    with pytest.raises(ValueError, match="kept"):
        plot_steps([REFERENCE], [True, False])


def test_flip_test_time_averages_the_softmax_of_the_image_and_its_mirror(tiny):
    result, directory = tiny
    dataset = make_datasets(NUM_CLASSES["fine"])["validation"]
    model = load_weights_for_evaluation("tiny", "fine", 0, build_model, directory)
    images = torch.stack([dataset[index][0] for index in range(len(dataset))])
    by_hand = (model.predict(images, verbose=0) + model.predict(images.flip(dims=[3]), verbose=0)) / 2
    expected = np.mean(np.argmax(by_hand, axis=1) == dataset.labels.numpy())
    assert evaluate_run("tiny", "fine", 0, build_model, dataset, directory, flip_test_time=True) == pytest.approx(expected)
    assert evaluate_experiment_runs(result, "fine", build_model, dataset, directory, flip_test_time=True)[0] == pytest.approx(expected)
    assert len(evaluate_experiment_runs(result, "fine", build_model, dataset, directory)) == 2


def test_ensemble_of_one_run_is_the_run_and_of_two_averages_their_softmax(tiny):
    result, directory = tiny
    dataset = make_datasets(NUM_CLASSES["fine"])["validation"]
    single = ExperimentResult("tiny", result.runs_for("fine")[:1])
    for flip in (False, True):
        assert ensemble_accuracy(single, "fine", build_model, dataset, directory, flip) == pytest.approx(
            evaluate_run("tiny", "fine", 0, build_model, dataset, directory, flip))
    images = torch.stack([dataset[index][0] for index in range(len(dataset))])
    mean = np.mean([load_weights_for_evaluation("tiny", "fine", seed, build_model, directory).predict(images, verbose=0)
                    for seed in (0, 1)], axis=0)
    assert ensemble_accuracy(result, "fine", build_model, dataset, runs_dir=directory) == pytest.approx(
        np.mean(np.argmax(mean, axis=1) == dataset.labels.numpy()))


def test_final_model_with_flip_and_ensemble_keeps_the_per_seed_lists(tiny):
    result, directory = tiny
    datasets = {label: make_datasets(count) for label, count in NUM_CLASSES.items()}
    scores = evaluate_final_model(result, build_model, datasets, np.arange(8) // 2, directory, flip_test_time=True, with_ensemble=True)
    assert scores["fine"][0] == pytest.approx(evaluate_run("tiny", "fine", 0, build_model, datasets["fine"]["test"], directory, True))
    assert scores["fine_ensemble"] == pytest.approx(ensemble_accuracy(result, "fine", build_model, datasets["fine"]["test"], directory, True))
    assert {"coarse_ensemble", "fine_as_coarse_ensemble"} <= scores.keys() and len(scores["coarse"]) == 2


def test_a_reference_with_another_number_of_epochs_is_drawn_on_its_own_epochs():
    def history(epochs):
        return {name: [1.0] * epochs for name in ("accuracy", "loss", "val_accuracy", "val_loss")}
    figure = plot_training_curves(fake_experiment("long", [0.5, 0.6], [0.3, 0.4], history(100)),
                                  reference=fake_experiment("short", [0.5, 0.6], [0.3, 0.4], history(40)))
    assert [len(line.get_xdata()) for line in figure.axes[0].lines] == [100, 100, 40]
