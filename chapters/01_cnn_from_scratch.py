# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # CNN TUTORIAL:<br>TRAINING CONVOLUTIONAL NETWORKS ONE CHANGE AT A TIME
# ## CHAPTER 1: A CNN FROM SCRATCH
#
# _TODO writer: the goal of the chapter in two or three sentences (build, step by step, a small network that classifies CIFAR-100 well, and understand what each piece does)._

# %% [markdown]
# ## SETUP
#
# _TODO writer: as in chapter 0, plus one sentence on the three environment variables below (`CNN_TUTORIAL_RUNS_DIR`, `CHAPTER1_EPOCHS`, `CHAPTER1_PREFIX`) and why they exist (a dev run never touches the real runs)._

# %%
import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import math
import platform
from pathlib import Path

import keras

keras.config.set_image_data_format("channels_first")

import numpy as np
import pandas as pd
import torch
import torchvision

import cnn_tutorial  # sets up the backend too; imported first, it would have done what the lines above do
from cnn_tutorial.data import (
    DATA_DIR,
    build_datasets,
    build_normalization_layer,
    build_training_transform,
    compute_channel_mean_and_std,
    load_cifar100,
    split_train_validation,
    standard_cifar_augmentation,
)
from cnn_tutorial.evaluation import (
    coarse_accuracy_of_fine_runs,
    decide_keep,
    evaluate_final_model,
    untrained_loss,
)
from cnn_tutorial.plotting import plot_steps, plot_training_curves
from cnn_tutorial.training import run_experiment

RUNS_DIR = Path(os.environ.get("CNN_TUTORIAL_RUNS_DIR", DATA_DIR / "runs"))
EPOCHS = int(os.environ.get("CHAPTER1_EPOCHS", 40))
PREFIX = os.environ.get("CHAPTER1_PREFIX", "01")
BATCH_SIZE = 128

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, running on the CPU")
print("python", platform.python_version(), "| torch", torch.__version__, "| keras", keras.__version__,
      "| torchvision", torchvision.__version__)
print("keras backend:", keras.backend.backend(), "| image data format:", keras.config.image_data_format())
print("DATA_DIR:", DATA_DIR)
print("RUNS_DIR:", RUNS_DIR)
print(f"EPOCHS: {EPOCHS} | experiment prefix: {PREFIX}")

# %% [markdown]
# ## DATA
#
# _TODO writer: one short paragraph: the same split and statistics as chapter 0; two versions of the datasets, without and with the standard augmentation (only the training transform differs)._

# %%
cifar = load_cifar100()
train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, seed=0)
mean, std = compute_channel_mean_and_std(cifar.train_images[train_indices])

# DATASETS[augmentation][label_type] is the dict with "train", "validation" and "test".
DATASETS = {
    augmentation: {
        label_type: build_datasets(
            cifar, label_type, train_indices, validation_indices,
            build_training_transform(standard_cifar_augmentation() if augmentation else []))
        for label_type in ("coarse", "fine")
    }
    for augmentation in (False, True)
}
STEPS_PER_EPOCH = len(DATASETS[False]["fine"]["train"]) // BATCH_SIZE  # updates per epoch (the loader drops the last, incomplete batch)
for label_type, datasets in DATASETS[False].items():
    sizes = {name: len(dataset) for name, dataset in datasets.items()}
    print(f"{label_type:>6}: {datasets['train'].num_classes} classes, images per split: {sizes}")
print("updates per epoch:", STEPS_PER_EPOCH, "| total updates per run:", EPOCHS * STEPS_PER_EPOCH)

# %% [markdown]
# ## THE PLAN AND THE RULES
#
# _TODO writer: the goal; the plan in five lines (the steps as a list); the rule in three plain sentences (full reasoning in chapter 0); one sentence on the rule's power (with a seed spread near 1 point, a real gain below 2-3 points is usually dropped); one sentence each on the shared validation set (selection bias) and the test set as the honest number; the fixed budget of 40 epochs and why the last epoch is scored, not the best; the caveat on regularization at a fixed budget; decisions are reproduced from the cached runs; the learning rate and weight decay values are chosen by us._

# %% [markdown]
# ## THE FACTORIES
#
# _TODO writer: a configuration is a plain dict; `build_cnn` is the lesson, line by line; the factories turn a configuration into what the harness needs; `run_step` changes one entry, runs, plots, decides._

# %%
def build_cnn(num_classes, widths, convs_per_stage, head, batch_norm, dropout_rate, mean, std):
    """A small CNN: normalization, then per width [convolutions, max pooling], a head and two dense layers."""
    layers = [keras.Input((3, 32, 32)), build_normalization_layer(mean, std)]
    for width in widths:
        for _ in range(convs_per_stage):
            layers.append(keras.layers.Conv2D(width, 3, padding="same", use_bias=not batch_norm))
            if batch_norm:
                layers.append(keras.layers.BatchNormalization(axis=1))  # axis=1: the channels in channels_first
            layers.append(keras.layers.ReLU())
        layers.append(keras.layers.MaxPooling2D())
    layers.append(keras.layers.Flatten() if head == "flatten" else keras.layers.GlobalAveragePooling2D())
    layers.append(keras.layers.Dense(128, activation="relu"))
    if dropout_rate > 0:
        layers.append(keras.layers.Dropout(dropout_rate))
    layers.append(keras.layers.Dense(num_classes, activation="softmax"))
    return keras.Sequential(layers)


# A configuration is one dict. A step changes exactly one entry.
BASELINE_CONFIG = {
    "widths": (16, 32), "convs_per_stage": 1, "head": "flatten", "batch_norm": False, "dropout_rate": 0.0,
    "learning_rate": 1e-3, "schedule": "constant", "augmentation": False, "label_smoothing": 0.0,
    "weight_decay": None,
}


def model_builder(config):
    """The harness's `build_model` factory (number of classes in, fresh model out) for a configuration."""
    return lambda num_classes: build_cnn(
        num_classes, config["widths"], config["convs_per_stage"], config["head"], config["batch_norm"],
        config["dropout_rate"], mean, std)


def optimizer_builder(config):
    """The harness's `build_optimizer` factory: Adam with a constant or cosine learning rate, maybe weight decay."""
    def build_optimizer():
        learning_rate = config["learning_rate"]
        if config["schedule"] == "cosine":
            learning_rate = keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=learning_rate, decay_steps=EPOCHS * STEPS_PER_EPOCH, alpha=0.0)
        return keras.optimizers.Adam(learning_rate=learning_rate, weight_decay=config["weight_decay"])
    return build_optimizer


def loss_of(config):
    """Cross-entropy, with label smoothing when the configuration asks for it."""
    return keras.losses.CategoricalCrossentropy(label_smoothing=config["label_smoothing"])


def train_config(name, config, seeds=(0, 1, 2)):
    """Run (or load from the cache) the experiment `name` for a configuration: all seeds, both label sets."""
    return run_experiment(
        experiment_name=name,
        build_model=model_builder(config),
        build_optimizer=optimizer_builder(config),
        loss=loss_of(config),
        build_callbacks=lambda: [],
        datasets_by_label_type=DATASETS[config["augmentation"]],
        epochs=EPOCHS,
        seeds=seeds,
        batch_size=BATCH_SIZE,
        runs_dir=RUNS_DIR,
        verbose=0,  # one log line per epoch would add thousands of lines; the table and figure say it all
    )


def print_starting_loss(config):
    """Print the loss of the untrained model next to ln(K), for both label sets."""
    for label_type, datasets in DATASETS[config["augmentation"]].items():
        num_classes = datasets["train"].num_classes
        starting_loss = untrained_loss(model_builder(config), datasets["validation"], loss_of(config), seed=0)
        print(f"{label_type:>6}: ln({num_classes}) = {math.log(num_classes):.2f} | loss of the untrained model = {starting_loss:.2f}")


# State of the chain: the configuration kept so far, its experiment, and one record per step.
current_config = dict(BASELINE_CONFIG)
reference_result = None
steps = []  # one dict per step: name, change, result, kept


def parameter_count(result, label_type="fine"):
    """Trainable and frozen parameters of an experiment's model (all seeds share one architecture)."""
    return result.runs_for(label_type)[0].parameter_count


def steps_table():
    """The steps so far, one row each: validation accuracy (mean ± std over seeds, in percent), size and speed."""
    def percent(result, label_type):
        return f"{100 * result.mean_validation_accuracy(label_type):.1f} ± {100 * result.std_validation_accuracy(label_type):.1f}"
    return pd.DataFrame({
        "step": [step["name"] for step in steps],
        "change": [step["change"] for step in steps],
        "coarse val acc %": [percent(step["result"], "coarse") for step in steps],
        "fine val acc %": [percent(step["result"], "fine") for step in steps],
        "parameters (fine)": [parameter_count(step["result"]) for step in steps],
        "s/epoch": [round(np.mean([run.median_seconds_per_epoch for run in step["result"].runs]), 2) for step in steps],
        "kept": [step["kept"] for step in steps],
    })


def run_step(name, change, check_starting_loss=False):
    """Change ONE entry of the current configuration, run it, draw it, apply the rule, update the chain."""
    global current_config, reference_result
    assert len(change) == 1 and all(current_config[key] != value for key, value in change.items()), (
        f"a step changes exactly one entry of the configuration, got {change}")
    new_config = {**current_config, **change}
    print(f"{name}: change {change}")
    if check_starting_loss:
        print_starting_loss(new_config)
    result = train_config(f"{PREFIX}_{name}", new_config)
    print(f"parameters (fine): {parameter_count(reference_result):,} -> {parameter_count(result):,} "
          f"({parameter_count(result) - parameter_count(reference_result):+,})")
    figure = plot_training_curves(result, reference=reference_result)
    decision = decide_keep(result, reference_result)
    print(decision.reason)
    print("KEPT" if decision.keep else "DROPPED (the next step builds on the unchanged reference)")
    steps.append({"name": name, "change": change, "result": result, "kept": decision.keep})
    if decision.keep:
        current_config, reference_result = new_config, result


# %% [markdown]
# ## STEP 0: BASELINE
#
# _TODO writer: the starting network (Input, Normalization, two blocks of convolution + ReLU + max pooling, Flatten, Dense 128, output), Adam 1e-3, no augmentation, no callbacks; what to expect before the run (the starting loss is ln K)._

# %%
print_starting_loss(current_config)

# %%
baseline_result = train_config(f"{PREFIX}_baseline", current_config)
figure = plot_training_curves(baseline_result)
reference_result = baseline_result
steps.append({"name": "baseline", "change": "-", "result": baseline_result, "kept": True})
print(f"parameters (coarse / fine): {parameter_count(baseline_result, 'coarse'):,} / {parameter_count(baseline_result):,}")
print(f"validation accuracy: coarse {100 * baseline_result.mean_validation_accuracy('coarse'):.1f}%, fine {100 * baseline_result.mean_validation_accuracy('fine'):.1f}% (mean of 3 seeds)")

# %% [markdown]
# _TODO writer: what happened in step 0: the numbers, the train/validation gap and where the validation curve peaks; the last epoch is what we score (Protocol 2)._
# _TODO writer: one-sentence hook to step 1._

# %% [markdown]
# ## STEP 1: DEPTH
#
# _TODO writer: what we saw in step 0 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what depth is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("depth", {"widths": (16, 32, 64)})

# %% [markdown]
# _TODO writer: what happened in step 1: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 2._

# %% [markdown]
# ## STEP 2: GLOBAL AVERAGE POOLING
#
# _TODO writer: what we saw in step 1 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what global average pooling is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("gap", {"head": "gap"}, check_starting_loss=True)

# %% [markdown]
# _TODO writer: what happened in step 2: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 3._

# %% [markdown]
# ## STEP 3: BATCH NORMALIZATION
#
# _TODO writer: what we saw in step 2 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what batch normalization is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
# The check: Keras 3 batch normalization defaults to axis=-1, which under channels_first is the image width.
# We build the model of this step and assert that every BatchNormalization layer normalizes axis 1 (the channels).
candidate_model = model_builder({**current_config, "batch_norm": True})(100)
batch_norm_layers = [layer for layer in candidate_model.layers if isinstance(layer, keras.layers.BatchNormalization)]
assert batch_norm_layers and all(layer.axis == 1 for layer in batch_norm_layers)
print(f"{len(batch_norm_layers)} BatchNormalization layers, all with axis = 1; gamma shapes:",
      sorted({tuple(layer.gamma.shape) for layer in batch_norm_layers}))

# %%
run_step("batch_norm", {"batch_norm": True})

# %% [markdown]
# _TODO writer: what happened in step 3: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 4._

# %% [markdown]
# ## STEP 4: LEARNING RATE
#
# _TODO writer: what we saw in step 3 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what learning rate is, in plain words, and what it adds to the network (parameters are printed below)._

# %% [markdown]
# _TODO writer: the mini-sweep is a rough pilot with one seed (seed 100, which no experiment uses), not a decision by the rule._

# %%
sweep_scores = {}
for learning_rate in (0.003, 0.01, 0.03):
    sweep_config = {**current_config, "learning_rate": learning_rate}
    sweep_result = train_config(f"{PREFIX}_lr_sweep_{learning_rate}", sweep_config, seeds=(100,))
    sweep_scores[learning_rate] = (sweep_result.mean_validation_accuracy("coarse"),
                                   sweep_result.mean_validation_accuracy("fine"))
for learning_rate, (coarse, fine) in sweep_scores.items():
    print(f"learning rate {learning_rate}: coarse {100 * coarse:.1f}% | fine {100 * fine:.1f}% | mean {50 * (coarse + fine):.1f}%")
picked_learning_rate = max(sweep_scores, key=lambda learning_rate: sum(sweep_scores[learning_rate]))
print("picked learning rate (best mean of coarse and fine):", picked_learning_rate)

# %%
run_step("learning_rate", {"learning_rate": picked_learning_rate})

# %% [markdown]
# _TODO writer: what happened in step 4: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 5._

# %% [markdown]
# ## STEP 5: COSINE SCHEDULE
#
# _TODO writer: what we saw in step 4 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what cosine schedule is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("cosine", {"schedule": "cosine"})

# %% [markdown]
# _TODO writer: what happened in step 5: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 6._

# %% [markdown]
# ## STEP 6: DOUBLE CONVOLUTIONS
#
# _TODO writer: what we saw in step 5 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what double convolutions is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("double_conv", {"convs_per_stage": 2})

# %% [markdown]
# _TODO writer: what happened in step 6: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 7._

# %% [markdown]
# ## STEP 7: WIDTH
#
# _TODO writer: what we saw in step 6 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what width is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("width", {"widths": tuple(2 * width for width in current_config["widths"])})

# %% [markdown]
# _TODO writer: what happened in step 7: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 8._

# %% [markdown]
# ## STEP 8: AUGMENTATION
#
# _TODO writer: what we saw in step 7 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what augmentation is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("augmentation", {"augmentation": True})

# %% [markdown]
# _TODO writer: what happened in step 8: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 9._

# %% [markdown]
# ## STEP 9: LABEL SMOOTHING
#
# _TODO writer: what we saw in step 8 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what label smoothing is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("label_smoothing", {"label_smoothing": 0.1})

# %% [markdown]
# _TODO writer: what happened in step 9: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 10._

# %% [markdown]
# ## STEP 10: DROPOUT
#
# _TODO writer: what we saw in step 9 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what dropout is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
run_step("dropout", {"dropout_rate": 0.3}, check_starting_loss=True)

# %% [markdown]
# _TODO writer: what happened in step 10: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step 11._

# %% [markdown]
# ## STEP 11: WEIGHT DECAY
#
# _TODO writer: what we saw in step 10 (a number or a curve, quoted) and the problem it points to._
# _TODO writer: the idea: what weight decay is, in plain words, and what it adds to the network (parameters are printed below)._

# %%
# Adam's weight decay is decoupled: every update multiplies a weight by (1 - learning_rate * weight_decay), so over
# the run the weights shrink by about exp(-sum of learning_rate * weight_decay). We choose weight_decay so that
# the sum is 1 at the peak learning rate (weights shrink to about exp(-1) = 0.37); a cosine schedule averages half
# the peak, so its sum is about 0.5 (weights shrink to about 0.61).
peak_learning_rate = current_config["learning_rate"]
total_steps = EPOCHS * STEPS_PER_EPOCH
weight_decay = float(f"{1 / (peak_learning_rate * total_steps):.3g}")  # 3 significant digits keep it readable
print(f"peak learning rate {peak_learning_rate} x {total_steps} steps: weight decay = 1 / (lr x steps) = {weight_decay}")
average_learning_rate_factor = 0.5 if current_config["schedule"] == "cosine" else 1.0
total_shrink = math.exp(-average_learning_rate_factor * peak_learning_rate * weight_decay * total_steps)
print(f"schedule {current_config['schedule']}: total shrink of the weights over the run is about {total_shrink:.2f}")

# %%
run_step("weight_decay", {"weight_decay": weight_decay})

# %% [markdown]
# _TODO writer: what happened in step 11: how it shows in the numbers and curves (train/validation gap, speed, noise), the verdict and the threshold, dropped steps said plainly._
# _TODO writer: one-sentence hook to step the final test._

# %% [markdown]
# ## THE FINAL MODEL ON THE TEST SET
#
# _TODO writer: the final model is the last kept configuration, already trained; the test set is touched once, here; how to read validation versus test (selection bias plus noise, the standard error of the difference is about 0.85 points at 50%)._

# %%
final_config = current_config
final_build_model = model_builder(final_config)
final_datasets = DATASETS[final_config["augmentation"]]
print("final experiment:", reference_result.experiment_name, "| configuration:", final_config)

test_scores = evaluate_final_model(
    reference_result, final_build_model, final_datasets, cifar.coarse_label_of_fine_label, RUNS_DIR)
validation_fine_as_coarse = coarse_accuracy_of_fine_runs(
    reference_result, final_build_model, final_datasets["fine"]["validation"], cifar.coarse_label_of_fine_label, RUNS_DIR)
validation_scores = {
    "coarse": [run.validation_accuracy for run in reference_result.runs_for("coarse")],
    "fine": [run.validation_accuracy for run in reference_result.runs_for("fine")],
    "fine_as_coarse": validation_fine_as_coarse,
}


def mean_and_std_percent(accuracies):
    """'mean ± sample std' of accuracies, in percent."""
    return f"{100 * np.mean(accuracies):.1f} ± {100 * np.std(accuracies, ddof=1):.1f}"


final_table = pd.DataFrame({
    "validation %": {name: mean_and_std_percent(accuracies) for name, accuracies in validation_scores.items()},
    "test %": {name: mean_and_std_percent(test_scores[name]) for name in validation_scores},
})
final_table["test - validation (points)"] = [
    round(100 * (np.mean(test_scores[name]) - np.mean(validation_scores[name])), 1) for name in validation_scores]
print("accuracy as mean ± std over 3 seeds (fine_as_coarse: the fine model's prediction mapped to its superclass)")
print(final_table.to_string())

# %% [markdown]
# _TODO writer: what the final numbers say, validation versus test._

# %% [markdown]
# ## SUMMARY
#
# _TODO writer: the journey in one table; what we learned in five lines; the hook to chapter 2 (residual connections)._

# %%
print(steps_table().to_string())

# %%
figure = plot_steps([step["result"] for step in steps], [step["kept"] for step in steps])
