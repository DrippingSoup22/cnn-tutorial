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
# ## CHAPTER 1.5: THE TRAINING TOOLKIT
#
# _TODO writer: opening. Chapter 1 ended limited by size and budget, not by memorizing (training 0.77 against validation 0.67, validation still rising at epoch 40). The goal of this chapter: the best plain CNN under a size cap (about 5M parameters, at most 9 convolutions), with a complete toolkit of training tools, each one tuned fairly by a small pilot and judged by the rule of chapter 0. End with the catalog of every tool and the test result._

# %% [markdown]
# ## SETUP
#
# _TODO writer: same setup as chapter 1. Name the environment variables: `CNN_TUTORIAL_RUNS_DIR`, `CHAPTER15_PREFIX` (15), `CHAPTER15_SHORT_EPOCHS` (40), `CHAPTER15_LONG_EPOCHS` (100)._

# %%
import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import dataclasses
import math
import platform
from pathlib import Path

import keras

keras.config.set_image_data_format("channels_first")

import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.transforms import v2

import cnn_tutorial  # sets up the backend too; imported first, it would have done what the lines above do
from cnn_tutorial.data import (
    DATA_DIR,
    Cutout,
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
    ensemble_accuracy,
    evaluate_final_model,
    evaluate_experiment_runs,
    untrained_loss,
)
from cnn_tutorial.plotting import plot_steps, plot_training_curves
from cnn_tutorial.training import LABEL_TYPES, ExperimentResult, run_experiment

RUNS_DIR = Path(os.environ.get("CNN_TUTORIAL_RUNS_DIR", DATA_DIR / "runs"))
PREFIX = os.environ.get("CHAPTER15_PREFIX", "15")
SHORT_EPOCHS = int(os.environ.get("CHAPTER15_SHORT_EPOCHS", 40))
LONG_EPOCHS = int(os.environ.get("CHAPTER15_LONG_EPOCHS", 100))
assert SHORT_EPOCHS < LONG_EPOCHS, "the epochs step must change the budget"
WARMUP_EPOCHS = max(1, round(LONG_EPOCHS / 20))  # 5 epochs of the 100
PILOT_SEED = 100  # used by no main experiment
BATCH_SIZE = 128
LABEL_SMOOTHING = 0.1  # chapter 1's kept value: fixed here, never tuned again
MOMENTUM = 0.9  # SGD, with Nesterov: fixed, not tuned
EMA_MOMENTUM = 0.999

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, running on the CPU")
print("python", platform.python_version(), "| torch", torch.__version__, "| keras", keras.__version__,
      "| torchvision", torchvision.__version__)
print("keras backend:", keras.backend.backend(), "| image data format:", keras.config.image_data_format())
print("DATA_DIR:", DATA_DIR)
print("RUNS_DIR:", RUNS_DIR)
print(f"experiment prefix: {PREFIX} | epochs: {SHORT_EPOCHS} (steps 0-3) and {LONG_EPOCHS} (from step 4) | warmup: {WARMUP_EPOCHS}")

# %% [markdown]
# ## DATA
#
# _TODO writer: same data as chapters 0 and 1 (stratified split 45,000 / 5,000 / 10,000, channel statistics from the training images, both label sets). The training pipeline now depends on the configuration (crop and flip, optional TrivialAugment, optional Cutout), so each dataset is built when a step needs it, and only the latest one is kept in memory._

# %%
cifar = load_cifar100()
train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, seed=0)
mean, std = compute_channel_mean_and_std(cifar.train_images[train_indices])
STEPS_PER_EPOCH = len(train_indices) // BATCH_SIZE  # updates per epoch (the loader drops the last, incomplete batch)

_dataset_cache = {}  # holds only the latest datasets: every variant would cost about 280 MB


def datasets_for(config):
    """The datasets (by label type) whose training pipeline the configuration asks for.

    Pipeline: random crop and flip, then TrivialAugmentWide on the uint8 image if asked, then the conversion to
    float, then Cutout (filled with the mean image colour) if asked.
    """
    key = (config["cutout"], config["trivial_augment"])
    if key not in _dataset_cache:
        _dataset_cache.clear()
        augmentation = standard_cifar_augmentation() + ([v2.TrivialAugmentWide()] if config["trivial_augment"] else [])
        transform = build_training_transform(augmentation)
        if config["cutout"]:
            transform = v2.Compose([transform, Cutout(config["cutout"], tuple(float(value) for value in mean))])
        _dataset_cache[key] = {
            label_type: build_datasets(cifar, label_type, train_indices, validation_indices, transform)
            for label_type in LABEL_TYPES
        }
    return _dataset_cache[key]


datasets = datasets_for({"cutout": None, "trivial_augment": False})
for label_type, label_datasets in datasets.items():
    sizes = {name: len(dataset) for name, dataset in label_datasets.items()}
    print(f"{label_type:>6}: {label_datasets['train'].num_classes} classes, images per split: {sizes}")
del datasets, label_datasets  # the cache below keeps only the datasets of the configuration being run
print("updates per epoch:", STEPS_PER_EPOCH, "| total updates per run:", SHORT_EPOCHS * STEPS_PER_EPOCH, "at",
      SHORT_EPOCHS, "epochs,", LONG_EPOCHS * STEPS_PER_EPOCH, "at", LONG_EPOCHS)

# %% [markdown]
# ## THE PLAN AND THE RULES
#
# _TODO writer: the plan as a list of the 14 steps (he_init, batch_norm, learning_rate, epochs, schedule, size, weight_decay, optimizer, dropout, cutout, trivial_augment, mixing, ema, tta) plus the seed ensemble as an extra, each with the part it changes (the input data, the network, the optimization, the prediction). The rule is the one of chapter 0, unchanged. Changes to the protocol, fixed before any result: (1) every tool is tuned by a pilot (one seed, 100; fine labels only; the budget of the step; the candidates fixed in advance; the best final validation accuracy wins; the pilot is a rough choice, not a decision; the main experiment then runs the picked value and the rule decides); (2) the epochs step is a protocol change, always kept; (3) size cap: about 5M parameters, at most 9 convolutions; (4) inference tools (TTA, ensemble) are judged or reported on the final model; (5) test set touched once, at the end; (6) the tools not tested are listed with the reason in the catalog at the end._

# %% [markdown]
# ## THE FACTORIES
#
# _TODO writer: as chapter 1. `build_cnn` now has a kernel initializer, `size` = (widths, convolutions per block), the head is always global average pooling. `train_config` builds the datasets, the optimizer (Adam or SGD with Nesterov momentum, optional decoupled weight decay, constant or cosine schedule with warmup, optional EMA) and, for MixUp / CutMix, the batch transform. A step changes exactly one entry (`run_step` checks it; the two knobs of one tool, `size` and `optimizer`, are single entries: `optimizer` is the pair (name, learning rate)). `pilot` runs the candidate values with one seed on the fine labels and returns the best._

# %%
def build_cnn(num_classes, size, initialization, batch_norm, dropout_rate, mean, std):
    """A small CNN: normalization, per width [convolutions, max pooling], global average pooling, two dense layers.

    `initialization` is "glorot" (the Keras default everywhere) or "he": He normal for the layers followed by a
    ReLU and zeros for the output layer, so the untrained network predicts every class equally (loss ln K).
    """
    widths, convs_per_stage = size
    kernel_initializer = "he_normal" if initialization == "he" else "glorot_uniform"
    output_initializer = "zeros" if initialization == "he" else "glorot_uniform"
    layers = [keras.Input((3, 32, 32)), build_normalization_layer(mean, std)]
    for width in widths:
        for _ in range(convs_per_stage):
            layers.append(keras.layers.Conv2D(width, 3, padding="same", use_bias=not batch_norm,
                                              kernel_initializer=kernel_initializer))
            if batch_norm:
                layers.append(keras.layers.BatchNormalization(axis=1))  # axis=1: the channels in channels_first
            layers.append(keras.layers.ReLU())
        layers.append(keras.layers.MaxPooling2D())
    layers.append(keras.layers.GlobalAveragePooling2D())
    layers.append(keras.layers.Dense(128, activation="relu", kernel_initializer=kernel_initializer))
    if dropout_rate > 0:
        layers.append(keras.layers.Dropout(dropout_rate))
    layers.append(keras.layers.Dense(num_classes, activation="softmax", kernel_initializer=output_initializer))
    return keras.Sequential(layers)


# A configuration is one dict. A step changes exactly one entry. This is chapter 1's final configuration.
START_CONFIG = {
    "initialization": "glorot", "batch_norm": False,
    "optimizer": ("adam", 1e-3),  # (name, peak learning rate)
    "epochs": SHORT_EPOCHS,
    "schedule": "constant",  # or ("cosine", warmup_epochs)
    "size": ((32, 64, 128), 2),  # (widths, convolutions per block)
    "weight_decay_shrink": None,  # None, or S: the total shrink, see `weight_decay_of`
    "dropout_rate": 0.0,
    "cutout": None,  # None, or the side of the square in pixels
    "trivial_augment": False,
    "mixing": None,  # None, "mixup" or "cutmix"
    "ema_momentum": None,
}


def model_builder(config):
    """The harness's `build_model` factory (number of classes in, fresh model out) for a configuration."""
    return lambda num_classes: build_cnn(
        num_classes, config["size"], config["initialization"], config["batch_norm"], config["dropout_rate"],
        mean, std)


def schedule_parts(config):
    """(peak learning rate, warmup updates, total updates) of a configuration."""
    peak = config["optimizer"][1]
    total = config["epochs"] * STEPS_PER_EPOCH
    warmup = config["schedule"][1] * STEPS_PER_EPOCH if config["schedule"] != "constant" else 0
    return peak, warmup, total


def weight_decay_of(config):
    """The decoupled weight decay for a total shrink S: wd = S / (sum of the learning rate over all updates).

    Every update multiplies a weight by (1 - lr_t * wd), so over the run the weights shrink by about exp(-S).
    The sum comes from the actual schedule: constant: peak * T; cosine with warmup: peak * (warmup / 2 + decay / 2).
    """
    shrink = config["weight_decay_shrink"]
    if shrink is None:
        return None
    peak, warmup, total = schedule_parts(config)
    sum_of_learning_rates = peak * (total if config["schedule"] == "constant" else warmup / 2 + (total - warmup) / 2)
    return float(f"{shrink / sum_of_learning_rates:.3g}")  # 3 significant digits keep it readable


def optimizer_builder(config):
    """The harness's `build_optimizer` factory: Adam or Nesterov SGD, schedule, weight decay and EMA from the configuration."""
    def build_optimizer():
        name, peak, warmup, total = config["optimizer"][0], *schedule_parts(config)
        learning_rate = peak
        if config["schedule"] != "constant":  # warmup 0 is the plain cosine of chapter 1
            learning_rate = keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=0.0 if warmup else peak, decay_steps=total - warmup, alpha=0.0,
                warmup_target=peak if warmup else None, warmup_steps=warmup)
        ema = {"use_ema": True, "ema_momentum": config["ema_momentum"]} if config["ema_momentum"] else {}
        if name == "adam":
            return keras.optimizers.Adam(learning_rate=learning_rate, weight_decay=weight_decay_of(config), **ema)
        return keras.optimizers.SGD(learning_rate=learning_rate, momentum=MOMENTUM, nesterov=True,
                                    weight_decay=weight_decay_of(config), **ema)
    return build_optimizer


def callbacks_builder(config):
    """The harness's `build_callbacks` factory: with EMA, validate and end the training with the averaged weights."""
    return lambda: [keras.callbacks.SwapEMAWeights()] if config["ema_momentum"] else []


def batch_transform_of(config, num_classes):
    """MixUp or CutMix for a label set with `num_classes` classes (they take the one-hot labels), or None."""
    if config["mixing"] is None:
        return None
    transform_class = {"mixup": v2.MixUp, "cutmix": v2.CutMix}[config["mixing"]]
    return transform_class(alpha=1.0, num_classes=num_classes)


# Label smoothing 0.1 is part of the start configuration (chapter 1): with mixing the labels are soft before it.
LOSS = keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)


def train_config(name, config, seeds=(0, 1, 2), label_types=LABEL_TYPES):
    """Run (or load from the cache) the experiment `name` for a configuration: the seeds, the label sets."""
    label_datasets = datasets_for(config)
    runs = []
    for label_type in label_types:  # one call per label set: the mixing transform depends on the number of classes
        part = run_experiment(
            experiment_name=name,
            build_model=model_builder(config),
            build_optimizer=optimizer_builder(config),
            loss=LOSS,
            build_callbacks=callbacks_builder(config),
            datasets_by_label_type=label_datasets,
            epochs=config["epochs"],
            seeds=seeds,
            batch_size=BATCH_SIZE,
            runs_dir=RUNS_DIR,
            verbose=0,  # one log line per epoch would add thousands of lines; the table and figure say it all
            batch_transform=batch_transform_of(config, label_datasets[label_type]["train"].num_classes),
            label_types=(label_type,),
        )
        runs.extend(part.runs)
    return ExperimentResult(name, tuple(runs))


def print_starting_loss(config):
    """Print the loss of the untrained model next to ln(K), for both label sets."""
    for label_type, label_datasets in datasets_for(config).items():
        num_classes = label_datasets["train"].num_classes
        starting_loss = untrained_loss(model_builder(config), label_datasets["validation"], LOSS, seed=0)
        print(f"{label_type:>6}: ln({num_classes}) = {math.log(num_classes):.2f} | loss of the untrained model = {starting_loss:.2f}")


def slug(value):
    """A short folder-name form of a candidate value: 0.002, cosine-5, adam-0.002, 64-128-256x3."""
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], tuple):
        return "-".join(str(width) for width in value[0]) + f"x{value[1]}"
    if isinstance(value, tuple):
        return "-".join(str(part) for part in value)
    return str(value)


def weight_decay_note(config):
    """' | wd ..., exp(-S) ...' for a configuration with weight decay, else an empty string."""
    if config["weight_decay_shrink"] is None:
        return ""
    return f" | weight decay {weight_decay_of(config)}, exp(-S) = {math.exp(-config['weight_decay_shrink']):.2f}"


# State of the chain: the configuration kept so far, its experiment, and one record per step.
current_config = dict(START_CONFIG)
reference_result = None
steps = []  # one dict per step: name, category, change, pilot pick, result, verdict, kept
PILOT_PICKS = {}


def pilot(name, key, values):
    """Rough tuning of one entry: one seed (100), fine labels only, the budget of the step. Returns the best value.

    The candidates never include the current value (the rule decides about the tool, not the pilot). The best final
    validation accuracy wins, without tie-break: one-seed noise is larger than any window.
    """
    scores = {}
    for value in values:
        config = {**current_config, key: value}
        result = train_config(f"{PREFIX}_{name}_pilot_{slug(value)}", config, seeds=(PILOT_SEED,), label_types=("fine",))
        scores[value] = result.mean_validation_accuracy("fine")
        run = result.runs[0]
        print(f"pilot {name} = {slug(value)}: fine validation {100 * scores[value]:.1f}% | {run.parameter_count:,} parameters, "
              f"{run.median_seconds_per_epoch:.2f} s/epoch{weight_decay_note(config)}")
    best = max(scores, key=scores.get)
    print(f"picked {name}: {slug(best)} (one seed, fine labels: a rough choice, not a decision)")
    PILOT_PICKS[name] = slug(best)
    return best


# The category of each step: the part of the pipeline it changes.
CATEGORIES = {
    "start": "-", "he_init": "network", "batch_norm": "network", "learning_rate": "optimization",
    "epochs": "optimization", "schedule": "optimization", "size": "network", "weight_decay": "optimization",
    "optimizer": "optimization", "dropout": "network", "cutout": "data", "trivial_augment": "data",
    "mixing": "data", "ema": "optimization",
}


def parameter_count(result, label_type="fine"):
    """Trainable and frozen parameters of an experiment's model (all seeds share one architecture)."""
    return result.runs_for(label_type)[0].parameter_count


def steps_table():
    """The steps so far, one row each: validation accuracy (mean ± std over seeds, in percent), size and speed."""
    def percent(result, label_type):
        return f"{100 * result.mean_validation_accuracy(label_type):.1f} ± {100 * result.std_validation_accuracy(label_type):.1f}"
    return pd.DataFrame({
        "step": [step["name"] for step in steps],
        "category": [CATEGORIES[step["name"]] for step in steps],
        "change": [str(step["change"]) for step in steps],
        "pilot pick": [PILOT_PICKS.get(step["name"], "-") for step in steps],
        "coarse val acc %": [percent(step["result"], "coarse") for step in steps],
        "fine val acc %": [percent(step["result"], "fine") for step in steps],
        "parameters (fine)": [parameter_count(step["result"]) for step in steps],
        "s/epoch": [round(np.mean([run.median_seconds_per_epoch for run in step["result"].runs]), 2) for step in steps],
        "verdict": [step["verdict"] for step in steps],
    })


def run_step(name, change, check_starting_loss=False, judged=True):
    """Change ONE entry of the current configuration, run it, draw it, apply the rule, update the chain.

    `judged=False` is for the protocol change of the epochs step: the comparison is printed for information and
    the new experiment becomes the reference whatever it says.
    """
    global current_config, reference_result
    assert len(change) == 1 and all(current_config[key] != value for key, value in change.items()), (
        f"a step changes exactly one entry of the configuration, got {change}")
    new_config = {**current_config, **change}
    print(f"{name}: change {change}{weight_decay_note(new_config)}")
    if check_starting_loss:
        print_starting_loss(new_config)
    result = train_config(f"{PREFIX}_{name}", new_config)
    print(f"parameters (fine): {parameter_count(reference_result):,} -> {parameter_count(result):,} "
          f"({parameter_count(result) - parameter_count(reference_result):+,})")
    figure = plot_training_curves(result, reference=reference_result)
    decision = decide_keep(result, reference_result)
    if judged:
        print(decision.reason)
        keep = decision.keep
        verdict = "kept" if keep else "dropped"
        print("KEPT" if keep else "DROPPED (the next step builds on the unchanged reference)")
    else:
        print("for information (not judged, a protocol change):", decision.reason)
        keep, verdict = True, "kept (protocol change)"
        print("KEPT (protocol change: the new experiment is the reference from here on)")
    steps.append({"name": name, "change": change, "result": result, "kept": keep, "verdict": verdict})
    if keep:
        current_config, reference_result = new_config, result


# %% [markdown]
# ## STEP 0: START
#
# _TODO writer: chapter 1's final configuration, trained again under a new name (the chapters stay independent): (32, 64, 128) with two convolutions per block, global average pooling, a dense layer of 128, crop and flip, label smoothing 0.1, Adam 0.001 constant, 40 epochs, no batch normalization. Say it reproduces chapter 1 (validation 67.4 / 53.9, test 66.9 / 54.5) within the noise, and that the starting loss check is as in chapter 1._

# %%
print_starting_loss(current_config)

# %%
start_result = train_config(f"{PREFIX}_start", current_config)
figure = plot_training_curves(start_result)
reference_result = start_result
steps.append({"name": "start", "change": "-", "result": start_result, "kept": True, "verdict": "start"})
print(f"parameters (coarse / fine): {parameter_count(start_result, 'coarse'):,} / {parameter_count(start_result):,}")
print(f"validation accuracy: coarse {100 * start_result.mean_validation_accuracy('coarse'):.1f}%, "
      f"fine {100 * start_result.mean_validation_accuracy('fine'):.1f}% (mean of 3 seeds)")
print("chapter 1 reported 67.4% and 53.9% for the same configuration")

# %% [markdown]
# _TODO writer: results of step 0 (reproduction of chapter 1 within the noise; the diagnosis: training about 0.77 against validation 0.67 on the coarse labels, validation still rising at epoch 40)._

# %% [markdown]
# ## STEP 1: HE INITIALIZATION
#
# _TODO writer: category: network. In general: the starting weights decide how the signal and the gradient scale from layer to layer; He et al. 2015 scale them for ReLU (normal with variance 2 / fan_in) where Keras defaults to Glorot (made for symmetric activations). Here: the kernel initializer of the convolutions and the hidden dense layer goes from `glorot_uniform` to `he_normal`; no knob, so no pilot. The init changes the starting values, so check the starting loss again._

# %%
run_step("he_init", {"initialization": "he"}, check_starting_loss=True)

# %% [markdown]
# _TODO writer: results of step 1._

# %% [markdown]
# ## STEP 2: BATCH NORMALIZATION (SECOND LOOK)
#
# _TODO writer: category: network. In general: BN (Ioffe and Szegedy 2015) renormalizes each channel per batch. What changed since chapter 1 (where it was dropped on a 45k-parameter network): the network is seven times larger and has twice the convolutions. No knob, so no pilot. The axis check as in chapter 1. If BN is dropped here: say that BN's main benefit, a higher learning rate (Ioffe and Szegedy section 4.2.1), is tested in step 3 on the network without it, and that the size candidates with 8 or 9 convolutions in step 6 are then run without BN._

# %%
# The check of chapter 1: Keras batch normalization defaults to axis=-1, the image width under channels_first.
candidate_model = model_builder({**current_config, "batch_norm": True})(100)
batch_norm_layers = [layer for layer in candidate_model.layers if isinstance(layer, keras.layers.BatchNormalization)]
assert batch_norm_layers and all(layer.axis == 1 for layer in batch_norm_layers)
print(f"{len(batch_norm_layers)} BatchNormalization layers, all with axis = 1; gamma shapes:",
      sorted({tuple(layer.gamma.shape) for layer in batch_norm_layers}))

# %%
run_step("batch_norm", {"batch_norm": True})
print("batch normalization in the configuration:", current_config["batch_norm"])

# %% [markdown]
# _TODO writer: results of step 2, and what it means for steps 3 and 6 (see the contingency above)._

# %% [markdown]
# ## STEP 3: LEARNING RATE (SECOND LOOK)
#
# _TODO writer: category: optimization. In general: the step size of Adam. Chapter 1 dropped 0.003 (one pilot, small network that overfit sooner); now the network is bigger and the budget is still 40 epochs. Pilot: 0.002, 0.004, 0.008 (the current 0.001 is not in the pilot: the rule decides). The main experiment always runs for the pilot's best, even if it looks worse than the reference._

# %%
picked_learning_rate = pilot("learning_rate", "optimizer", [("adam", rate) for rate in (0.002, 0.004, 0.008)])

# %%
run_step("learning_rate", {"optimizer": picked_learning_rate})

# %% [markdown]
# _TODO writer: results of step 3 (what changed since chapter 1, and whether the verdict changed)._

# %% [markdown]
# ## STEP 4: EPOCHS (A PROTOCOL CHANGE)
#
# _TODO writer: category: optimization. Not a tool: the budget goes from 40 to 100 epochs from here on, always kept; the user allows more epochs. The 3-seed result becomes the new reference whatever the rule says; the comparison with the 40-epoch reference is printed for information and NOT judged: at a constant learning rate a longer budget may plateau, it pays with a schedule (next step). 100 is chosen for cost (a pilot of the budget would always pick the longest). Done on the small 318k network, about 220 s per run. Last epoch scored, no early stopping. The figure shows both curves._

# %%
run_step("epochs", {"epochs": LONG_EPOCHS}, judged=False)

# %% [markdown]
# _TODO writer: results of step 4 (both curves; whether the longer budget plateaued)._

# %% [markdown]
# ## STEP 5: COSINE SCHEDULE WITH WARMUP (SECOND LOOK)
#
# _TODO writer: category: optimization. In general: lower the learning rate along the run (cosine to 0, Loshchilov and Hutter 2017), optionally after a linear warmup from 0 to the peak. Chapter 1 dropped cosine at 40 epochs on a small network; now there are 100. The knob of this tool is the warmup: 0 or 5 epochs (pilot values). Peak = the current learning rate. Warmup matters more for SGD at a large learning rate (Goyal et al. 2017), which inherits the schedule in step 8._

# %%
# The check of the schedule: warmup 100 updates to the peak 0.1, then a cosine to 0 at update 1000.
check_schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.0, decay_steps=900, alpha=0.0, warmup_target=0.1, warmup_steps=100)
check_values = [float(check_schedule(step)) for step in (0, 50, 100, 550, 1000)]
print("learning rate at updates 0, 50, 100, 550, 1000:", [round(value, 3) for value in check_values])
assert np.allclose(check_values, [0, 0.05, 0.1, 0.05, 0], atol=1e-6)

# %%
picked_schedule = pilot("schedule", "schedule", [("cosine", 0), ("cosine", WARMUP_EPOCHS)])

# %%
run_step("schedule", {"schedule": picked_schedule})

# %% [markdown]
# _TODO writer: results of step 5._

# %% [markdown]
# ## STEP 6: NETWORK SIZE
#
# _TODO writer: category: network. Chapter 1 added width and depth; this is the one step that re-tunes both together for the new regime (a tuning of an existing tool, not a second addition), growing the network up to the handmade cap (about 5M parameters, at most 9 convolutions). Candidates (widths, convolutions per block): (64,128,256)x2; (48,96,192)x3; (64,128,256)x3; (64,128,256,512)x2; the hidden dense layer stays 128. (48,96,192)x3 against (64,128,256)x2 is a deeper-against-wider pair at about equal size. Pilot at the budget of the step with the kept schedule; the best accuracy wins, no tie-break. If BN was dropped, the candidates run without it._

# %%
SIZE_CANDIDATES = [((64, 128, 256), 2), ((48, 96, 192), 3), ((64, 128, 256), 3), ((64, 128, 256, 512), 2)]
assert all(len(widths) * convs <= 9 for widths, convs in SIZE_CANDIDATES), "over the cap of 9 convolutions"
picked_size = pilot("size", "size", SIZE_CANDIDATES)

# %%
run_step("size", {"size": picked_size})

# %% [markdown]
# _TODO writer: results of step 6 (the pilot lines, the pick, the main result, parameters and seconds per epoch)._

# %% [markdown]
# ## STEP 7: WEIGHT DECAY (SECOND LOOK)
#
# _TODO writer: category: optimization. In general: shrink the weights a little at every update (Loshchilov and Hutter 2019, decoupled). Chapter 1 dropped one untuned value on a small network. Strength by the total shrink S = sum of lr_t x wd over the run (weights shrink by about exp(-S)); wd = S / sum of lr_t, from the actual schedule. Facts: Keras decay is decoupled (`var -= var * wd * lr`, momentum never sees it); the standard SGD recipe (lr 0.1, coupled 5e-4, momentum 0.9 amplifies it about 10 times) corresponds to S about 9; AdamW's recommended normalized range corresponds to S about 2-5. The pilot grid S = 1, 3, 10 brackets both. The printed lines show wd and exp(-S)._

# %%
picked_shrink = pilot("weight_decay", "weight_decay_shrink", [1, 3, 10])

# %%
run_step("weight_decay", {"weight_decay_shrink": picked_shrink})

# %% [markdown]
# _TODO writer: results of step 7._

# %% [markdown]
# ## STEP 8: OPTIMIZER
#
# _TODO writer: category: optimization. In general: Adam adapts a step per weight; SGD with momentum takes one global step along a smoothed gradient, and often generalizes better on image classification when its learning rate is tuned. Here Adam is replaced by SGD with Nesterov momentum 0.9 (fixed, not tuned), the schedule of step 5 applies (with its warmup), and the total shrink S of step 7 is kept (if step 7 was dropped there is no decay); wd is recomputed for each learning rate from S. Pilot over the learning rate: 0.05, 0.1, 0.2. The printed lines show wd and exp(-S)._

# %%
picked_sgd = pilot("optimizer", "optimizer", [("sgd", rate) for rate in (0.05, 0.1, 0.2)])

# %%
run_step("optimizer", {"optimizer": picked_sgd})

# %% [markdown]
# _TODO writer: results of step 8._

# %% [markdown]
# ## STEP 9: DROPOUT (SECOND LOOK)
#
# _TODO writer: category: network. In general: switch off a random fraction of the units of the hidden dense layer at every update (Srivastava et al. 2014). Chapter 1 dropped 0.3 on a small network. The head has 128 units, so the grid is low: 0.1 and 0.3 (0.5 would leave about 64 units for 100 classes). Starting loss check as in chapter 1 (dropout is off when predicting)._

# %%
picked_dropout = pilot("dropout", "dropout_rate", [0.1, 0.3])

# %%
run_step("dropout", {"dropout_rate": picked_dropout}, check_starting_loss=True)

# %% [markdown]
# _TODO writer: results of step 9._

# %% [markdown]
# ## STEP 10: CUTOUT
#
# _TODO writer: category: data. In general: erase a random square of each training image (DeVries and Taylor 2017). One square, centre anywhere in the image, clipped at the border (section 3.2: the clipping was critical), filled with the mean colour (zero after the normalization of the model). Pilot: side 8, 12, 16 pixels (the paper's best for CIFAR-100 was 8). It needs no starting loss check (the head and the loss are unchanged)._

# %%
picked_cutout = pilot("cutout", "cutout", [8, 12, 16])

# %%
run_step("cutout", {"cutout": picked_cutout})

# %% [markdown]
# _TODO writer: results of step 10._

# %% [markdown]
# ## STEP 11: TRIVIALAUGMENT
#
# _TODO writer: category: data. In general: a learned-policy augmentation family with no knob: one random operation at a random strength per image (Mueller and Hutter 2021, TrivialAugmentWide), applied on the uint8 image after crop and flip, before the conversion to float and Cutout. No knob, so no pilot._

# %%
run_step("trivial_augment", {"trivial_augment": True})

# %% [markdown]
# _TODO writer: results of step 11._

# %% [markdown]
# ## STEP 12: MIXING IMAGES AND LABELS
#
# _TODO writer: category: data. In general: mix pairs of training images and their labels inside each batch. MixUp (Zhang et al. 2018): a weighted average of two images and of their labels, weight from Beta(1, 1). CutMix (Yun et al. 2019): paste a patch of one image on another, labels mixed by the patch area. The pilot compares the two at alpha 1.0. Label smoothing stays on top. The labels are soft, so the training accuracy is measured against mixed labels and is not comparable with the earlier steps. Two sentences: mixup's ablation prefers a smaller weight decay with mixup (the decay tuned earlier may now over-regularize), and these papers train 200-300 epochs, so at 100 the strong data tools are at a disadvantage. The loss and the head are unchanged, so no starting loss check._

# %%
picked_mixing = pilot("mixing", "mixing", ["mixup", "cutmix"])

# %%
run_step("mixing", {"mixing": picked_mixing})

# %% [markdown]
# _TODO writer: results of step 12._

# %% [markdown]
# ## STEP 13: EXPONENTIAL MOVING AVERAGE OF THE WEIGHTS
#
# _TODO writer: category: optimization. In general: keep a running average of the weights (momentum 0.999) and evaluate that average instead of the raw weights (cousin of SWA). Keras `use_ema=True, ema_momentum=0.999` and the `SwapEMAWeights` callback (validation and the end of training use the averaged weights, so the saved model is the EMA one). Caveat: the batch normalization moving statistics are not averaged (if BN was kept). Expectation stated before the run: with a cosine schedule that anneals to 0, the last epochs barely move the weights, so EMA likely adds nothing; it pays with a constant rate or a short budget. About 10-20% more time. No knob, so no pilot._

# %%
run_step("ema", {"ema_momentum": EMA_MOMENTUM})

# %% [markdown]
# _TODO writer: results of step 13 (against the expectation)._

# %% [markdown]
# ## STEP 14: TEST-TIME AUGMENTATION
#
# _TODO writer: category: inference (no training). In general: predict on the image and on its mirror and average the two softmax outputs. Judged by the rule on the same 3 seeds of the final model (validation), against the same models without it. The rule here is unpaired, though the comparison is paired in reality: it is conservative (one sentence). No knob, no pilot._

# %%
final_config = current_config
final_build_model = model_builder(final_config)
final_datasets = datasets_for(final_config)
final_result = reference_result
print("final experiment:", final_result.experiment_name, "| configuration:", final_config)

# The same models, scored on the validation images and on their mirror images (averaged): one accuracy per seed.
tta_runs = []
for label_type in LABEL_TYPES:
    accuracies = evaluate_experiment_runs(final_result, label_type, final_build_model,
                                          final_datasets[label_type]["validation"], RUNS_DIR, flip_test_time=True)
    tta_runs += [dataclasses.replace(run, validation_accuracy=accuracy)
                 for run, accuracy in zip(final_result.runs_for(label_type), accuracies)]
tta_result = ExperimentResult(f"{final_result.experiment_name} + TTA", tuple(tta_runs))
tta_decision = decide_keep(tta_result, final_result)
print("without TTA:", {label_type: f"{100 * final_result.mean_validation_accuracy(label_type):.1f}%" for label_type in LABEL_TYPES})
print("with TTA:   ", {label_type: f"{100 * tta_result.mean_validation_accuracy(label_type):.1f}%" for label_type in LABEL_TYPES})
print(tta_decision.reason)
use_tta = tta_decision.keep
print("KEPT" if use_tta else "DROPPED (the final model is scored without it)")

# %% [markdown]
# _TODO writer: results of step 14._

# %% [markdown]
# ## STEP 15: ENSEMBLE OF THE SEEDS (AN EXTRA)
#
# _TODO writer: category: inference (no training). In general: average the softmax of several models. Here the 3 seeds of the final model: one number per label set, no spread, so no rule; reported as an extra with TTA if it was kept. It costs three times the prediction time and three trained models, which is why it is an extra._

# %%
ensemble_validation = {
    label_type: ensemble_accuracy(final_result, label_type, final_build_model,
                                  final_datasets[label_type]["validation"], RUNS_DIR, flip_test_time=use_tta)
    for label_type in LABEL_TYPES
}
print("ensemble of the 3 seeds, validation:",
      {label_type: f"{100 * accuracy:.1f}%" for label_type, accuracy in ensemble_validation.items()},
      "| TTA:", use_tta)

# %% [markdown]
# _TODO writer: results of step 15._

# %% [markdown]
# ## THE FINAL MODEL ON THE TEST SET
#
# _TODO writer: the final model is the last configuration kept (describe it from `final_config`). The test set is touched once, here: the 3 seeds of the final model (with TTA if it was kept) and the ensemble. How to read it: many decisions shared the validation set, so its score is optimistic; the standard error of the difference between two scores is about 0.9 points at 50%. The fine model scored on the coarse question as in chapter 1. Compare with chapter 1 (test 66.9 / 54.5)._

# %%
test_scores = evaluate_final_model(  # the one touch of the test set
    final_result, final_build_model, final_datasets, cifar.coarse_label_of_fine_label, RUNS_DIR,
    flip_test_time=use_tta, with_ensemble=True)
validation_scores = {
    "coarse": [run.validation_accuracy for run in (tta_result if use_tta else final_result).runs_for("coarse")],
    "fine": [run.validation_accuracy for run in (tta_result if use_tta else final_result).runs_for("fine")],
    "fine_as_coarse": coarse_accuracy_of_fine_runs(
        final_result, final_build_model, final_datasets["fine"]["validation"], cifar.coarse_label_of_fine_label,
        RUNS_DIR, flip_test_time=use_tta),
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
for label_type in LABEL_TYPES:  # the ensemble is one number: no spread
    final_table.loc[f"ensemble of 3 seeds, {label_type}"] = [
        f"{100 * ensemble_validation[label_type]:.1f}", f"{100 * test_scores[label_type + '_ensemble']:.1f}",
        round(100 * (test_scores[label_type + "_ensemble"] - ensemble_validation[label_type]), 1)]
CHAPTER1_FINAL = {"validation": {"coarse": 67.4, "fine": 53.9}, "test": {"coarse": 66.9, "fine": 54.5}}  # chapter 1, label smoothing step
print(f"accuracy as mean ± std over 3 seeds, with TTA: {use_tta} (fine_as_coarse: the fine model's prediction mapped to its superclass)")
print(final_table.to_string())
print("chapter 1 final model:", CHAPTER1_FINAL)

# %% [markdown]
# _TODO writer: the test result (single models, TTA, ensemble), against chapter 1 and against the validation scores._

# %% [markdown]
# ## SUMMARY
#
# _TODO writer: the journey (start and end numbers, which tools were kept and which dropped, which part of the pipeline gave the gains), the table, the figure, the catalog table, five lessons (draft: each tool has a general effect and a regime where it pays; tuned retests can change a verdict, and say what changed since chapter 1; late tools gave little, the network ran out of easy gains; the budget and the size are part of every verdict; the test set is the honest number), and the hook to chapter 2: why the next gain needs residual connections at the size cap (deeper plain stacks are harder to train, He et al. 2016)._

# %%
print(steps_table().to_string())

# %%
figure = plot_steps([step["result"] for step in steps], [step["kept"] for step in steps])

# %% [markdown]
# ## THE CATALOG
#
# _TODO writer: one line on how to read the table: every tool we can think of for training this network, what it does in general, where it was tested here and the verdict. The tested tools come from the results above; the others are listed with the reason they were left out._

# %%
def verdict_of(step_name):
    """The verdict of a step of this chapter, with the pilot's pick when it had one."""
    step = next(step for step in steps if step["name"] == step_name)
    pick = PILOT_PICKS.get(step_name)
    return step["verdict"] + (f" (pilot pick {pick})" if pick else "")


tta_verdict = ("kept" if use_tta else "dropped") + " (judged on the 3 seeds of the final model)"
CATALOG = [  # (tool, category, what it does, where tested, verdict)
    # tested in this chapter
    ("He initialization", "network", "scales the starting weights for ReLU", "step 1", verdict_of("he_init")),
    ("Batch normalization", "network", "renormalizes each channel per batch", "chapter 1; step 2 here", verdict_of("batch_norm")),
    ("Learning rate", "optimization", "the step size of the optimizer", "chapter 1; step 3 here", verdict_of("learning_rate")),
    ("Number of epochs", "optimization", "the training budget", "step 4", verdict_of("epochs")),
    ("Cosine schedule with warmup", "optimization", "lowers the learning rate along the run, after a linear start", "chapter 1; step 5 here", verdict_of("schedule")),
    ("Network size (width, depth)", "network", "capacity of the network", "chapter 1; step 6 here", verdict_of("size")),
    ("Weight decay", "optimization", "shrinks the weights at every update", "chapter 1; step 7 here", verdict_of("weight_decay")),
    ("SGD with Nesterov momentum", "optimization", "one global step along a smoothed gradient", "step 8", verdict_of("optimizer")),
    ("Dropout", "network", "switches off random units of the dense layer", "chapter 1; step 9 here", verdict_of("dropout")),
    ("Cutout", "data", "erases a random square of the image", "step 10", verdict_of("cutout")),
    ("TrivialAugment", "data", "one random operation per image, random strength", "step 11", verdict_of("trivial_augment")),
    ("MixUp / CutMix", "data", "mixes pairs of images and labels", "step 12", verdict_of("mixing")),
    ("EMA of the weights", "optimization", "evaluates a running average of the weights", "step 13", verdict_of("ema")),
    ("Test-time augmentation (flip)", "inference", "averages the predictions of the image and its mirror", "step 14", tta_verdict),
    ("Ensemble of the seeds", "inference", "averages the predictions of several models", "step 15", "reported as an extra (no rule)"),
    # tested in earlier chapters
    ("Input normalization", "data", "centres and scales the pixels", "chapter 0", "kept"),
    ("Crop and flip augmentation", "data", "random shifts and mirrors of the training images", "chapter 1", "kept in chapter 1"),
    ("Label smoothing", "optimization", "softens the target of the loss", "chapter 1", "kept in chapter 1"),
    ("Global average pooling", "network", "averages each channel before the dense layers", "chapter 1", "kept in chapter 1"),
    ("Depth and width", "network", "capacity of the network", "chapter 1", "kept in chapter 1; re-tuned in step 6"),
    # not tested, with the reason
    ("Activation functions (SiLU, GELU)", "network", "the nonlinearity after each convolution", "not tested", "an architecture detail with small, inconsistent gains at this size; would cost a 100-epoch step"),
    ("Batch size", "optimization", "images per update", "not tested", "mostly a speed knob; its effect on accuracy is tied to the learning rate (Goyal et al. 2017), already tuned"),
    ("Mixed precision", "optimization", "16-bit arithmetic for speed", "not tested", "no speed-up measured here (4.27 against 4.29 s per epoch)"),
    ("AutoAugment / RandAugment", "data", "learned or searched augmentation policies", "not tested", "TrivialAugment represents the family with no knobs"),
    ("Early stopping / best epoch", "optimization", "stops or restores the best epoch", "not tested", "deliberately not used: the protocol scores the last epoch"),
    ("Other schedules (step decay, plateau, one-cycle)", "optimization", "other ways to lower the learning rate", "not tested", "cosine represents the family"),
    ("GroupNorm / LayerNorm", "network", "normalization without batch statistics", "not tested", "made for small batches; ours is 128"),
    ("SpatialDropout / DropBlock", "network", "dropout for convolution maps", "not tested", "the convolutional cousins of step 9"),
    ("SWA (stochastic weight averaging)", "optimization", "averages weights along the run", "not tested", "the cousin of EMA"),
    ("Knowledge distillation", "optimization", "learns from a trained teacher", "not tested", "needs a trained teacher"),
    ("Input resolution / max pooling against strided convolutions", "network", "architecture choices", "not tested", "architecture choices outside the toolkit"),
    ("Multi-crop TTA", "inference", "averages predictions over several crops", "not tested", "the flip is the cheap representative"),
    ("SGD momentum value and Nesterov", "optimization", "the smoothing of the gradient", "not tested", "fixed at the standard 0.9, Nesterov"),
    ("Gradient clipping, SAM, lookahead", "optimization", "optimizer add-ons", "not tested", "beyond a first toolkit"),
    ("Residual connections, stochastic depth, squeeze-and-excitation", "network", "ways to build deeper or smarter blocks", "not tested", "residual era: chapter 2"),
]
catalog_table = pd.DataFrame(CATALOG, columns=["tool", "category", "what it does", "where tested", "verdict"])
print(catalog_table.to_string(index=False))
