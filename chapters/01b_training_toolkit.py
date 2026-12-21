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
# In chapter 1 we built a small convolutional network for CIFAR-100, one change at a time. It ended at 67.4% (coarse labels) and 53.9% (fine labels) on the validation set, and 66.9% and 54.5% on the test set.
# Its curves said something precise: training accuracy about 0.77 against 0.67 for validation on the coarse labels, and validation still rising at epoch 40. The network was no longer mainly memorizing; it was limited by its size and its budget.
# This chapter asks how far the same kind of network can go. It stays a plain stack of convolutions, with no residual connections and no pretrained weights, and it stays handmade: at most about 5 million parameters and 9 convolution layers. We call this the size cap.
# Inside the cap we build a toolkit. Every training tool we can think of gets a step or, failing that, a line in the catalog, and each step says which part of the pipeline it changes: the input data, the network, the optimization (how the weights are updated) or the prediction (what we do with the trained network when it answers).

# %% [markdown]
# ## SETUP
#
# The setup is the one of chapters 0 and 1: Keras 3 on the PyTorch backend, the `channels_first` image layout, and the backend chosen before Keras is imported.
# Environment variables let us run the notebook without editing it: they set the runs folder, the experiment prefix and the two epoch budgets (40 for steps 0 to 3, 100 from step 4).

# %%
#| label: ch15-setup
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
# The data is the one of chapters 0 and 1: the same stratified split (45,000 training, 5,000 validation and 10,000 test images), channel statistics from the training images only, and both label sets, coarse (20 classes) and fine (100). The training pipeline now depends on the configuration, so each dataset is built when a step needs it.

# %%
#| label: ch15-data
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
# We start from chapter 1's final network and change one thing at a time. Step 0 trains it again; steps 1 to 14 are:
# 1. He initialization (the network: its starting weights);
# 2. batch normalization, second look (the network);
# 3. learning rate, second look (the optimization);
# 4. epochs, 40 to 100 (the optimization; a protocol change, see below);
# 5. cosine schedule with warmup, second look (the optimization);
# 6. network size, width and depth together (the network);
# 7. weight decay, second look (the optimization);
# 8. SGD with Nesterov momentum instead of Adam (the optimization);
# 9. dropout, second look (the network);
# 10. Cutout (the input data);
# 11. TrivialAugment (the input data);
# 12. MixUp or CutMix (the input data);
# 13. an exponential moving average of the weights (the optimization);
# 14. test-time augmentation (the prediction).
# After step 14 comes an extra, the ensemble of the three seeds (also the prediction).
# The rule is the one of chapter 0: 3 seeds on both label sets, compared with the last change we kept, which we keep if it is better than the noise (two pooled standard deviations) on at least one label set and worse on none.
# Some things are new, fixed before we saw any result. Every tool with a knob gets a pilot: each candidate value, fixed in advance, is trained once (seed 100, used by no main experiment) on the fine labels only, and the best final validation accuracy wins. One seed is noisy, so this is a rough choice: the main experiment runs the pick with 3 seeds and the rule decides. The epochs step is a protocol change, not a tool: the budget goes from 40 to 100 epochs and stays. A candidate outside the size cap is never run.
#

# %% [markdown]
# ## THE FACTORIES
#
# The factories are those of chapter 1, grown to hold the new tools: a configuration is still a plain dictionary, and `START_CONFIG` is chapter 1's final network.
# `build_cnn` takes a `size` (widths, convolutions per block) and an `initialization`; the optimizer factory builds Adam or Nesterov SGD with an optional cosine schedule, warmup, weight decay and moving average; MixUp and CutMix mix each training batch.
#

# %%
#| label: ch15-build-cnn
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
PILOT_LOG = []  # one record per pilot run, for the book's CSV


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
        PILOT_LOG.append({"tool": name, "candidate": slug(value), "fine_validation": scores[value],
                          "parameters": run.parameter_count, "seconds_per_epoch": run.median_seconds_per_epoch})
        print(f"pilot {name} = {slug(value)}: fine validation {100 * scores[value]:.1f}% | {run.parameter_count:,} parameters, "
              f"{run.median_seconds_per_epoch:.2f} s/epoch{weight_decay_note(config)}")
    best = max(scores, key=scores.get)
    print(f"picked {name}: {slug(best)} (one seed, fine labels: a rough choice, not a decision)")
    PILOT_PICKS[name] = slug(best)
    for record in PILOT_LOG:
        if record["tool"] == name:
            record["picked"] = record["candidate"] == slug(best)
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
    steps.append({"name": name, "change": change, "result": result, "kept": keep, "verdict": verdict,
                  "decision": decision, "judged": judged, "reference_name": reference_result.experiment_name})
    if keep:
        current_config, reference_result = new_config, result


# %% [markdown]
# ## STEP 0: START
#
# We start from chapter 1's final configuration, trained again under a new name so that each chapter can run alone: three blocks of two convolutions with widths (32, 64, 128), global average pooling, a dense layer of 128 units, crop and flip, label smoothing 0.1, Adam at a constant 0.001, 40 epochs, no batch normalization.
# It is the reference of step 1, and we expect it to reproduce chapter 1 within the noise. The starting-loss check is the one of chapter 1: an untrained network spreads its probability evenly, so its loss should be about ln K, 3.00 for 20 classes and 4.61 for 100.

# %%
#| label: ch15-starting-loss
print_starting_loss(current_config)

# %%
#| label: ch15-step-start
start_result = train_config(f"{PREFIX}_start", current_config)
figure = plot_training_curves(start_result)
reference_result = start_result
steps.append({"name": "start", "change": "-", "result": start_result, "kept": True, "verdict": "start", "judged": False})
print(f"parameters (coarse / fine): {parameter_count(start_result, 'coarse'):,} / {parameter_count(start_result):,}")
print(f"validation accuracy: coarse {100 * start_result.mean_validation_accuracy('coarse'):.1f}%, "
      f"fine {100 * start_result.mean_validation_accuracy('fine'):.1f}% (mean of 3 seeds)")
print("chapter 1 reported 67.4% and 53.9% for the same configuration")

# %% [markdown]
# The check passes: the untrained loss is 3.00 and 4.61. The network has 306,100 parameters (coarse) and 316,420 (fine) and reaches 67.2% and 53.1%, against 67.4% and 53.9% in chapter 1.
# The differences, -0.2 and -0.8 points, are inside the noise (the seed-to-seed standard deviation is 1.1 and 0.8 points), as expected: GPU arithmetic is not exactly repeatable, as chapter 0 showed.
# The figure repeats the opening diagnosis: training accuracy near 0.77 (coarse) and 0.66 (fine) against 0.67 and 0.53 for validation, which is still creeping up at epoch 40. The gap is moderate, so we try the cheapest change first, the starting weights.

# %% [markdown]
# ## STEP 1: HE INITIALIZATION
#
# This step changes the network, but only its starting values. He et al. (2015) chose the scale for ReLU networks: normally distributed weights with variance 2 / fan_in, where fan_in is the number of inputs of a unit. Keras defaults to Glorot initialization, made for symmetric activations such as tanh. Here the convolutions and the hidden dense layer go from `glorot_uniform` to `he_normal`.
# A trial run showed that He weights with a Glorot output layer started at a loss of 5.38 (coarse) and 8.13 (fine) instead of ln K, so the step pairs He weights with a zero output layer: all logits start at 0 and the loss is exactly ln K. This is one scheme, not two changes.
# The change: `initialization` goes from "glorot" to "he". The weights changed, so we check the starting loss again.

# %%
#| label: ch15-step-he-init
run_step("he_init", {"initialization": "he"}, check_starting_loss=True)

# %% [markdown]
# The check passes: 3.00 and 4.61, exactly ln K.
# The result is the same: coarse -0.3 points (threshold 1.6), fine -0.6 (threshold 1.9). Dropped. Validation ends at 66.9% and 52.5%, against 67.2% and 53.1%, and in the figure the curves lie on the grey ones from the first epoch to the last.
# This is a neutral result, and the network goes on with the Keras default. Next, batch normalization, which chapter 1 dropped.

# %% [markdown]
# ## STEP 2: BATCH NORMALIZATION (SECOND LOOK)
#
# This step changes the network. Batch normalization (Ioffe & Szegedy 2015) recenters and rescales each channel after a convolution to mean 0 and spread 1 over the current batch, then applies a learned scale and shift, which usually makes training steadier.
# Chapter 1 dropped it on a network of 45,000 parameters (coarse -1.9 points, worse; fine the same): it learned faster and then overfit sooner. We guessed it might help a bigger network, and this one is seven times larger with twice the convolutions.
# It goes after each convolution and before the ReLU, and we drop the convolution's bias because the learned shift replaces it. The cell below repeats the axis check of chapter 1: Keras normalizes the last axis by default, the image width in our `channels_first` layout, so we pass `axis=1` and assert it.
# The change: `batch_norm` goes from False to True.

# %%
#| label: ch15-batch-norm-check
# The check of chapter 1: Keras batch normalization defaults to axis=-1, the image width under channels_first.
candidate_model = model_builder({**current_config, "batch_norm": True})(100)
batch_norm_layers = [layer for layer in candidate_model.layers if isinstance(layer, keras.layers.BatchNormalization)]
assert batch_norm_layers and all(layer.axis == 1 for layer in batch_norm_layers)
print(f"{len(batch_norm_layers)} BatchNormalization layers, all with axis = 1; gamma shapes:",
      sorted({tuple(layer.gamma.shape) for layer in batch_norm_layers}))

# %%
#| label: ch15-step-batch-norm
run_step("batch_norm", {"batch_norm": True})
print("batch normalization in the configuration:", current_config["batch_norm"])

# %% [markdown]
# Batch normalization is kept this time: fine +2.7 points (threshold 1.7), better; coarse +0.4 (threshold 1.5), the same. Validation goes to 67.6% and 55.8%. An epoch is slower, 2.20 s against 1.64 s, and 1,344 parameters are added.
# The figure shows the pattern of chapter 1. The network learns faster: the validation curve is above the grey one for the first 12 to 20 epochs (coarse about 12, fine about 20), and the training accuracy ends higher, about 0.82 against 0.77 (coarse) and 0.72 against 0.66 (fine). The validation curve zigzags more.
# What changed is the end. In chapter 1 the reference caught up and passed it; now the new curve stays level on the coarse labels and ends above on the fine ones. The verdict went from dropped to kept. Our guess is that the bigger, deeper network gains more from having its signal kept in range.
# Ioffe and Szegedy's main claim is that batch normalization allows much higher learning rates (their section 4.2.1). That is the next question.

# %% [markdown]
# ## STEP 3: LEARNING RATE (SECOND LOOK)
#
# This step changes the optimization. The learning rate is the size of the step Adam takes at each update: too small and training is slow, too large and it overshoots or diverges. We have used 0.001 since chapter 1.
# Chapter 1 dropped 0.003 on a network that overfit sooner. Now the network is bigger and has batch normalization, which should tolerate larger steps.
# The pilot tries 0.002, 0.004 and 0.008 (the current 0.001 is not in it: the rule decides about that one), and the main experiment runs the pick.
# The change: `optimizer` goes from ("adam", 0.001) to ("adam", the pick).

# %%
#| label: ch15-pilot-learning-rate
picked_learning_rate = pilot("learning_rate", "optimizer", [("adam", rate) for rate in (0.002, 0.004, 0.008)])

# %%
#| label: ch15-step-learning-rate
run_step("learning_rate", {"optimizer": picked_learning_rate})

# %% [markdown]
# The pilot ranks the values opposite to what we hoped: the smaller, the better. 0.002 gives 56.6%, 0.004 gives 55.1% and 0.008 gives 54.0%. We take 0.002. So batch normalization did not allow a higher rate here: the pilot's best is the smallest of the three.
# With 3 seeds it is kept: coarse +2.3 points (threshold 1.3), better; fine +0.1 (threshold 2.3), the same. Validation goes to 69.9% and 55.9%.
# The verdict changed since chapter 1, where 0.003 was dropped, but the value is different (0.002), the context is bigger (a longer pilot budget and batch normalization), and the gain is on the coarse labels only. In the figure the training accuracy is higher (about 0.83 on the coarse labels) and the noisy validation curve is a little above the grey one.

# %% [markdown]
# ## STEP 4: EPOCHS (A PROTOCOL CHANGE)
#
# This step is a change of protocol, not a tool. The budget goes from 40 to 100 epochs, here and in every later step.
# We always keep it: the result becomes the new reference whatever the rule says, and the comparison with the 40-epoch reference is printed only for information. We do not judge it because at a constant rate a longer budget may simply plateau; it pays when the rate is lowered along the way, which is the next step. 100 is chosen for cost: a pilot over the budget would always pick the longest value.
# We run it on the small network, where it is cheap. The change: `epochs` goes from 40 to 100.

# %%
#| label: ch15-step-epochs
run_step("epochs", {"epochs": LONG_EPOCHS}, judged=False)

# %% [markdown]
# For information, the 100-epoch runs are +1.1 points (coarse, threshold 1.4) and +2.0 (fine, threshold 2.5) above the 40-epoch reference: the same, within the noise. Validation goes to 70.9% and 57.9%, and this experiment is the reference from here on.
# The figure says why the gain is small: the validation curve follows the grey one until epoch 40 and then goes almost flat (about 0.70 to 0.71 on the coarse labels and 0.57 to 0.58 on the fine ones from epoch 45 to 100), while the training accuracy keeps rising, to about 0.91 (coarse) and 0.84 (fine), so the gap widens.

# %% [markdown]
# ## STEP 5: COSINE SCHEDULE WITH WARMUP (SECOND LOOK)
#
# This step changes the optimization. The cosine schedule (Loshchilov & Hutter 2017) follows half a cosine wave from the peak rate down to 0 at the last update: large steps early, tiny steps late. An optional warmup starts the rate at 0 and raises it linearly to the peak over the first updates. Goyal et al. (2017) used a warmup for SGD at large rates (with very large batches); we keep the 5 epochs without testing them again for SGD, which inherits this schedule in step 8.
# Chapter 1 dropped the cosine schedule at 40 epochs (coarse -1.1 points, worse; fine the same) and guessed that a schedule pays when the budget is long. Now it is, and we have just seen a plateau. The peak is the current rate, 0.002; the pilot compares no warmup with 5 epochs.
# The cell below checks it on a toy case.
# The change: `schedule` goes from "constant" to ("cosine", the pick).

# %%
#| label: ch15-schedule-check
# The check of the schedule: warmup 100 updates to the peak 0.1, then a cosine to 0 at update 1000.
check_schedule = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.0, decay_steps=900, alpha=0.0, warmup_target=0.1, warmup_steps=100)
check_values = [float(check_schedule(step)) for step in (0, 50, 100, 550, 1000)]
print("learning rate at updates 0, 50, 100, 550, 1000:", [round(value, 3) for value in check_values])
assert np.allclose(check_values, [0, 0.05, 0.1, 0.05, 0], atol=1e-6)

# %%
#| label: ch15-pilot-schedule
picked_schedule = pilot("schedule", "schedule", [("cosine", 0), ("cosine", WARMUP_EPOCHS)])

# %%
#| label: ch15-step-schedule
run_step("schedule", {"schedule": picked_schedule})

# %% [markdown]
# The pilot cannot tell the two apart: 62.1% with no warmup and 62.3% with 5 epochs. We take 5 epochs, as the pilot rule says.
# The main result is the largest gain so far: coarse +4.2 points (threshold 0.9), fine +4.5 (threshold 1.8). Validation goes to 75.2% and 62.3%, and an epoch takes 2.33 s.
# In the figure the new validation curve follows the grey one for about 40 epochs, then keeps rising while the grey one is flat; it is smooth, and it settles as the rate goes to 0. The training accuracy reaches 0.94 (coarse) and 0.88 (fine).
# So the verdict has changed since chapter 1, for the reason we guessed there: the budget is long enough for the small steps at the end to pay. The gap between training and validation is still 19 points on the coarse labels. Before regularizing it, we give the network more room.

# %% [markdown]
# ## STEP 6: NETWORK SIZE
#
# This step changes the network. Chapter 1 added depth and width and found that more room helped every time. Now the network has batch normalization, a long budget and a schedule that lets it settle, so the right size may differ. This one step re-tunes width and depth together: a tuning of a tool we already have, not a second addition.
# We grow the network up to the size cap. The candidates, (widths, convolutions per block) and fixed in advance, are (64, 128, 256) with 2 convolutions per block; (48, 96, 192) with 3; (64, 128, 256) with 3; and (64, 128, 256, 512) with 2. The hidden dense layer stays at 128 units. The first two have about the same number of parameters, so they ask a clean question: deeper or wider?
# The pilot trains each candidate for 100 epochs with the schedule we kept, and the best accuracy wins: we want the highest accuracy the cap allows. The change: `size` goes from ((32, 64, 128), 2) to the pick.

# %%
#| label: ch15-pilot-size
SIZE_CANDIDATES = [((64, 128, 256), 2), ((48, 96, 192), 3), ((64, 128, 256), 3), ((64, 128, 256, 512), 2)]
assert all(len(widths) * convs <= 9 for widths, convs in SIZE_CANDIDATES), "over the cap of 9 convolutions"
picked_size = pilot("size", "size", SIZE_CANDIDATES)

# %%
#| label: ch15-step-size
run_step("size", {"size": picked_size})

# %% [markdown]
# The pilot ranks the candidates roughly by size: 66.1% for (64, 128, 256) x 2 (1.19 million parameters), 68.0% for (48, 96, 192) x 3 (1.12 million), 70.7% for (64, 128, 256) x 3 (1.97 million) and 71.7% for (64, 128, 256, 512) x 2 (4.77 million). There is one exception: the deeper 1.12 million network beat the wider 1.19 million one, by 1.9 points (one seed, so a hint, not a result). The pick is the biggest network, with 8 convolutions. It is a one-seed choice at the edge of the grid: a larger value was not tried, and nothing larger was allowed, so a bigger network might do better.
# The main experiment gives the largest single gain of the chapter: coarse +6.4 points (threshold 0.8), fine +9.4 (threshold 0.9). Validation goes to 81.6% and 71.8%. The parameters grow from 317,764 to 4,769,700, about 15 times, and an epoch takes 3.78 s instead of 2.33 s.
# The figure shows the other side: the training accuracy is close to 1.00 from about epoch 60 on both label sets, while validation is at 0.82 (coarse) and 0.72 (fine). The network now memorizes the training set. Capacity worked, and the regularizers finally have something to do. Weight decay comes first.

# %% [markdown]
# ## STEP 7: WEIGHT DECAY (SECOND LOOK)
#
# This step changes the optimization. Weight decay (Loshchilov & Hutter 2019) keeps the weights small by shrinking every weight a little at each update, so a large weight survives only if the gradient keeps pushing it up. Adam's decay is decoupled: it is applied to the weight directly, not mixed into the gradient.
# Chapter 1 dropped one untuned value (S = 1, see below), on a network that was not memorizing. Now it does.
# We set the strength by the total shrink S: if nothing pushed back, a weight would shrink over the run to exp(-S) of its size, so exp(-S) is the shrink with no gradient. The decay is wd = S divided by the sum of the learning rates over the run, from the actual schedule, and the printed lines show wd and exp(-S). Keras decays every trainable variable (biases, batch normalization scale and shift, the zero output layer), and we leave that as it is.
# The pilot tries S = 1, 3 and 10. At our 100-epoch cosine schedule, the standard SGD recipe (rate 0.1, a coupled decay of 5e-4, momentum 0.9 amplifying it about 10 times) corresponds to an S of about 9, and the range recommended for AdamW to an S of about 2 to 5, so the grid brackets both.
# The change: `weight_decay_shrink` goes from None to the pick.

# %%
#| label: ch15-pilot-weight-decay
picked_shrink = pilot("weight_decay", "weight_decay_shrink", [1, 3, 10])

# %%
#| label: ch15-step-weight-decay
run_step("weight_decay", {"weight_decay_shrink": picked_shrink})

# %% [markdown]
# The pilot gives 72.5% for S = 1 (wd 0.0285), 72.1% for S = 3 (wd 0.0855) and 74.0% for S = 10 (wd 0.285). S = 10 is a very strong decay (with no gradient a weight would shrink to 0.00005 of its size). We pick it, the edge of the grid.
# The main result is kept: coarse +1.7 points (threshold 0.7), fine +1.9 (threshold 0.5). Validation goes to 83.3% and 73.7%.
# The figure has an unusual shape. For about 60 epochs the validation curve lies well below the reference and is noisy; then it climbs, crosses the grey curve near epoch 80 and ends above it, and the training accuracy reaches 1.00 only near epoch 85, instead of 60. Our guess: while the rate is high, the strong decay keeps the weights small and moving, and only when the cosine brings the rate down do they settle.
# The verdict has changed since chapter 1, which used S = 1, probably because the network memorizes now and the value is much stronger (we did not test S = 1 on 3 seeds here; its pilot scored 72.5% against 71.8% for the reference).

# %% [markdown]
# ## STEP 8: OPTIMIZER
#
# This step changes the optimization. Adam gives every weight its own step size, adapted from the history of its gradients. SGD with momentum takes one global step along a smoothed gradient, and often generalizes a little better when its rate is tuned.
# Here Adam is replaced by SGD with Nesterov momentum 0.9 (Keras docs), fixed and not tuned. The cosine schedule with its 5-epoch warmup applies unchanged: Goyal et al. (2017) used a warmup for SGD at large rates (with very large batches), and we keep our 5 epochs without testing them again. The total shrink S = 10 is kept, and wd is recomputed for each rate so that S stays the same.
# The pilot tries rates 0.05, 0.1 and 0.2. The change: `optimizer` goes from ("adam", 0.002) to ("sgd", the pick).

# %%
#| label: ch15-pilot-optimizer
picked_sgd = pilot("optimizer", "optimizer", [("sgd", rate) for rate in (0.05, 0.1, 0.2)])

# %%
#| label: ch15-step-optimizer
run_step("optimizer", {"optimizer": picked_sgd})

# %% [markdown]
# The pilot says the bigger the rate, the better: 72.7% for 0.05, 73.5% for 0.1 and 74.4% for 0.2 (the decay values 0.0114, 0.0057 and 0.00285 keep S at 10). We pick 0.2, the edge of the grid.
# The main result is the same: coarse +0.0 points (threshold 0.7), fine +0.5 (threshold 0.6), just below its threshold. Dropped. Validation ends at 83.3% and 74.2%, against 83.3% and 73.7%, and an epoch takes 3.73 s.
# In the figure the two curves are nearly on top of each other, down to the 1.00 training accuracy: with the schedule and the weight decay in place, the optimizer makes little difference here. We keep Adam.
# The gap is still large, 17 points on the coarse labels and 26 on the fine ones, and the head is the cheapest place to try to close it.

# %% [markdown]
# ## STEP 9: DROPOUT (SECOND LOOK)
#
# This step changes the network. Dropout (Srivastava et al. 2014) switches off a random fraction of the units of a layer at every training update, so no unit can count on a particular partner and the network has to spread what it knows. At prediction time all units are on.
# Chapter 1 dropped a rate of 0.3 on a small network that did not memorize. Now it does, which is the situation dropout was made for. We place it after the hidden dense layer, as before. The grid is low (0.1 and 0.3) because the head has only 128 units: 0.5 would leave about 64 for 100 classes.
# The change: `dropout_rate` goes from 0.0 to the pick.

# %%
#| label: ch15-pilot-dropout
picked_dropout = pilot("dropout", "dropout_rate", [0.1, 0.3])

# %%
#| label: ch15-step-dropout
run_step("dropout", {"dropout_rate": picked_dropout}, check_starting_loss=True)

# %% [markdown]
# The pilot gives 72.9% for 0.1 and 74.2% for 0.3. We pick 0.3, the top of the grid and the value of chapter 1. The starting-loss check passes: 3.00 and 4.61.
# The main result is the same: coarse +0.0 points (threshold 0.8), fine -0.2 (threshold 0.5). Dropped. Validation ends at 83.3% and 73.4%.
# In the figure the training accuracy is a little lower for most of the run, but it still reaches 1.00 and the validation curve lies on the grey one. The verdict is the same as in chapter 1, although the network memorizes now and the rate was tuned.
# Our guess is where the memorizing happens. The head holds about 79,000 of the 4.77 million parameters (fine labels). The rest is in the 8 convolutions, which dropout on the head does not reach, and perhaps weight decay already regularizes them (it acts on the head too).
# Dropout gave nothing more, and we turn to the input data.

# %% [markdown]
# ## STEP 10: CUTOUT
#
# This step changes the input data. Cutout (DeVries & Taylor 2017) erases a random square of each training image, so the network cannot rely on one telltale patch.
# Our version follows the paper: one square, its centre drawn uniformly over the image and clipped at the border (the paper says the clipping was critical, section 3.2), filled with the mean colour of the training images, which is zero after the normalization layer.
# The pilot tries sides of 8, 12 and 16 pixels in an image of 32 (the paper's best for CIFAR-100 was 8, but our network and budget differ).
# The change: `cutout` goes from None to the pick.

# %%
#| label: ch15-pilot-cutout
picked_cutout = pilot("cutout", "cutout", [8, 12, 16])

# %%
#| label: ch15-step-cutout
run_step("cutout", {"cutout": picked_cutout})

# %% [markdown]
# The pilot says the bigger the square, the better: 73.8% for 8, 74.1% for 12 and 74.5% for 16. The spread is 0.7 points, about what one seed can do. We pick 16, half the image width and the edge of the grid.
# The main result is kept, narrowly: coarse +0.6 points (threshold 0.5), fine +0.8 (threshold 0.5), both better. Validation goes to 83.9% and 74.4%.
# In the figure the training accuracy finally comes off the ceiling, to about 0.96 (coarse) and 0.94 (fine) at the end: the network can no longer recite every training image. The validation curves end a little above the grey ones.
# It is a small gain, and the exact size hardly matters. Is a richer augmentation any better?

# %% [markdown]
# ## STEP 11: TRIVIALAUGMENT
#
# This step changes the input data. AutoAugment and RandAugment pick several image operations and their strengths by a policy that has to be searched or tuned. TrivialAugment (Müller & Hutter 2021) removes the knobs: for each image it picks one operation at random (a shear, a rotation, a colour change, a solarization and a few others) and a random strength. We use its "wide" version, with the full range of strengths. It is reported to be competitive with the tuned policies, so it stands for the family.
# It is applied on the 8-bit image after the crop and the flip, before Cutout. It has no knob, so there is no pilot and no starting-loss check.
# The change: `trivial_augment` goes from False to True.

# %%
#| label: ch15-step-trivial-augment
run_step("trivial_augment", {"trivial_augment": True})

# %% [markdown]
# TrivialAugment is kept by the narrowest possible margin: coarse +0.4 points against a threshold of 0.4, better; fine +0.0 (threshold 0.7), the same. Validation goes to 84.3% and 74.4%, and an epoch takes 3.96 s against 3.83 s. With 3 seeds this is about as weak a keep as the rule can give.
# The figure shows a strong augmentation: the training accuracy falls to about 0.76 (coarse) and 0.68 (fine), below the validation accuracy for the first time, because the training images are now harder than the clean validation ones. The validation curve is behind the grey one for most of the run and catches up in the last 15 epochs or so.
# A network trained on harder images learns more slowly, so the 100-epoch budget may hold it back. We keep it because the rule says so.

# %% [markdown]
# ## STEP 12: MIXING IMAGES AND LABELS
#
# This step changes the input data, and the labels with it. MixUp (Zhang et al. 2018) takes a weighted average of two images in a batch and of their labels, with the weight drawn from a Beta distribution. CutMix (Yun et al. 2019) pastes a rectangle of one image onto another and mixes the labels by the area. Both use alpha 1.0 and the pilot compares them.
# A warning for the figure: the training labels are now soft, so the training accuracy is measured against mixed labels and cannot be compared with earlier steps.
# Our guesses for why it may struggle here, none tested: the ablation of the MixUp paper prefers a smaller weight decay with MixUp, and ours is very strong; these papers train for 200 to 300 epochs, so at 100 the strong data tools are at a disadvantage; and the MixUp paper (Zhang et al. 2018, section 3.1) notes that a large alpha leads to underfitting, while here MixUp is stacked on Cutout and TrivialAugment, three data tools at once.
# The change: `mixing` goes from None to the pick.

# %%
#| label: ch15-pilot-mixing
picked_mixing = pilot("mixing", "mixing", ["mixup", "cutmix"])

# %%
#| label: ch15-step-mixing
run_step("mixing", {"mixing": picked_mixing})

# %% [markdown]
# The pilot prefers MixUp, 70.1% against 69.1% for CutMix, and both are far below the 74 or so of the reference. The main result confirms it: coarse -3.3 points (threshold 0.4), fine -4.3 (threshold 0.7), clearly worse. Dropped. Validation ends at 81.0% and 70.1%.
# In the figure the validation curve is below the grey one for the whole run, and it ends far below it.
# The verdict is narrow: MixUp is not shown useless in general, only worse here, under this budget and setup. It is the only clearly harmful step of the chapter.

# %% [markdown]
# ## STEP 13: EXPONENTIAL MOVING AVERAGE OF THE WEIGHTS
#
# This step changes the optimization, in the sense that it changes which weights we evaluate. An exponential moving average (EMA) keeps a running average of the weights, updated at every step as `average = 0.999 * average + 0.001 * weights`, and predicts with the average. With 351 updates per epoch, 0.999 averages over about the last 3 epochs.
# In Keras it is `use_ema=True, ema_momentum=0.999` plus the `SwapEMAWeights` callback. The batch normalization moving statistics are not averaged, but gathered along the raw weights. There is no knob, so no pilot.
# We state the expectation before the run: with a cosine schedule that goes to 0 the weights barely move in the last epochs, so the average will be almost the same as the last weights and EMA will add nothing.
# The change: `ema_momentum` goes from None to 0.999.

# %%
#| label: ch15-step-ema
run_step("ema", {"ema_momentum": EMA_MOMENTUM})

# %% [markdown]
# As predicted, it adds nothing: coarse -0.4 points (threshold 0.7), fine -0.3 (threshold 0.7), the same. Dropped. Validation ends at 83.9% and 74.2%, against 84.3% and 74.4%. It costs 4.61 s per epoch against 3.96 s, about 16% more.
# The middle of the figure is interesting. From about epoch 20 the EMA validation curve is far above the grey one, and at the end the two curves meet. Our reading: averaging smooths the noise of the weights while the rate is high, which is what the cosine schedule does for us at the end.
# There is also a spike in the validation loss around epoch 10 (to about 8 and 11), gone by epoch 25. We have two guesses. One is a mismatch between the averaged weights and the unaveraged batch normalization statistics while the weights move fast. The other is simpler: the average starts from the random initial weights without bias correction, so 0.999^351 = 0.70 of it is still the initial weights after the first epoch, and about 0.37 after 1,000 updates.
# The optimization has run out of easy gains too. What is left is in the prediction.

# %% [markdown]
# ## STEP 14: TEST-TIME AUGMENTATION
#
# This step changes the prediction, and it needs no training. We ask the network twice, once for the image and once for its mirror image, and average the two softmax outputs: two slightly different opinions, usually a little better averaged.
# The final model is the last configuration we kept, the one of the TrivialAugment step. We apply the tool to the same 3 seeds of that model on the validation set and compare with the same models without it. The rule treats the two sets of accuracies as independent, although they come from the same models; a paired comparison would be sharper, so the rule is conservative here.
# It has no knob and no pilot. It doubles the cost of a prediction.

# %%
#| label: ch15-final-tta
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
# Test-time augmentation helps on both label sets: validation goes from 84.3% to 85.1% (coarse, +0.8 points, threshold 0.5) and from 74.4% to 75.4% (fine, +1.0, threshold 0.8). Kept.
# This is slightly more than Cutout gave (+0.6 and +0.8) and more than TrivialAugment (+0.4 and +0.0), for no training at all, so it is the best of the tools after step 7.

# %% [markdown]
# ## STEP 15: ENSEMBLE OF THE SEEDS (AN EXTRA)
#
# This step changes the prediction as well. An ensemble averages the softmax outputs of several models, whose different mistakes partly cancel.
# Here the models are the 3 seeds of the final model, with the mirror trick on top. The result is one number per label set with no spread, so the rule cannot judge it and we report it as an extra. It costs three trained networks and three times the prediction time.

# %%
#| label: ch15-final-ensemble
ensemble_validation = {
    label_type: ensemble_accuracy(final_result, label_type, final_build_model,
                                  final_datasets[label_type]["validation"], RUNS_DIR, flip_test_time=use_tta)
    for label_type in LABEL_TYPES
}
print("ensemble of the 3 seeds, validation:",
      {label_type: f"{100 * accuracy:.1f}%" for label_type, accuracy in ensemble_validation.items()},
      "| TTA:", use_tta)

# %% [markdown]
# The ensemble reaches 86.4% (coarse) and 77.2% (fine) on the validation set, against 85.1% and 75.4% for a single model with the mirror trick: +1.3 and +1.8 points. That is more than any of the late tools gave, at three times the training and prediction cost. It is not part of the single network we are building, so it stays a reference for what averaging can add.

# %% [markdown]
# ## THE FINAL MODEL ON THE TEST SET
#
# The final model is the last configuration we kept: 4 blocks of 2 convolutions with widths (64, 128, 256, 512), so 8 convolutions and 4.77 million parameters, with batch normalization after each. It trains for 100 epochs with Adam (peak rate 0.002, 5 warmup epochs, cosine decay), weight decay S = 10 and label smoothing 0.1, on crop, flip, TrivialAugment and Cutout of 16, and predicts with the mirror trick.
# The test set is touched once, here, for the 3 seeds of this model and for their ensemble. The decisions and pilots of the chapter shared the validation set, so its score is a little optimistic, and the test score is the honest one. With 5,000 and 10,000 images, the standard error of the difference between two scores is about 0.9 points at 50%, so a difference of a point or less between the validation and the test score is noise; comparisons inside the chapter use the same images and the rule.

# %%
#| label: ch15-final-test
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
# The test accuracy is 84.9% on the coarse labels and 75.4% on the fine labels, and the ensemble of the 3 seeds reaches 86.2% and 77.1%. Chapter 1's final model scored 66.9% and 54.5%, so the single model gains +18.0 points (coarse) and +20.9 (fine).
# The test score is within 0.2 points of the validation score everywhere (-0.2, 0.0 and +0.2 for the single models, -0.1 and -0.1 for the ensemble), so we see no sign that the many decisions of the chapter inflated the validation numbers.
# One small observation: asked the 20-class question, the fine model scores 85.4%, above the 84.9% of the model trained for it. It is a half-point gap with three seeds, so we build nothing on it.

# %% [markdown]
# ## SUMMARY
#
# We started at 67.2% (coarse) and 53.1% (fine) on the validation set and ended at 84.3% and 74.4%, or 85.1% and 75.4% with the mirror trick. The chapter took about 106 runs and 8 hours 36 minutes of GPU time. 9 of the 14 steps were kept and 5 dropped. The table has one row per step, and the figure shows each step's validation accuracy, filled for kept changes and hollow for dropped ones.

# %%
#| label: ch15-steps-table
print(steps_table().to_string())

# %%
#| label: ch15-summary-plot
figure = plot_steps([step["result"] for step in steps], [step["kept"] for step in steps])

# %% [markdown]
# ## THE CATALOG
#
# The table below lists every tool we can think of for training this network: its category, what it does in general, where it was tested and the verdict. The tools tested here carry the value their pilot picked.

# %%
#| label: ch15-catalog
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
    ("Mixed precision", "optimization", "16-bit arithmetic for speed", "not tested", "no speed-up measured on the 1.97M network (4.27 against 4.29 s per epoch)"),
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

# %% [markdown]
# ## WHAT WE LEARNED
#
# By part of the pipeline, the validation gains from the start add up as follows (sums of the differences between consecutive rows of the table). The network (batch normalization, size) gave about +6.8 points (coarse) and +12.1 (fine); the optimization (learning rate, epochs, cosine schedule, weight decay) about +9.3 and +8.4; the input data tools (Cutout, TrivialAugment) about +1.0 and +0.7; the prediction (the mirror trick) +0.8 and +1.0. Nearly all the gain came from the network and the optimization; the input data tools together gave about one point, and the prediction about another.
# 1. Every tool seems to have a regime where it pays. This is our reading, not tested tool by tool: the cosine schedule was dropped at 40 epochs and paid at 100, and weight decay paid once the network memorized.
# 2. A tuned retest can change a verdict, and the reason is probably what changed since chapter 1. Batch normalization, the learning rate, the cosine schedule and weight decay went from dropped to kept, probably because of a bigger network, a longer budget and a tuned value. Dropout stayed dropped.
# 3. Late tools give little. After the size, the schedule and the decay, SGD, dropout and EMA gave nothing, Cutout and TrivialAugment a little, and MixUp lost.
# 4. The budget and the size are part of every verdict. MixUp may work with 300 epochs. Five of our pilot picks sit at the edge of their grid (the size, S = 10, SGD at 0.2, dropout 0.3, Cutout of 16), so a larger value was not tried and may be better; each pilot is one seed.
# 5. The test set is the honest number, and ours is within 0.2 points of the validation score.
#
# The cap now binds: 4.77 million parameters and 8 convolutions. The network memorizes the training set, and after weight decay the regularizers we tried gave little or nothing more. The natural next move is a bigger and deeper network: in the size pilot, the bigger networks did better. But the cap is there for a reason. Plain stacks of convolutions get harder to train as they get deeper: on CIFAR-10, He et al. (2016) found a 56-layer plain network worse than a 20-layer one, even on the training set. In chapter 2 we add residual connections, the change that removes that obstacle, and we test them with the same rule.


# %% [markdown]
# The numbers of this chapter are saved to small CSV files in `book/data/`, which the book pages read.

# %%
#| label: ch15-save-results
import csv

BOOK_DATA = Path("book/data") if Path("book").exists() else Path("../book/data")
BOOK_DATA.mkdir(parents=True, exist_ok=True)


def percent(value):
    return None if value is None else round(100 * float(value), 2)


step_rows = []
for step in steps:
    row = {"step": step["name"], "category": CATEGORIES[step["name"]],
           "change": step["change"] if step["change"] == "-" else str(step["change"]),
           "judged": step["judged"], "kept": step["kept"], "verdict": step["verdict"],
           "pilot_pick": PILOT_PICKS.get(step["name"], ""), "reference": step.get("reference_name", "")}
    for label_type in ("coarse", "fine"):
        row[f"{label_type}_mean"] = percent(step["result"].mean_validation_accuracy(label_type))
        row[f"{label_type}_std"] = percent(step["result"].std_validation_accuracy(label_type))
        comparison = step["decision"].comparisons[label_type] if "decision" in step else None
        row[f"{label_type}_difference"] = None if comparison is None else percent(comparison.difference)
        row[f"{label_type}_threshold"] = None if comparison is None else percent(comparison.threshold)
        row[f"{label_type}_verdict"] = "" if comparison is None else comparison.verdict
    row["parameters_coarse"] = parameter_count(step["result"], "coarse")
    row["parameters_fine"] = parameter_count(step["result"])
    row["seconds_per_epoch"] = round(float(np.mean([run.median_seconds_per_epoch for run in step["result"].runs])), 2)
    row["experiment"] = step["result"].experiment_name
    step_rows.append(row)
pd.DataFrame(step_rows).to_csv(BOOK_DATA / "ch15_steps.csv", index=False)

# The pilots train the fine labels only, so there is no coarse accuracy.
pilot_rows = [{"tool": record["tool"], "candidate": record["candidate"], "coarse_validation": None,
               "fine_validation": percent(record["fine_validation"]), "picked": record["picked"],
               "parameters": record["parameters"], "seconds_per_epoch": round(record["seconds_per_epoch"], 2)}
              for record in PILOT_LOG]
pd.DataFrame(pilot_rows).to_csv(BOOK_DATA / "ch15_pilots.csv", index=False)

# Final model: validation and test per label set (with TTA if kept), the ensemble, and the model without TTA.
final_rows = [{"label_set": name, "tta": use_tta, "validation_mean": percent(np.mean(validation_scores[name])),
               "validation_std": percent(np.std(validation_scores[name], ddof=1)),
               "test_mean": percent(np.mean(test_scores[name])), "test_std": percent(np.std(test_scores[name], ddof=1))}
              for name in validation_scores]
for label_type in LABEL_TYPES:
    final_rows.append({"label_set": f"{label_type}_ensemble", "tta": use_tta,
                       "validation_mean": percent(ensemble_validation[label_type]), "validation_std": None,
                       "test_mean": percent(test_scores[f"{label_type}_ensemble"]), "test_std": None})
for label_type in LABEL_TYPES:
    final_rows.append({"label_set": f"{label_type}_without_tta", "tta": False,
                       "validation_mean": percent(final_result.mean_validation_accuracy(label_type)),
                       "validation_std": percent(final_result.std_validation_accuracy(label_type)),
                       "test_mean": None, "test_std": None})
pd.DataFrame(final_rows).to_csv(BOOK_DATA / "ch15_final.csv", index=False)

# Summary: gains by part of the pipeline (sums of the differences of the kept steps, plus the TTA), the start and the end.
summary_rows = []
for category in ("network", "optimization", "data"):
    kept = [step for step in steps if step["kept"] and CATEGORIES[step["name"]] == category]
    summary_rows.append({"item": f"gain_{category}", "unit": "points",
                         **{label_type: percent(sum(step["decision"].comparisons[label_type].difference for step in kept))
                            for label_type in LABEL_TYPES}})
summary_rows.append({"item": "gain_prediction", "unit": "points",
                     **{label_type: percent(tta_decision.comparisons[label_type].difference) if use_tta else 0.0
                        for label_type in LABEL_TYPES}})
summary_rows += [
    {"item": "start_validation", "unit": "percent", **{t: percent(start_result.mean_validation_accuracy(t)) for t in LABEL_TYPES}},
    {"item": "end_validation_without_tta", "unit": "percent", **{t: percent(final_result.mean_validation_accuracy(t)) for t in LABEL_TYPES}},
    {"item": "end_validation_with_tta", "unit": "percent", **{t: percent(tta_result.mean_validation_accuracy(t)) for t in LABEL_TYPES}},
    {"item": "chapter1_final_validation", "unit": "percent", **CHAPTER1_FINAL["validation"]},
    {"item": "chapter1_final_test", "unit": "percent", **CHAPTER1_FINAL["test"]},
    {"item": "test_gain_over_chapter1", "unit": "points",
     **{t: round(100 * np.mean(test_scores[t]) - CHAPTER1_FINAL["test"][t], 2) for t in LABEL_TYPES}},
    {"item": "ensemble_gain_over_single_validation", "unit": "points",
     **{t: percent(ensemble_validation[t] - np.mean(validation_scores[t])) for t in LABEL_TYPES}},
    {"item": "test_minus_validation_single", "unit": "points",
     **{t: percent(np.mean(test_scores[t]) - np.mean(validation_scores[t])) for t in LABEL_TYPES}},
    {"item": "test_minus_validation_ensemble", "unit": "points",
     **{t: percent(test_scores[f"{t}_ensemble"] - ensemble_validation[t]) for t in LABEL_TYPES}},
    {"item": "fine_as_coarse_validation", "unit": "percent", "coarse": percent(np.mean(validation_scores["fine_as_coarse"])), "fine": None},
    {"item": "fine_as_coarse_test", "unit": "percent", "coarse": percent(np.mean(test_scores["fine_as_coarse"])), "fine": None},
    {"item": "steps_judged_kept", "unit": "count", "coarse": sum(1 for s in steps if s["judged"] and s["kept"]), "fine": None},
    {"item": "steps_judged_dropped", "unit": "count", "coarse": sum(1 for s in steps if s["judged"] and not s["kept"]), "fine": None},
    {"item": "final_parameters", "unit": "count", "coarse": parameter_count(final_result, "coarse"), "fine": parameter_count(final_result)},
]
pd.DataFrame(summary_rows)[["item", "unit", "coarse", "fine"]].to_csv(BOOK_DATA / "ch15_summary.csv", index=False)
catalog_table.to_csv(BOOK_DATA / "ch15_catalog.csv", index=False)
print("saved", sorted(path.name for path in BOOK_DATA.glob("ch15_*.csv")))
