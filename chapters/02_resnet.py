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
# ## CHAPTER 2: RESNET FROM SCRATCH
#
# _TODO writer: opening. Where chapter 1.5 stopped (the size cap binds, the bigger network did better, it memorizes its training set: its limit is generalization, NOT degradation); deeper plain stacks are known to be hard to train, which an 8-layer network never met; the question: can depth pay if the network can easily do nothing? The plan in five lines._

# %% [markdown]
# ## SETUP
#
# _TODO writer: Keras 3 on PyTorch, channels_first, the environment variables (runs folder, prefix, epochs, compiled training), the size cap (about 5 million parameters, no limit on the number of convolutions: lifting it is the point)._

# %%
import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # keeps the compiler's current behaviour and silences its warning

import dataclasses
import math
import platform
import statistics
from datetime import datetime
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
    build_evaluation_transform,
    build_normalization_layer,
    build_training_transform,
    compute_channel_mean_and_std,
    load_cifar100,
    split_train_validation,
    standard_cifar_augmentation,
)
from cnn_tutorial.evaluation import (
    compare_experiments,
    coarse_accuracy_of_fine_runs,
    decide_keep,
    ensemble_accuracy,
    evaluate_experiment_runs,
    evaluate_final_model,
    evaluate_run,
    untrained_loss,
)
from cnn_tutorial.plotting import plot_experiment_comparison, plot_steps, plot_training_curves
from cnn_tutorial.training import LABEL_TYPES, ExperimentResult, run_experiment

DEFAULT_RUNS_DIR = DATA_DIR / "runs"
RUNS_DIR = Path(os.environ.get("CNN_TUTORIAL_RUNS_DIR", DEFAULT_RUNS_DIR))
PREFIX = os.environ.get("CHAPTER2_PREFIX", "02")
EPOCHS = int(os.environ.get("CHAPTER2_EPOCHS", 100))
JIT_COMPILE = os.environ.get("CHAPTER2_JIT", "1") == "1"  # compiled training (torch.compile through Keras)
assert EPOCHS == 100 or RUNS_DIR.resolve() != DEFAULT_RUNS_DIR.resolve(), (
    "a run with another number of epochs must use its own runs folder (CNN_TUTORIAL_RUNS_DIR)")
REFERENCE_NAME = "15_trivial_augment"  # chapter 1.5's final experiment, loaded from the cache at 100 epochs
WARMUP_EPOCHS = max(1, round(EPOCHS / 20))  # 5 epochs of the 100
PEAK_LEARNING_RATE = 0.002
WEIGHT_DECAY_SHRINK = 10  # S: the total shrink of the weights over the run, see `weight_decay_of`
LABEL_SMOOTHING = 0.1
CUTOUT_SIDE = 16
BATCH_SIZE = 128
SEEDS = (0, 1, 2)
PILOT_SEED = 100  # used by no main experiment
SIZE_CAP = 5_000_000  # parameters: chapter 1.5's cap

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, running on the CPU")
print("python", platform.python_version(), "| torch", torch.__version__, "| keras", keras.__version__,
      "| torchvision", torchvision.__version__)
print("keras backend:", keras.backend.backend(), "| image data format:", keras.config.image_data_format())
print("DATA_DIR:", DATA_DIR)
print("RUNS_DIR:", RUNS_DIR)
print(f"experiment prefix: {PREFIX} | epochs: {EPOCHS} | warmup: {WARMUP_EPOCHS} | compiled training: {JIT_COMPILE}")

# %% [markdown]
# ## DATA
#
# _TODO writer: the same data and the same training pipeline as chapter 1.5's final model (crop and flip, TrivialAugment, Cutout 16). It is built once: from here on the data never changes._

# %%
cifar = load_cifar100()
train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, seed=0)
mean, std = compute_channel_mean_and_std(cifar.train_images[train_indices])
STEPS_PER_EPOCH = len(train_indices) // BATCH_SIZE  # updates per epoch (the loader drops the last, incomplete batch)

# Crop and flip + TrivialAugmentWide on the uint8 image, then the float conversion, then Cutout (filled with the mean
# colour). The two-level Compose is how chapter 1.5 built it: its repr is part of the fingerprint of the cached runs.
training_transform = v2.Compose([
    build_training_transform(standard_cifar_augmentation() + [v2.TrivialAugmentWide()]),
    Cutout(CUTOUT_SIDE, tuple(float(value) for value in mean)),
])
datasets = {
    label_type: build_datasets(cifar, label_type, train_indices, validation_indices, training_transform)
    for label_type in LABEL_TYPES
}
for label_type, label_datasets in datasets.items():
    sizes = {name: len(dataset) for name, dataset in label_datasets.items()}
    print(f"{label_type:>6}: {label_datasets['train'].num_classes} classes, images per split: {sizes}")
print("updates per epoch:", STEPS_PER_EPOCH, "| total updates per run:", EPOCHS * STEPS_PER_EPOCH)

# %% [markdown]
# ## THE PLAN AND THE RULES
#
# _TODO writer: the plan (Part A: the degradation experiment on the classic CIFAR pair; Part B: a chain from ResNet-56 toward the best residual network under the cap; the final comparison with chapter 1.5's network, the ensemble, the test set). The rules of chapters 0 to 1.5 (the keep-or-drop rule, pilots, 3 seeds, both label sets). What is new: the recipe is chapter 1.5's final recipe, fixed and never tuned here (the architecture is the only new thing); the readings of Part A and of the final comparison are fixed before any result (printed below when they apply); compiled training is a speed setting, not a change of the experiment._

# %% [markdown]
# ## THE RECIPE AND THE FACTORIES
#
# _TODO writer: Adam 0.002, 5 warmup epochs then cosine to 0, 100 epochs, decoupled weight decay from the total shrink S = 10, label smoothing 0.1, Glorot initialization, batch 128, 8 workers. Compiled training: one sentence (a speed setting; the evaluation guard below shows that compiled training and eager evaluation agree). The chapter 1.5 reference is eager: it is a cached definition._

# %%
def weight_decay_of(shrink):
    """The decoupled weight decay for a total shrink S: wd = S / (sum of the learning rate over all updates).

    Every update multiplies a weight by (1 - lr_t * wd), so over the run the weights shrink by about exp(-S).
    The sum is that of the cosine schedule with warmup: peak * (warmup / 2 + decay / 2).
    """
    total, warmup = EPOCHS * STEPS_PER_EPOCH, WARMUP_EPOCHS * STEPS_PER_EPOCH
    sum_of_learning_rates = PEAK_LEARNING_RATE * (warmup / 2 + (total - warmup) / 2)
    return float(f"{shrink / sum_of_learning_rates:.3g}")  # 3 significant digits keep it readable


WEIGHT_DECAY = weight_decay_of(WEIGHT_DECAY_SHRINK)
print(f"weight decay {WEIGHT_DECAY}, exp(-S) = {math.exp(-WEIGHT_DECAY_SHRINK):.5f}")


def build_optimizer():
    """The harness's `build_optimizer` factory: Adam with a cosine schedule (linear warmup) and decoupled weight decay."""
    total, warmup = EPOCHS * STEPS_PER_EPOCH, WARMUP_EPOCHS * STEPS_PER_EPOCH
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0, decay_steps=total - warmup, alpha=0.0,
        warmup_target=PEAK_LEARNING_RATE, warmup_steps=warmup)
    return keras.optimizers.Adam(learning_rate=schedule, weight_decay=WEIGHT_DECAY)


LOSS = keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)


def train_experiment(name, build_model, seeds=SEEDS, label_types=LABEL_TYPES, jit_compile=JIT_COMPILE):
    """Run (or load from the cache) the experiment `name` with the chapter's fixed recipe: the seeds, the label sets."""
    return run_experiment(
        experiment_name=name,
        build_model=build_model,
        build_optimizer=build_optimizer,
        loss=LOSS,
        build_callbacks=lambda: [],
        datasets_by_label_type=datasets,
        epochs=EPOCHS,
        seeds=seeds,
        batch_size=BATCH_SIZE,
        runs_dir=RUNS_DIR,
        verbose=0,  # one log line per epoch would add thousands of lines; the table and figure say it all
        label_types=label_types,
        jit_compile=jit_compile,
    )


# %% [markdown]
# ## THE NETWORK FAMILY
#
# _TODO writer: the CIFAR layout of He et al. 2016, section 4.2: a stem, three stages of widths (w, 2w, 4w) with `blocks` blocks each, strided convolutions instead of max pooling, global average pooling, one Dense layer. Depth = 6 x blocks + 2. The block, post-activation (conv-BN-ReLU-conv-BN, add, ReLU) and pre-activation (He et al. 2016b, Fig. 4e: BN-ReLU-conv-BN-ReLU-conv, add; the stem keeps its BN-ReLU shared by both paths, the first block skips its own, a final BN-ReLU before the pooling). The shortcut, option A: identity, and where a block halves the size and doubles the width, every second pixel kept and zero channels appended (no parameters, so a residual network has exactly its plain twin's parameter count). One sentence: He 2016b's pre-activation CIFAR networks are bottleneck networks with projection shortcuts; option A with pre-activation basic blocks is our combination._

# %%
class DownsampleShortcut(keras.layers.Layer):
    """The shortcut of a block that halves the size and doubles the width (He et al. 2016, option A).

    It keeps every second pixel and appends as many zero channels as there are channels. It has no weights.
    Keras "same" padding with stride 2 on an even size pads 0 before and 1 after, so output pixel i of a strided
    convolution is centred on input pixel 2i + 1: the pixels kept are `1::2`, not `::2`. A custom layer, not a
    `keras.layers.Lambda`: the compiler (Inductor) crashes on the Lambda.
    """

    def call(self, x):
        x = x[:, :, 1::2, 1::2]
        return keras.ops.concatenate([x, keras.ops.zeros_like(x)], axis=1)


def convolution(x, width, stride=1):
    """A 3x3 convolution with "same" padding."""
    return keras.layers.Conv2D(width, 3, strides=stride, padding="same", use_bias=False)(x)  # BN follows: no bias


def batch_norm(x):
    """Batch normalization over the channels."""
    return keras.layers.BatchNormalization(axis=1)(x)  # axis=1: the channels in channels_first


def relu(x):
    """The ReLU activation."""
    return keras.layers.ReLU()(x)


def shortcut_of(x, width, stride):
    """The identity, or option A when the block changes the size and the width."""
    if stride == 1:
        assert x.shape[1] == width, "a block with stride 1 keeps the width"
        return x
    assert stride == 2 and width == 2 * x.shape[1], "a strided block halves the size and doubles the width"
    return DownsampleShortcut()(x)


def build_block(x, width, stride, residual, preactivation, first_of_network):
    """One block of two 3x3 convolutions, post- or pre-activation, with or without the shortcut (the plain twin)."""
    if preactivation:
        # The very first block follows the stem, which already did BN and ReLU for both paths.
        y = x if first_of_network else relu(batch_norm(x))
        y = convolution(y, width, stride)
        y = convolution(relu(batch_norm(y)), width)
    else:
        y = relu(batch_norm(convolution(x, width, stride)))
        y = batch_norm(convolution(y, width))
    if residual:
        y = keras.layers.Add()([y, shortcut_of(x, width, stride)])  # the shortcut comes from the block input
    return y if preactivation else relu(y)


def build_cifar_resnet(num_classes, size, residual, preactivation, mean, std):
    """The CIFAR ResNet layout of He et al. 2016 (section 4.2) with `size` = (blocks per stage, base width).

    Normalization, a 3x3 stem convolution with BN and ReLU, three stages of widths (w, 2w, 4w) whose first block
    (except in stage 1) has stride 2, global average pooling and one Dense layer: 6 * blocks + 2 layers.
    """
    blocks, base_width = size
    inputs = keras.Input((3, 32, 32))
    x = build_normalization_layer(mean, std)(inputs)
    x = relu(batch_norm(convolution(x, base_width)))
    for stage, width in enumerate((base_width, 2 * base_width, 4 * base_width)):
        for block in range(blocks):
            stride = 2 if stage > 0 and block == 0 else 1
            x = build_block(x, width, stride, residual, preactivation, first_of_network=(stage == 0 and block == 0))
    if preactivation:
        x = relu(batch_norm(x))  # the last block's output was never activated
    x = keras.layers.GlobalAveragePooling2D()(x)
    return keras.Model(inputs, keras.layers.Dense(num_classes, activation="softmax")(x))


def expected_parameters(num_classes, size):
    """Parameters of the family by hand (the same for plain and residual, post- and pre-activation)."""
    blocks, w = size
    convolutions = 27 * w + sum(9 * c_in * c_out for c_in, c_out in
                                [(w, w)] * (2 * blocks) + [(w, 2 * w)] + [(2 * w, 2 * w)] * (2 * blocks - 1)
                                + [(2 * w, 4 * w)] + [(4 * w, 4 * w)] * (2 * blocks - 1))
    batch_norm_channels = w + 2 * blocks * (w + 2 * w + 4 * w)
    return convolutions + 4 * batch_norm_channels + 4 * w * num_classes + num_classes  # 4 numbers per BN channel


def model_builder(config):
    """The harness's `build_model` factory (number of classes in, fresh model out) for a configuration."""
    return lambda num_classes: build_cifar_resnet(
        num_classes, config["size"], config["residual"], config["preactivation"], mean, std)


def count_parameters(build_model, num_classes=100):
    keras.backend.clear_session()
    return build_model(num_classes).count_params()


def count_convolutions(build_model, num_classes=100):
    keras.backend.clear_session()
    return sum(isinstance(layer, keras.layers.Conv2D) for layer in build_model(num_classes).layers)


# %% [markdown]
# ### The shortcut keeps the right pixels
#
# _TODO writer: a check by hand. A convolution with a 3x3 kernel that has only its centre tap (the identity) and stride 2, "same" padding, picks input pixels 1, 3, 5, ...; `1::2` agrees, `::2` does not (it would shift the shortcut by one pixel against the convolution path)._

# %%
ramp = np.arange(64, dtype="float32").reshape(1, 1, 8, 8)  # pixel value = 8 * row + column: both axes are checked
centre_tap = np.zeros((3, 3, 1, 1), dtype="float32")
centre_tap[1, 1, 0, 0] = 1.0  # the kernel that copies the pixel under its centre
strided = keras.ops.convert_to_numpy(keras.ops.conv(ramp, centre_tap, strides=2, padding="same"))
shortcut_out = keras.ops.convert_to_numpy(DownsampleShortcut()(ramp))
print("strided 'same' convolution, centre tap:\n", strided[0, 0])
print("DownsampleShortcut, pixels 1::2:\n", shortcut_out[0, 0], "\n::2 would give:\n", ramp[0, 0, ::2, ::2])
assert np.array_equal(strided[0, 0], shortcut_out[0, 0]), "the shortcut is not aligned with the strided convolution"
assert shortcut_out.shape == (1, 2, 4, 4) and not shortcut_out[0, 1].any(), "doubled width, the new channels are zeros"

# %% [markdown]
# ### The configuration and the parameter counts
#
# _TODO writer: a network is a configuration with three entries: `size` = (blocks per stage, base width), `residual` (shortcuts or not: the plain twin) and `preactivation`. Every step of the chapter changes exactly one entry; `one_key_change` asserts it. Part A's depth change is the `size` entry, Part B's size step changes the same entry._

# %%
PLAIN20 = {"size": (3, 16), "residual": False, "preactivation": False}
PLAIN56 = {**PLAIN20, "size": (9, 16)}
RESNET20 = {**PLAIN20, "residual": True}
RESNET56 = {**RESNET20, "size": (9, 16)}
PART_A = {"plain20": PLAIN20, "plain56": PLAIN56, "resnet20": RESNET20, "resnet56": RESNET56}
SIZE_CANDIDATES = [(9, 32), (5, 48), (3, 64), (2, 64)]  # deepest, equal-size pair (5, 48) / (3, 64), smallest
PARAMETER_CHECKS = [("resnet20", RESNET20), ("resnet56", RESNET56)] + [
    (f"resnet{6 * blocks + 2}, base width {width}", {**RESNET56, "size": (blocks, width)})
    for blocks, width in SIZE_CANDIDATES]


def one_key_change(old_config, new_config):
    """The entry that differs between two configurations; asserts that exactly one does."""
    differing = {key: value for key, value in new_config.items() if old_config[key] != value}
    assert len(differing) == 1 and old_config.keys() == new_config.keys(), (
        f"a step changes exactly one entry of the configuration, got {differing}")
    return differing


for old, new in [("plain20", "plain56"), ("plain20", "resnet20"), ("plain56", "resnet56"), ("resnet20", "resnet56")]:
    print(f"{old} -> {new}: changes {one_key_change(PART_A[old], PART_A[new])}")

rows = {}
for name, config in PARAMETER_CHECKS:
    post_100 = count_parameters(model_builder(config))
    counts = {
        "pre-activation": count_parameters(model_builder({**config, "preactivation": True})),
        "plain twin": count_parameters(model_builder({**config, "residual": False})),
    }
    assert post_100 == expected_parameters(100, config["size"]) == counts["pre-activation"] == counts["plain twin"], name
    rows[name] = {
        "convolutions": count_convolutions(model_builder(config)), "size (blocks, width)": str(config["size"]),
        "parameters, 100 classes": post_100,
        "parameters, 20 classes": count_parameters(model_builder(config), 20),
        "pre-activation = plain twin = formula": True}
    assert rows[name]["parameters, 20 classes"] == expected_parameters(20, config["size"]), name
    if post_100 > SIZE_CAP:
        raise AssertionError(f"{name} is over the size cap")
print(pd.DataFrame(rows).T.to_string())
print("Part A networks: plain and residual twins have the counts of the first two rows (20 and 56 layers)")

# %% [markdown]
# ## THE REFERENCE: CHAPTER 1.5'S FINAL NETWORK
#
# _TODO writer: chapter 1.5's final network is loaded, not re-run: its definition is rebuilt exactly and `run_experiment` finds the cached runs (the harness raises if the definition differs in any detail, so a hit proves it is the same experiment). It was trained eagerly; everything new in this chapter is compiled. Run alone on an empty runs folder it would train (6 runs, about 40 minutes): one sentence. Its description: 4 stages x 2 convolutions, widths (64, 128, 256, 512), BN, max pooling, GAP, Dense(128), 4.77M parameters._

# %%
def build_cnn(num_classes, size, initialization, batch_norm, dropout_rate, mean, std):
    """Chapter 1.5's network, copied as it was: normalization, per width [convolutions, max pooling], global average pooling, two dense layers.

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


def build_reference_model(num_classes):
    return build_cnn(num_classes, ((64, 128, 256, 512), 2), "glorot", True, 0.0, mean, std)


experiments = []  # one dict per experiment of the chapter: name, part, change, result, builder, kept, verdict
PILOT_PICKS = {}


def parameter_count(result, label_type="fine"):
    """Trainable and frozen parameters of an experiment's model (all seeds share one architecture)."""
    return result.runs_for(label_type)[0].parameter_count


reference_result_15 = train_experiment(REFERENCE_NAME, build_reference_model, jit_compile=False)  # eager, as trained
experiments.append({"name": "chapter 1.5 final", "part": "reference", "change": "loaded from the cache", "result": reference_result_15,
                    "build_model": build_reference_model, "kept": True, "verdict": "reference"})
print(f"{REFERENCE_NAME}: {parameter_count(reference_result_15):,} parameters (fine), validation accuracy (mean of 3 seeds, "
      f"no TTA): coarse {100 * reference_result_15.mean_validation_accuracy('coarse'):.1f}%, "
      f"fine {100 * reference_result_15.mean_validation_accuracy('fine'):.1f}%")

# %% [markdown]
# ## THE EVALUATION GUARD
#
# _TODO writer: plain and residual twins have the same weights, the same shapes, the same order and the same layer names (`Add` and the shortcut hold no weights), so loading a run with the wrong factory would succeed silently and score garbage. Each experiment keeps its own builder; before any evaluation of saved runs (clean training accuracy, TTA, ensemble, test), one run is re-evaluated eagerly without TTA and must reproduce the accuracy saved at the end of its training to within 0.001. It also shows that compiled training and eager evaluation agree._

# %%
def guard(experiment):
    """Assert that the saved first fine run of an experiment, re-evaluated eagerly with its builder, scores what it saved."""
    run = experiment["result"].runs_for("fine")[0]
    accuracy = evaluate_run(run.experiment_name, "fine", run.seed, experiment["build_model"],
                            datasets["fine"]["validation"], RUNS_DIR)
    # Compiled training and eager evaluation can differ by an image or two; a wrong factory scores near chance.
    assert abs(accuracy - run.validation_accuracy) < 2e-3, (
        f"{run.experiment_name}: re-evaluated {accuracy:.4f}, saved {run.validation_accuracy:.4f}: wrong factory?")
    print(f"guard {run.experiment_name}: re-evaluated {100 * accuracy:.2f}%, saved {100 * run.validation_accuracy:.2f}% "
          f"(difference {100 * (accuracy - run.validation_accuracy):+.2f} points)")


guard(experiments[0])

# %% [markdown]
# ## THE EXPERIMENT BOOKKEEPING
#
# _TODO writer: short. `run_step` changes one entry, trains the 6 runs, prints the change in parameters, draws the curves with the reference in dashed grey, applies the rule and updates the chain; `pilot` is the small, rough tuning of chapters 1 and 1.5 (one seed, fine labels only, 100 epochs, the best final validation accuracy wins, the current value is never a candidate)._

# %%
def print_starting_loss(config):
    """Print the loss of the untrained model next to ln(K), for both label sets, in two modes.

    Inference mode (what `untrained_loss` measures): batch normalization uses its initial moving statistics (mean 0,
    variance 1), so it normalizes nothing yet. Training mode: batch statistics, which is what the first update sees.
    """
    for label_type, label_datasets in datasets.items():
        dataset = label_datasets["validation"]
        inference_loss = untrained_loss(model_builder(config), dataset, LOSS, seed=0)
        keras.utils.set_random_seed(0)
        keras.backend.clear_session()
        model = model_builder(config)(dataset.num_classes)
        images, labels = next(iter(torch.utils.data.DataLoader(dataset, batch_size=256)))
        with torch.no_grad():  # batch statistics are still used; without it the graph of a 56-layer net takes ~10 GB
            training_loss = float(keras.ops.convert_to_numpy(LOSS(labels, model(images, training=True))))
        del model
        torch.cuda.empty_cache()
        print(f"{label_type:>6}: ln({dataset.num_classes}) = {math.log(dataset.num_classes):.2f} | loss of the untrained model: "
              f"inference mode {inference_loss:.2f}, training mode (batch statistics) {training_loss:.2f}")


def slug(value):
    """A short folder-name form of a candidate value: (9, 32) becomes 9x32."""
    return "x".join(str(part) for part in value)


def seconds_of_a_run(result):
    """Median wall-clock seconds from one run of the experiment to the next (fine labels): training, compilation,
    worker start-up, evaluation and saving. Meaningful for an experiment that was trained in one go."""
    finished = sorted(datetime.fromisoformat(run.date) for run in result.runs_for("fine"))
    return statistics.median((later - earlier).total_seconds() for earlier, later in zip(finished, finished[1:]))


def speed_note(result):
    """'x s/epoch (steady), y s per run (z s beyond the epochs)' of an experiment."""
    seconds_per_epoch = np.mean([run.median_seconds_per_epoch for run in result.runs])
    per_run = seconds_of_a_run(result)
    return f"{seconds_per_epoch:.2f} s/epoch, {per_run:.0f} s per run ({round(per_run - EPOCHS * seconds_per_epoch)} s beyond the epochs)"


def pilot(name, key, values):
    """Rough tuning of one entry: one seed (100), fine labels only, 100 epochs. Returns the best value.

    The candidates never include the current value (the rule decides about the change, not the pilot). The best final
    validation accuracy wins, without tie-break: one-seed noise is larger than any window.
    """
    scores = {}
    for value in values:
        config = {**current_config, key: value}
        one_key_change(current_config, config)
        result = train_experiment(f"{PREFIX}_{name}_pilot_{slug(value)}", model_builder(config),
                                  seeds=(PILOT_SEED,), label_types=("fine",))
        scores[value] = result.mean_validation_accuracy("fine")
        run = result.runs[0]
        print(f"pilot {name} = {slug(value)}: fine validation {100 * scores[value]:.1f}% | {run.parameter_count:,} parameters, "
              f"{run.median_seconds_per_epoch:.2f} s/epoch")
    best = max(scores, key=scores.get)
    print(f"picked {name}: {slug(best)} (one seed, fine labels: a rough choice, not a decision)")
    PILOT_PICKS[name] = slug(best)
    return best


current_config = None  # the chain of Part B: the last kept configuration and its experiment
reference_result = None


def run_step(name, change, check_starting_loss=False):
    """Change ONE entry of the current configuration, run it, draw it, apply the rule, update the chain."""
    global current_config, reference_result
    new_config = {**current_config, **change}
    assert one_key_change(current_config, new_config) == change
    print(f"{name}: change {change}")
    if check_starting_loss:
        print_starting_loss(new_config)
    result = train_experiment(f"{PREFIX}_{name}", model_builder(new_config))
    print(f"parameters (fine): {parameter_count(reference_result):,} -> {parameter_count(result):,} "
          f"({parameter_count(result) - parameter_count(reference_result):+,}) | {speed_note(result)}")
    figure = plot_training_curves(result, reference=reference_result)
    decision = decide_keep(result, reference_result)
    print(decision.reason)
    print("KEPT" if decision.keep else "DROPPED (the next step builds on the unchanged reference)")
    experiments.append({"name": name, "part": "B", "change": change, "result": result, "config": new_config,
                        "build_model": model_builder(new_config), "kept": decision.keep,
                        "verdict": "kept" if decision.keep else "dropped"})
    if decision.keep:
        current_config, reference_result = new_config, result


# %% [markdown]
# # PART A: THE DEGRADATION PROBLEM
#
# _TODO writer: the experiment of He et al. 2016 (their Fig. 1 and 6) repeated on our data: plain networks of 20 and 56 layers, and the same two with shortcuts. The prediction, and the readings fixed in advance (printed below after the four comparisons). Which part of the pipeline: the network._

# %% [markdown]
# ## A1: PLAIN20, THE CIFAR LAYOUT
#
# _TODO writer: what differs from chapter 1.5's network (strided convolutions instead of max pooling, no hidden Dense, narrower and much deeper, 17 times fewer parameters) and why we switch: it is the layout of the paper whose experiment we repeat, and deepening our own network would blow the cap. Not compared with chapter 1.5 by the rule (a different family): the numbers are printed side by side for information. The starting loss: the head is new (GAP, then Dense K, no hidden layer)._

# %%
print_starting_loss(PLAIN20)

# %%
def run_demo(name, config):
    """Train one experiment of Part A (the 6 runs) and record it; the rule is applied later, on the four comparisons."""
    result = train_experiment(f"{PREFIX}_{name}", model_builder(config))
    experiments.append({"name": name, "part": "A", "change": "-", "result": result, "config": config,
                        "build_model": model_builder(config), "kept": True, "verdict": "demo"})
    print(f"{name}: {parameter_count(result):,} parameters (fine) | validation accuracy (mean of 3 seeds): "
          f"coarse {100 * result.mean_validation_accuracy('coarse'):.1f}%, fine {100 * result.mean_validation_accuracy('fine'):.1f}% | "
          f"{speed_note(result)}")
    return result


plain20_result = run_demo("plain20", PLAIN20)
figure = plot_training_curves(plain20_result)
print(f"for information, chapter 1.5's final network: {parameter_count(reference_result_15):,} parameters, validation (no TTA) "
      f"coarse {100 * reference_result_15.mean_validation_accuracy('coarse'):.1f}%, "
      f"fine {100 * reference_result_15.mean_validation_accuracy('fine'):.1f}% | {speed_note(reference_result_15)}")

# %% [markdown]
# ## A2: PLAIN56, DEPTH WITHOUT SHORTCUTS
#
# _TODO writer: the change is the `size` entry, (3, 16) to (9, 16). Which part: the network. The risk, stated before the run: with BN, Adam, a cosine schedule and strong augmentation the gap may be small or reversed (plain-56 has three times the parameters of plain-20)._

# %%
plain56_result = run_demo("plain56", PLAIN56)

# %% [markdown]
# ## A3: RESNET20, SHORTCUTS AT 20 LAYERS
#
# _TODO writer: the change is the `residual` entry, False to True: a block learns a correction F(x) added to x, so doing nothing (F = 0) is easy. No parameters are added._

# %%
resnet20_result = run_demo("resnet20", RESNET20)

# %% [markdown]
# ## A4: RESNET56, SHORTCUTS AT 56 LAYERS
#
# _TODO writer: the change is the `residual` entry of plain56 (equivalently, the `size` entry of resnet20)._

# %%
resnet56_result = run_demo("resnet56", RESNET56)

# %% [markdown]
# ## THE FOUR COMPARISONS
#
# _TODO writer: what degradation is and is not: not overfitting (training is worse too) and, with BN, not vanishing gradients (He et al. 2016, section 4.1, verify the plain networks' signals are healthy with BN and conjecture exponentially low convergence rates). The readings fixed in advance (protocol 5), printed with the numbers below._

# %%
demos = {experiment["name"]: experiment for experiment in experiments if experiment["part"] == "A"}
COMPARISONS = [  # (letter, new, reference, what it shows)
    ("a", "plain56", "plain20", "depth without shortcuts"),
    ("b", "resnet20", "plain20", "shortcuts at 20 layers"),
    ("c", "resnet56", "plain56", "shortcuts at 56 layers: the only pair that differs by the shortcuts alone at depth"),
    ("d", "resnet56", "resnet20", "depth with shortcuts"),
]
READING_A = {  # fixed before any result
    "worse": "degradation reproduced",
    "same": "not shown at 56 layers with our recipe: the curves and the clean training accuracy are the evidence, "
            "and they show less",
    "better": "degradation not reproduced (a guess: plain56 has 3x the parameters of plain20 under strong "
              "regularization); the clean training accuracy says whether it at least fits the training set worse",
    "mixed": "better on one label set and worse on the other: told per label set",
}
verdicts_of_comparison = {}
for letter, new_name, reference_name, meaning in COMPARISONS:
    comparisons = {label_type: compare_experiments(demos[new_name]["result"], demos[reference_name]["result"], label_type)
                   for label_type in LABEL_TYPES}
    verdicts = {label_type: comparison.verdict for label_type, comparison in comparisons.items()}
    verdicts_of_comparison[letter] = verdicts
    print(f"({letter}) {new_name} vs {reference_name} ({meaning}): " + "; ".join(
        f"{label_type} {100 * comparison.difference:+.1f} points (threshold {100 * comparison.threshold:.1f}): {comparison.verdict}"
        for label_type, comparison in comparisons.items()))
    if letter == "a":
        overall = ("mixed" if {"better", "worse"} <= set(verdicts.values()) else
                   "worse" if "worse" in verdicts.values() else "better" if "better" in verdicts.values() else "same")
        print(f"    reading: {READING_A[overall]}")
    if letter == "c":
        print("    (c) is the attribution evidence of the chapter: the shortcuts alone, at depth")
print("In every case the chapter continues to Part B.")

# %%
figure = plot_experiment_comparison([demos[name]["result"] for name in PART_A], metric="accuracy")  # training, augmented images
figure = plot_experiment_comparison([demos[name]["result"] for name in PART_A], metric="val_accuracy")

# %% [markdown]
# ## TRAINING ACCURACY WITHOUT AUGMENTATION
#
# _TODO writer: the cleanest view of "worse even on training" (a diagnosis, not judged by the rule): the saved models scored on the training images with no augmentation. Mean ± std over the 3 seeds._

# %%
clean_training_datasets = {
    label_type: build_datasets(cifar, label_type, train_indices, validation_indices, build_evaluation_transform())["train"]
    for label_type in LABEL_TYPES
}  # the validation transform on the training images: the float conversion only


def mean_and_std_percent(accuracies):
    """'mean ± sample std' of accuracies, in percent."""
    return f"{100 * np.mean(accuracies):.1f} ± {100 * np.std(accuracies, ddof=1):.1f}"


def clean_training_accuracies(experiment):
    """Per label set, the accuracy of each seed's saved model on the training images without augmentation."""
    guard(experiment)
    return {label_type: evaluate_experiment_runs(experiment["result"], label_type, experiment["build_model"],
                                                 clean_training_datasets[label_type], RUNS_DIR)
            for label_type in LABEL_TYPES}


clean_rows = {}
for name in PART_A:
    accuracies = clean_training_accuracies(demos[name])
    clean_rows[name] = {
        **{f"{label_type} train acc % (clean)": mean_and_std_percent(accuracies[label_type]) for label_type in LABEL_TYPES},
        **{f"{label_type} val acc %": mean_and_std_percent([run.validation_accuracy for run in demos[name]["result"].runs_for(label_type)])
           for label_type in LABEL_TYPES}}
print(pd.DataFrame(clean_rows).T.to_string())
del clean_training_datasets

# %% [markdown]
# # PART B: BUILDING TOWARD THE BEST RESIDUAL NETWORK
#
# _TODO writer: a chain, as in chapters 1 and 1.5: one change per step, the pilot, the main experiment of 3 seeds on both label sets, the rule. Its start is resnet56, unless comparison (d) is `worse` on at least one label set, then resnet20 (a contingency fixed in advance)._

# %%
d_is_worse = "worse" in verdicts_of_comparison["d"].values()
start_name = "resnet20" if d_is_worse else "resnet56"
print(f"comparison (d) is worse on at least one label set: {d_is_worse} -> Part B starts from {start_name}")
current_config, reference_result = demos[start_name]["config"], demos[start_name]["result"]
print("start configuration:", current_config)

# %% [markdown]
# ## B1: PRE-ACTIVATION
#
# _TODO writer: He et al. 2016b: BN and ReLU move before each convolution, so the shortcut path carries the signal untouched all the way. Facts for the writer (critic-checked): CIFAR-10 ResNet-110 6.61 to 6.37, ResNet-164 5.93 to 5.46, ResNet-1001 7.61 to 4.92; CIFAR-100 ResNet-164 25.16 to 24.33, ResNet-1001 27.82 to 22.71 (test error %, original to pre-activation): the big gain is at 1001 layers, so at 56 a `same` is plausible (stated before the run). Section 4.2 also reports a higher training loss and a lower test error with pre-activation: relevant for reading the curves. Same parameters as the post-activation network (the table above). The starting loss of the new form. If dropped, B2's candidates are post-activation. Which part: the network._

# %%
run_step("preactivation", {"preactivation": True}, check_starting_loss=True)

# %% [markdown]
# ## B2: NETWORK SIZE, DEPTH AGAINST WIDTH
#
# _TODO writer: the size cap again: up to about 5M parameters, no limit on convolutions. The pilot runs in the form kept in B1 (one seed, fine labels, 100 epochs, compiled). The equal-size pair: (5, 48), 4.18M, deeper and thinner, against (3, 64), 4.31M, shallower and wider; (9, 32) is the deepest, (2, 64) the smallest (Zagoruyko and Komodakis 2016: wider, shallower networks can match deep thin ones and train faster; the writer checks the exact claim). ResNet-110 thin is not a candidate (slow, 1.74M): catalog line. Which part: the network._

# %%
for size in SIZE_CANDIDATES:
    parameters = count_parameters(model_builder({**current_config, "size": size}))
    assert parameters <= SIZE_CAP, f"{size} is over the size cap"
    print(f"candidate {size}: {parameters:,} parameters, {count_convolutions(model_builder({**current_config, 'size': size}))} convolutions")
picked_size = pilot("size", "size", SIZE_CANDIDATES)

# %%
run_step("size", {"size": picked_size})

# %% [markdown]
# # THE FINAL COMPARISON
#
# _TODO writer: the headline. The chain's final network against chapter 1.5's final network, both with the flip TTA (TTA was kept in chapter 1.5 and is not judged again), by the rule. The comparison is unpaired, so conservative: one sentence. Without TTA printed for information, with the parameters, convolutions and s/epoch of both. The two networks differ in many ways (strided convolutions against max pooling, no hidden Dense, stem, depth, width, shortcuts): the comparison says which network is better, never that the shortcuts caused the gap; that evidence is comparison (c). If B2 was dropped, the final network is a 0.86M network against 4.77M: say "within the cap", never "at the same size"._

# %%
final = next(experiment for experiment in experiments if experiment["result"] is reference_result)  # the chain's end
final_config, final_result, final_build_model = final["config"], final["result"], final["build_model"]
assert final_config == current_config
chapter15 = experiments[0]
print("final experiment:", final_result.experiment_name, "| configuration:", final_config)
for experiment in (final, chapter15):
    guard(experiment)  # before any TTA, ensemble or test evaluation of saved runs


def result_with_tta(experiment):
    """The experiment with each run's validation accuracy replaced by the one with the flip test-time augmentation."""
    runs = []
    for label_type in LABEL_TYPES:
        accuracies = evaluate_experiment_runs(experiment["result"], label_type, experiment["build_model"],
                                              datasets[label_type]["validation"], RUNS_DIR, flip_test_time=True)
        runs += [dataclasses.replace(run, validation_accuracy=accuracy)
                 for run, accuracy in zip(experiment["result"].runs_for(label_type), accuracies)]
    return ExperimentResult(f"{experiment['result'].experiment_name} + TTA", tuple(runs))


final_tta, chapter15_tta = result_with_tta(final), result_with_tta(chapter15)
final_decision = decide_keep(final_tta, chapter15_tta)
print("with TTA (the comparison):")
for label_type in LABEL_TYPES:
    print(f"  {label_type}: chapter 2 final {mean_and_std_percent([r.validation_accuracy for r in final_tta.runs_for(label_type)])}"
          f" | chapter 1.5 final {mean_and_std_percent([r.validation_accuracy for r in chapter15_tta.runs_for(label_type)])}")
print(final_decision.reason)
verdicts = {label_type: comparison.verdict for label_type, comparison in final_decision.comparisons.items()}
if final_decision.keep:
    final_reading = "the residual network beats our best plain network within the same cap"
elif "worse" in verdicts.values():
    final_reading = "our best plain network is still better"
else:
    final_reading = "not shown to beat our best plain network"
print("READING (fixed in advance):", final_reading)
print("for information, without TTA:", {
    label_type: f"{100 * final_result.mean_validation_accuracy(label_type):.1f}% against {100 * chapter15['result'].mean_validation_accuracy(label_type):.1f}%"
    for label_type in LABEL_TYPES})
speed_table = pd.DataFrame({
    "parameters (fine)": [parameter_count(e["result"]) for e in (final, chapter15)],
    "convolutions": [count_convolutions(e["build_model"]) for e in (final, chapter15)],
    "training": ["compiled" if JIT_COMPILE else "eager", "eager"],
    "speed": [speed_note(e["result"]) for e in (final, chapter15)],
}, index=[final_result.experiment_name, chapter15["result"].experiment_name])
print(speed_table.to_string())

# %%
figure = plot_training_curves(final_result, reference=chapter15["result"])

# %% [markdown]
# ## THE ENSEMBLE OF THE SEEDS (AN EXTRA)
#
# _TODO writer: as in chapter 1.5, the average of the 3 seeds' softmax (with TTA), on the validation set; the test set is touched once, below. No rule, one number._

# %%
ensemble_validation = {
    label_type: ensemble_accuracy(final_result, label_type, final_build_model, datasets[label_type]["validation"], RUNS_DIR,
                                  flip_test_time=True)
    for label_type in LABEL_TYPES
}
print("ensemble of the 3 seeds, validation, with TTA:",
      {label_type: f"{100 * accuracy:.1f}%" for label_type, accuracy in ensemble_validation.items()})

# %% [markdown]
# ## THE FINAL MODEL ON THE TEST SET
#
# _TODO writer: the one touch of the test set: chapter 2's final network (with TTA), its 3-seed ensemble and the fine models scored on the coarse classes. Chapter 1.5's test numbers are quoted, not recomputed (84.9 / 75.4; ensemble 86.2 / 77.1)._

# %%
test_scores = evaluate_final_model(  # the one touch of the test set
    final_result, final_build_model, datasets, cifar.coarse_label_of_fine_label, RUNS_DIR,
    flip_test_time=True, with_ensemble=True)
validation_scores = {
    "coarse": [run.validation_accuracy for run in final_tta.runs_for("coarse")],
    "fine": [run.validation_accuracy for run in final_tta.runs_for("fine")],
    "fine_as_coarse": coarse_accuracy_of_fine_runs(
        final_result, final_build_model, datasets["fine"]["validation"], cifar.coarse_label_of_fine_label,
        RUNS_DIR, flip_test_time=True),
}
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
print("accuracy as mean ± std over 3 seeds, with TTA (fine_as_coarse: the fine model's prediction mapped to its superclass)")
print(final_table.to_string())

# %% [markdown]
# ## SUMMARY
#
# _TODO writer: the journey (Part A rows are the demonstration, Part B rows have their verdicts, then the final comparison), the tutorial table, the catalog, the test table._

# %%
CATEGORIES = {"chapter 1.5 final": "-"}


def steps_table():
    """The experiments so far, one row each: validation accuracy (mean ± std over seeds, in percent), size and speed."""
    def percent(result, label_type):
        return f"{100 * result.mean_validation_accuracy(label_type):.1f} ± {100 * result.std_validation_accuracy(label_type):.1f}"
    return pd.DataFrame({
        "step": [e["name"] for e in experiments],
        "part": [e["part"] for e in experiments],
        "category": [CATEGORIES.get(e["name"], "network") for e in experiments],
        "change": [str(e["change"]) for e in experiments],
        "pilot pick": [PILOT_PICKS.get(e["name"], "-") for e in experiments],
        "coarse val acc %": [percent(e["result"], "coarse") for e in experiments],
        "fine val acc %": [percent(e["result"], "fine") for e in experiments],
        "parameters (fine)": [parameter_count(e["result"]) for e in experiments],
        "s/epoch": [round(np.mean([run.median_seconds_per_epoch for run in e["result"].runs]), 2) for e in experiments],
        "verdict": [e["verdict"] for e in experiments],
    })


print(steps_table().to_string())
print("final comparison (TTA, chapter 2 final against chapter 1.5 final):", final_decision.reason, "|", final_reading)

# %%
figure = plot_steps([e["result"] for e in experiments], [e["part"] == "B" and e["kept"] for e in experiments])  # demos and the reference are not kept steps

# %% [markdown]
# ## THE TUTORIAL TABLE
#
# _TODO writer: the networks of the tutorial side by side. Chapters 1 and 1.5 are quoted from their notebooks (their test numbers were measured once there); chapter 1.5's validation numbers are measured here with the flip TTA._

# %%
CHAPTER1_FINAL = {"parameters": 316_420, "convolutions": 6, "validation": {"coarse": 67.4, "fine": 53.9},
                  "test": {"coarse": 66.9, "fine": 54.5}}  # quoted from chapter 1, no TTA
CHAPTER15_TEST = {"coarse": 84.9, "fine": 75.4, "coarse_ensemble": 86.2, "fine_ensemble": 77.1}  # quoted from chapter 1.5, TTA


def percent_mean(accuracies):
    """The mean of accuracies, in percent, one decimal."""
    return f"{100 * np.mean(accuracies):.1f}"


tutorial_table = pd.DataFrame({
    "parameters": [CHAPTER1_FINAL["parameters"], parameter_count(chapter15["result"]), parameter_count(final_result)],
    "convolutions": [CHAPTER1_FINAL["convolutions"], count_convolutions(chapter15["build_model"]), count_convolutions(final_build_model)],
    "validation coarse %": [CHAPTER1_FINAL["validation"]["coarse"],
                            percent_mean([r.validation_accuracy for r in chapter15_tta.runs_for("coarse")]),
                            percent_mean(validation_scores["coarse"])],
    "validation fine %": [CHAPTER1_FINAL["validation"]["fine"],
                          percent_mean([r.validation_accuracy for r in chapter15_tta.runs_for("fine")]),
                          percent_mean(validation_scores["fine"])],
    "test coarse %": [CHAPTER1_FINAL["test"]["coarse"], CHAPTER15_TEST["coarse"], percent_mean(test_scores["coarse"])],
    "test fine %": [CHAPTER1_FINAL["test"]["fine"], CHAPTER15_TEST["fine"], percent_mean(test_scores["fine"])],
    "ensemble test coarse %": ["-", CHAPTER15_TEST["coarse_ensemble"], f"{100 * test_scores['coarse_ensemble']:.1f}"],
    "ensemble test fine %": ["-", CHAPTER15_TEST["fine_ensemble"], f"{100 * test_scores['fine_ensemble']:.1f}"],
}, index=["chapter 1 final (no TTA)", "chapter 1.5 final (TTA)", f"chapter 2 final: {final_result.experiment_name} (TTA)"])
print(tutorial_table.to_string())
tutorial_best = "chapter 2 final" if final_decision.keep else "chapter 1.5 final"
print("the tutorial's best network so far (chapter 3 hook):", tutorial_best)

# %% [markdown]
# ## THE CATALOG
#
# _TODO writer: every architecture tool we did not test, with the reason, next to the ones we did._

# %%
def verdict_of(step_name):
    """The verdict of an experiment of Part B, with the pilot's pick when it had one."""
    experiment = next(e for e in experiments if e["name"] == step_name)
    pick = PILOT_PICKS.get(step_name)
    return experiment["verdict"] + (f" (pilot pick {pick})" if pick else "")


CATALOG = [  # (tool, category, what it does, where tested, verdict)
    # tested in this chapter
    ("Residual connections (option A)", "network", "a block learns a correction added to its input", "Part A, comparisons (b), (c), (d)",
     "demonstration, " + "; ".join(f"({letter}) " + "/".join(verdicts_of_comparison[letter].values()) for letter in "bcd")),
    ("Depth without shortcuts", "network", "20 against 56 layers, plain", "Part A, comparison (a)",
     "demonstration, " + "/".join(verdicts_of_comparison["a"].values()) + " (coarse/fine)"),
    ("Pre-activation blocks", "network", "BN and ReLU before each convolution", "B1", verdict_of("preactivation")),
    ("Depth against width", "network", "(blocks, base width) up to the cap", "B2", verdict_of("size")),
    ("Compiled training", "optimization", "torch.compile of the training step", "all experiments of the chapter", "a speed setting, not judged"),
    ("Flip test-time augmentation, seed ensemble", "inference", "average predictions of the mirror image, of the 3 seeds", "final comparison, ensemble", "kept in chapter 1.5, applied here"),
    # not tested, with the reason
    ("Projection shortcuts (1x1 convolutions, options B and C)", "network", "learned shortcut where the shape changes", "not tested",
     "He et al. 2016 (Table 3) found small differences; option A keeps plain and residual twins at equal parameters"),
    ("Bottleneck blocks (1x1, 3x3, 1x1; ResNet-164)", "network", "cheaper blocks for very deep networks", "not tested", "made for very deep networks"),
    ("Very deep thin networks (ResNet-110, ResNet-1001)", "network", "more depth at 16 base width", "not tested", "slow here (22 s/epoch eager for ResNet-110)"),
    ("Zero-initialized last BN of each block (Goyal et al. 2017)", "network", "each block starts as the identity", "not tested", "an initialization tool; Glorot kept"),
    ("Dropout inside wide blocks (Zagoruyko and Komodakis 2016)", "network", "dropout between the two convolutions", "not tested", "dropout was dropped in chapter 1.5"),
    ("Stochastic depth, squeeze-and-excitation, ResNeXt, DenseNet", "network", "later refinements of the residual idea", "not tested", "beyond this chapter"),
    ("Bigger wide ResNets (WRN-16-8, WRN-28-10)", "network", "much wider blocks", "not tested", "over the size cap, 3 to 10 times the cost (the writer checks the parameter counts)"),
    ("SGD, He initialization, MixUp, EMA, dropout, the budget", "optimization", "chapter 1.5's tools", "not retested",
     "they had their step in chapter 1.5: the recipe stays 1.5's so the architecture is the only change"),
]
catalog_table = pd.DataFrame(CATALOG, columns=["tool", "category", "what it does", "where tested", "verdict"])
print(catalog_table.to_string(index=False))

# %% [markdown]
# ## WHAT WE LEARNED
#
# _TODO writer: the journey, five lessons, and the hook to chapter 3 (pretrained ResNets: the same block, trained on ImageNet)._
