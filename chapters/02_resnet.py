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
# In chapter 1.5 we pushed a plain stack of convolutions as far as it would go. It ended at 85.1% (coarse labels) and 75.4% (fine labels) on the validation set with the mirror trick (averaging the prediction of each image and its mirror image: flip test-time augmentation, "TTA" in the tables), and at 84.9% and 75.4% on the test set. Its remaining limit was generalization, the gap between how a network does on the images it trains on and on new ones: capacity had worked, the regularizers were spent, and the size cap (about 5 million parameters, at most 9 convolutions) was binding. In the size pilot the biggest network won, so the next gain should come from a bigger and deeper network.
# Two things stand in the way. Growing a plain network is expensive: one more 512-wide convolution costs 2.4 million parameters. And plain stacks are known to get harder to train as they get much deeper: on CIFAR-10, He et al. (2016, Fig. 1 and 6) found a 56-layer plain network with a higher training error than a 20-layer one. Our 8-layer network never met that problem. Its trouble was generalization, not training.
# The question of this chapter is whether depth can pay if the network can easily do nothing. A residual connection (a shortcut) adds the input of a block to its output, so a block that has learned nothing useful still passes its input on. We go in five parts. The first three change the network; the last two compare it with chapter 1.5's network and test it:
# 1. Part A: repeat the degradation experiment of He et al. on our data, with plain and residual networks of 20 and 56 layers;
# 2. Part B, step 1: pre-activation blocks, a rearranged block;
# 3. Part B, step 2: the size, depth against width, up to the size cap;
# 4. the final comparison with chapter 1.5's network, with two checks: its speed at equal settings, and the plain twin of our final network;
# 5. the ensemble of the seeds and the test set.

# %% [markdown]
# ## SETUP
#
# The setup is that of the earlier chapters: Keras 3 on the PyTorch backend, the `channels_first` image layout, and the backend chosen before Keras is imported. Environment variables let us run the notebook without editing it: they set the runs folder, the experiment prefix (`02`), the number of epochs (100) and compiled training (on). A run with another number of epochs must use its own runs folder, because chapter 1.5's cached network is valid at 100 epochs only.
# Two things are new. The size cap stays at about 5 million parameters, but there is no limit on the number of convolutions: lifting it is the point of the chapter. And training is compiled: Keras hands the training step to `torch.compile`, which fuses many small operations into fewer, larger ones. Chapter 1.5 ran eagerly, that is operation by operation, with no compilation. A network of 56 thin layers spends most of its time launching small operations, so compiling makes it faster. We treat it as a speed setting, not a change of the experiment. That is an assumption, and we check it twice: the evaluation guard shows that a compiled-trained network evaluates the same eagerly, and at the end of the final comparison we train chapter 1.5's network compiled. The price is a compile time at the start of every run, which we report with each experiment.

# %%
#| label: ch2-setup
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
# The data and the training pipeline are those of chapter 1.5's final model: the same stratified split (45,000 training, 5,000 validation and 10,000 test images), the same channel statistics from the training images, both label sets, and the same augmentation, a random crop and flip, then TrivialAugment, then Cutout of 16 (a square of the image erased and filled with the mean colour). The data is built once. From here on it never changes, so any difference between two experiments comes from the network.

# %%
#| label: ch2-data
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
# The rules are those of chapters 0 to 1.5. Every experiment trains 3 seeds on both label sets, coarse (20 classes) and fine (100 classes). A change is kept if it is better than the noise (two pooled standard deviations) on at least one label set and worse on none. A pilot (one seed, fine labels only, 100 epochs) picks the value of a knob; it is a rough choice, and the 3-seed experiment that follows decides.
# Three things are new, all fixed before we saw any result.
# 1. The recipe is chapter 1.5's final recipe, fixed and never tuned here: the architecture is the only new thing. SGD, He initialization, MixUp, EMA, dropout and the budget had their steps in chapter 1.5 and are not tested again.
# 2. The readings are fixed in advance. Part A is a demonstration, not a chain: its four comparisons are printed with their thresholds, and what each outcome will mean is written down before the numbers. The same goes for the final comparison. If the residual network is kept against chapter 1.5's network (none worse, one better), we say that it beats our best plain network within the same cap. If it is the same on both label sets, or mixed with none worse, we say that it is not shown to beat it. If it is worse on one, we say that our best plain network is still better. After the final comparison, a diagnosis, (e), trains the plain twin of the final network; its readings are fixed in the code before it is trained.
# 3. Training is compiled, as the setup said.
# Part B is a chain, as in chapters 1 and 1.5. It starts from ResNet-56, unless Part A's comparison (d) says that ResNet-56 is worse than ResNet-20 on at least one label set; then it starts from ResNet-20. We wrote that contingency down before the run.

# %% [markdown]
# ## THE RECIPE AND THE FACTORIES
#
# The recipe is chapter 1.5's, copied: Adam with a peak rate of 0.002, 5 warmup epochs and then a cosine decay to 0, 100 epochs, decoupled weight decay set by the total shrink S = 10 (printed below: wd 0.285, and exp(-S) = 0.00005, the fraction of its size a weight would keep if no gradient pushed back), label smoothing 0.1, Glorot initialization (the Keras default), a batch of 128 and 8 loader workers.
# Compiled training is one more setting. The evaluation guard below checks that saved networks evaluate the same eagerly, and a run of chapter 1.5's network compiled, at the end of the final comparison, checks the setting itself. Chapter 1.5's network, loaded below, was trained eagerly: it is a cached definition and stays as it was.

# %%
#| label: ch2-recipe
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
# A residual network is built from blocks. We follow the CIFAR layout of He et al. (2016, section 4.2). A stem (one 3x3 convolution) comes first, then three stages whose widths are w, 2w and 4w, with `blocks` blocks each, then global average pooling and one Dense layer. A stage halves the image with a stride-2 convolution instead of max pooling: its 3x3 window jumps two pixels at a time, so the output has half the height and width. Halving the size while doubling the channels keeps the work of each layer about the same (He et al. 2016, section 3.3). A block has two 3x3 convolutions, so the depth is 6 x blocks + 2: two convolutions per block, three stages, plus the stem and the Dense layer. That is 20 layers for 3 blocks and 56 for 9. This is a new family for us: narrower, much deeper, no hidden Dense layer. The shapes for w = 16:
# ```
# image 3x32x32
# stem                                -> 16 x 32 x 32
# stage 1 (`blocks` blocks, w)        -> 16 x 32 x 32
# stage 2 (first block stride 2, 2w)  -> 32 x 16 x 16
# stage 3 (first block stride 2, 4w)  -> 64 x  8 x  8
# global average pooling              -> 64 numbers
# Dense + softmax                     -> 20 or 100 classes
# ```
# In the post-activation block of the original paper, the shortcut is added to the output of the second convolution's BN, and a ReLU follows. BN is batch normalization. The plain twin of a network is the same layers without the addition. Step B1 introduces the other form of the block.
# ```
# x --+-- conv - BN - ReLU - conv - BN --(+)-- ReLU -- out
#     |                                    |
#     +-------------- shortcut ------------+
# ```
# One note on sources: the CIFAR networks of He et al. (2016b) with 164 and 1001 layers are bottleneck networks (blocks of a 1x1, a 3x3 and a 1x1 convolution) with projection shortcuts where the size changes (their appendix), and their ResNet-110 uses two-convolution blocks, like ours.

# %% [markdown]
# ### The shortcut where the shape changes
#
# An addition needs two inputs of the same shape. In most blocks the shortcut is the identity: x itself. Where a stage halves the image and doubles the channels, x must be reshaped first. He et al. (2016, section 3.3) try three ways:
# - option A: keep every second pixel and append zero channels. It has no parameters, but the zero channels get no residual learning (the paper's own remark);
# - option B: a 1x1 convolution with stride 2, only where the shape changes. A 1x1 convolution looks at one pixel at a time and mixes its channels: it has no spatial view;
# - option C: the same 1x1 convolution on every shortcut.
# On ImageNet's 34-layer network the three were close: top-1 error 25.03% (A), 24.52% (B) and 24.19% (C) (Table 3, section 4.1), and the authors conclude that projections are not essential. With many blocks they can hurt: He et al. (2016b, section 3.1, Table 1) replaced the identity by a 1x1 convolution in all the units of ResNet-110 and got 12.22% test error on CIFAR-10, against 6.61%.
# We use option A. It is the one of the paper's CIFAR experiment, and it has no parameters, so a residual network has exactly its plain twin's number of parameters. It is a small custom layer, because the compiler crashes on a Keras `Lambda` layer.

# %%
#| label: ch2-residual-block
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
# A check by hand, because an off-by-one here would be silent. In a strided convolution with `same` padding, the output pixel i is centred on input pixel 2i + 1 (Keras pads 0 before and 1 after on an even size). A kernel with only its centre tap is the identity, so a 3x3 convolution of that kind with stride 2 must pick the same pixels as the shortcut. The input is a ramp whose value is 8 x row + column, so a shift on either axis shows. The two grids below agree, starting at 9, which is row 1, column 1, and the pixels `::2` (starting at 0) would not: the shortcut would sit one pixel up and to the left of the convolution path. That would matter: a block whose shortcut is shifted would have to learn a translation to cancel it, and "doing nothing is easy (F = 0)" would no longer be true.

# %%
#| label: ch2-shortcut-alignment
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
# A network is a configuration with three entries: `size`, the pair (blocks per stage, base width), `residual` (shortcuts or not: the plain twin) and `preactivation`. Every step of the chapter changes exactly one entry, and `one_key_change` asserts it. Part A's depth change and Part B's size step change the same entry, `size`. A word on names: we write plain-56 in the text, `plain56` for the experiment and `02_plain56` for its folder of saved runs (the prefix, then the name).
# The table counts the parameters of the networks we will meet, with 100 and 20 classes. The code asserts that each count equals the formula, the pre-activation network and the plain twin, and that none is over the size cap. The residual ResNet-20 has 276,948 parameters and ResNet-56 has 862,932, both far under it.

# %%
#| label: ch2-part-a-networks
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
# Chapter 1.5's final network is loaded, not trained again. Its definition is rebuilt exactly and `run_experiment` finds the cached runs; the harness raises an error if the definition differs in any detail, so a cache hit proves it is the same experiment. Run alone on an empty runs folder, the cell would train it: 6 runs, about 40 minutes.
# Its description: 4 stages of 2 convolutions with widths (64, 128, 256, 512), batch normalization, max pooling, global average pooling and a Dense layer of 128 units, 4,769,700 parameters (fine labels). It was trained eagerly; everything new in this chapter is compiled. Without the mirror trick it reaches 84.3% (coarse) and 74.4% (fine) on the validation set.

# %%
#| label: ch2-reference-chapter15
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
PILOT_LOG = []  # one record per pilot run, for the book's CSV
COMPARISON_LOG = {}  # the four comparisons of Part A, by letter
CLEAN_TRAIN = {}  # per experiment name, the clean training accuracies by label set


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
# Plain and residual twins have the same weights, the same shapes, the same order and the same layer names (the addition and the shortcut hold no weights). Loading a saved run with the wrong factory would therefore succeed silently and score garbage. So each experiment keeps its own builder, and before any evaluation of saved runs (clean training accuracy, mirror trick, ensemble, test) one run is evaluated again, eagerly and without the trick. It must reproduce the accuracy saved at the end of its training to within 0.002. This also shows that a network trained compiled gives the same accuracy when evaluated eagerly: a statement about inference. The check of chapter 1.5's network trained compiled, in the final comparison, speaks for training. The guard has passed for chapter 1.5's network: 74.50% again, the same as saved.

# %%
#| label: ch2-guard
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
# Three helpers, kept short. `run_step` changes one entry of the configuration, trains the 6 runs, prints the change in parameters and the speed, draws the curves with the reference as a dashed grey line, applies the rule and updates the chain. `pilot` is the small, rough tuning of chapters 1 and 1.5: one seed, fine labels, 100 epochs, the best final validation accuracy wins, and the current value is never a candidate. `print_starting_loss` is the check of chapter 1 (an untrained network should score about ln K) in two modes: inference mode, which uses batch normalization's initial moving statistics, and training mode, which uses the statistics of the batch. The first update sees the second one.

# %%
#| label: ch2-harness
def print_starting_loss(config):
    """Print the loss of the untrained model next to ln(K), for both label sets, in two modes.

    Inference mode (what `untrained_loss` measures): batch normalization uses its initial moving statistics (mean 0,
    variance 1), so it normalizes nothing yet. Training mode: batch statistics, which is what the first update sees.
    """
    for label_type, label_datasets in datasets.items():
        dataset = label_datasets["validation"]
        inference_loss, training_loss = starting_losses(config, dataset, seed=0)
        print(f"{label_type:>6}: ln({dataset.num_classes}) = {math.log(dataset.num_classes):.2f} | loss of the untrained model: "
              f"inference mode {inference_loss:.2f}, training mode (batch statistics) {training_loss:.2f}")


def starting_losses(config, dataset, seed):
    """(inference-mode loss, training-mode loss) of the untrained model built with `seed`, on the dataset's first images."""
    inference_loss = untrained_loss(model_builder(config), dataset, LOSS, seed=seed)
    keras.utils.set_random_seed(seed)
    keras.backend.clear_session()
    model = model_builder(config)(dataset.num_classes)
    images, labels = next(iter(torch.utils.data.DataLoader(dataset, batch_size=256)))
    with torch.no_grad():  # batch statistics are still used; without it the graph of a 56-layer net takes ~10 GB
        training_loss = float(keras.ops.convert_to_numpy(LOSS(labels, model(images, training=True))))
    del model
    torch.cuda.empty_cache()
    return inference_loss, training_loss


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
        PILOT_LOG.append({"tool": name, "candidate": slug(value), "fine_validation": scores[value],
                          "parameters": run.parameter_count, "seconds_per_epoch": run.median_seconds_per_epoch})
        print(f"pilot {name} = {slug(value)}: fine validation {100 * scores[value]:.1f}% | {run.parameter_count:,} parameters, "
              f"{run.median_seconds_per_epoch:.2f} s/epoch")
    best = max(scores, key=scores.get)
    print(f"picked {name}: {slug(best)} (one seed, fine labels: a rough choice, not a decision)")
    PILOT_PICKS[name] = slug(best)
    for record in PILOT_LOG:
        if record["tool"] == name:
            record["picked"] = record["candidate"] == slug(best)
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
                        "verdict": "kept" if decision.keep else "dropped", "decision": decision,
                        "reference_name": reference_result.experiment_name})
    if decision.keep:
        current_config, reference_result = new_config, result


# %% [markdown]
# # PART A: THE DEGRADATION PROBLEM
#
# This part changes the network, and only the network. We repeat the experiment of He et al. (2016, Fig. 1 and 6) on our data: plain networks of 20 and 56 layers, and the same two with shortcuts.
# Our prediction, from the paper: the deeper plain network will be worse than the shallow one, even on the training images, and shortcuts will fix it. We add a risk: with batch normalization, Adam, a cosine schedule and strong augmentation, the gap may be small or even reversed. The readings for each outcome are written down below, before any number.
# The four networks are four corners of one square. Each pair of neighbours differs by exactly one entry of the configuration, depth or shortcuts. No step is kept or dropped here; Part B starts after it.

# %% [markdown]
# ## A1: PLAIN20, THE CIFAR LAYOUT
#
# This is the network of the paper's CIFAR experiment: ResNet-20 without its shortcuts, 20 layers with 16, 32 and 64 filters. It differs from chapter 1.5's network in four ways: strided convolutions instead of max pooling, no hidden Dense layer, a much narrower and deeper stack, and 17 times fewer parameters (276,948 against 4,769,700). We switch because this is the layout of the paper whose experiment we repeat, and because making our own network that deep would blow the size cap. The two families are not compared by the rule: the numbers are printed side by side, for information.
# The head is new (global average pooling, then one Dense layer), so we check the starting loss.

# %%
#| label: ch2-starting-loss-plain20
print_starting_loss(PLAIN20)

# %% [markdown]
# The check passes in both modes: 3.00 and 3.09 for 20 classes (ln 20 = 3.00), 4.61 and 4.67 for 100 (ln 100 = 4.61).
# The first number is inference mode and the second is training mode. For a plain network they agree. That will not stay true for the residual network of step B1.

# %%
#| label: ch2-demo-plain20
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
# The new network reaches 72.9% (coarse) and 58.5% (fine) on the validation set, at 2.19 s per epoch and 255 s per run. Of those 255 s, 36 are beyond the 100 epochs: mostly the compile. Chapter 1.5's network, loaded as it was trained, scores 84.3% and 74.4% at 3.96 s per epoch (eager). It is a much bigger network and the numbers are for information only.
# In the figure the validation accuracy is mostly at or below the training accuracy, and noisy, for the first 60 epochs or so, and above it only in the last third: the training images are augmented and the validation images are not, and the validation curve settles only as the cosine schedule brings the rate down. The coarse validation curve is nearly flat from about epoch 95, while the fine one still gains about a point after that; the training curve is still rising at epoch 100. This is our baseline for the square.

# %% [markdown]
# ## A2: PLAIN56, DEPTH WITHOUT SHORTCUTS
#
# The change is the `size` entry, from (3, 16) to (9, 16): the same layers, three times as many blocks, and 862,932 parameters instead of 276,948. This step changes the network.
# The risk we wrote down is on the table. With batch normalization and strong augmentation, plain-56 may do about as well as plain-20, or better, since it has three times the parameters.

# %%
#| label: ch2-demo-plain56
plain56_result = run_demo("plain56", PLAIN56)

# %% [markdown]
# Plain-56 reaches 40.4% (coarse) and 34.9% (fine), at 5.76 s per epoch and 671 s per run (95 s beyond the epochs). That is far below plain-20's 72.9% and 58.5%. The deeper network has three times the parameters, and it is much worse. Is that the price of depth, or something a change in the block can fix? He et al. propose a fix: shortcuts.

# %% [markdown]
# ## A3: RESNET20, SHORTCUTS AT 20 LAYERS
#
# The change is the `residual` entry, from False to True: a shortcut around each block. A block now computes x + F(x), where F is its two convolutions, instead of F(x) alone. It learns a correction to its input. Two reasons to expect help. First, a construction (He et al. 2016, sections 1 and 4.1): a deeper plain network could copy a shallower one if its extra layers were the identity, so it should never train worse. But a stack of convolutions and ReLUs must learn that identity exactly, and our training does not find it; with x + F(x), copying needs only F near 0, which small weights give. Second, the way back: an addition hands the gradient unchanged to both of its inputs, so in backpropagation every block is reached along the shortcuts without crossing the layers between (He et al. 2016b, equations 4 and 5). No parameters are added. This step changes the network.

# %%
#| label: ch2-demo-resnet20
resnet20_result = run_demo("resnet20", RESNET20)

# %% [markdown]
# ResNet-20 reaches 75.4% and 60.5%, against 72.9% and 58.5% for plain-20. It costs 2.33 s per epoch against 2.19, and 277 s per run (44 s beyond the epochs).

# %% [markdown]
# ## A4: RESNET56, SHORTCUTS AT 56 LAYERS
#
# The change is the `residual` entry again, this time on plain-56 (equivalently, the `size` entry of ResNet-20): the same 56 layers, with a shortcut around each block, and still 862,932 parameters. This step changes the network.

# %%
#| label: ch2-demo-resnet56
resnet56_result = run_demo("resnet56", RESNET56)

# %% [markdown]
# ResNet-56 reaches 80.2% (coarse) and 68.5% (fine), at 6.05 s per epoch and 715 s per run (110 s beyond the epochs): the best network of the square. The four comparisons say how much of that is the shortcuts and how much is the depth.

# %% [markdown]
# ## THE FOUR COMPARISONS
#
# Degradation is the finding that a deeper plain network is worse than a shallow one even on the training set. That sets it apart from two things it might be confused with. It is not overfitting, because overfitting means a good fit to the training set and a poor one to new images. And, with batch normalization, it is not vanishing gradients. He et al. (2016, section 4.1) argue that their plain networks, trained with batch normalization, have forward signals with non-zero variance, and they verify that the backward gradients have healthy norms. They conjecture instead that deep plain networks may have exponentially low convergence rates. We do not settle the cause here.
# The comparisons are four, all by the rule, with their thresholds printed:
# (a) plain-56 against plain-20: depth without shortcuts;
# (b) ResNet-20 against plain-20: shortcuts at 20 layers;
# (c) ResNet-56 against plain-56: shortcuts at 56 layers, the only pair that differs by the shortcuts alone at depth;
# (d) ResNet-56 against ResNet-20: depth with shortcuts.
# The readings, fixed in advance. For (a): worse means degradation reproduced. Same means not shown at 56 layers with our recipe, and the text would say how much less it shows. Better means not reproduced, with a guess that the three times larger network wins under strong regularization. In every case the chapter continues to Part B. Comparison (c) is the evidence for what shortcuts do at depth, because it is the pair that differs by the shortcuts alone at 56 layers. (b) differs by them alone too, at 20 layers; (b) and (d) are told as they come.

# %%
#| label: ch2-plain-vs-residual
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
    COMPARISON_LOG[letter] = comparisons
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

# %% [markdown]
# Two figures follow, with one curve per network (the mean of the 3 seeds), coarse labels on the left and fine on the right. The first is the training accuracy, measured on the augmented images the network trains on. The second is the validation accuracy, on images without augmentation.

# %%
#| label: ch2-part-a-curves
figure = plot_experiment_comparison([demos[name]["result"] for name in PART_A], metric="accuracy")  # training, augmented images
figure = plot_experiment_comparison([demos[name]["result"] for name in PART_A], metric="val_accuracy")

# %% [markdown]
# The degradation is reproduced, and much more strongly than we feared: (a) is worse on both label sets, by 32.5 points (coarse, threshold 4.5) and 23.6 (fine, threshold 0.4). The first figure shows why. Plain-56's training accuracy (on augmented images) climbs slowly and ends at about 0.31 (coarse) and 0.25 (fine), against about 0.60 and 0.46 for plain-20. So it is not overfitting: the deeper network is worse on the training images too. It is also not stuck: its curve is still rising when the learning rate reaches 0. Whether that means slower or worse we cannot tell from a fixed budget. He et al. report (section 4.1, footnote 3) that on ImageNet three times as many iterations still showed the degradation, so training longer did not fix it for them; we did not try.
# Our gap is much larger than the one in the paper. We do not know why. A guess, not tested: our recipe (Adam, a strong weight decay, heavy augmentation, Glorot initialization, 100 epochs) differs from the paper's SGD recipe and may hit a deep plain network harder. One more honest note: plain-56's three coarse seeds disagree (a standard deviation of 3.1 points on the validation accuracy), while the fine seeds agree (0.2).
# Comparison (c) is the clean one: the same 56 layers with shortcuts are better by 39.8 points (coarse, threshold 4.5) and 33.6 (fine, threshold 1.0). Here the shortcuts alone change the network, and they turn the worst network of the square into the best.
# Comparison (b) is modest: at 20 layers the shortcuts help by 2.4 points (coarse, threshold 0.9) and 2.0 (fine, threshold 1.3), better on both. Comparison (d) is the one the chapter hoped for: with shortcuts, depth pays, by 4.8 points (coarse, threshold 0.7) and 8.1 (fine, threshold 1.6). In the validation figure ResNet-56 pulls clear of ResNet-20 only in the last third of the run, while in the training figure it is ahead from about epoch 15.
# Since (d) is not worse, Part B starts from ResNet-56.

# %% [markdown]
# ## TRAINING ACCURACY WITHOUT AUGMENTATION
#
# The cleanest view of "worse even on training" is the training accuracy without augmentation: the saved models scored on the training images exactly as they are. It is a diagnosis, not a decision, so the rule does not judge it. The table gives the mean and standard deviation over the 3 seeds, next to the validation accuracy. The guard runs first for each network.

# %%
#| label: ch2-part-a-train-accuracy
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
    CLEAN_TRAIN[name] = accuracies
    clean_rows[name] = {
        **{f"{label_type} train acc % (clean)": mean_and_std_percent(accuracies[label_type]) for label_type in LABEL_TYPES},
        **{f"{label_type} val acc %": mean_and_std_percent([run.validation_accuracy for run in demos[name]["result"].runs_for(label_type)])
           for label_type in LABEL_TYPES}}
print(pd.DataFrame(clean_rows).T.to_string())
del clean_training_datasets

# %% [markdown]
# Plain-56 fits the training set worse than plain-20 on both label sets: 41.8% against 77.8% (coarse) and 37.1% against 64.2% (fine). ResNet-56 fits it best: 87.9% and 77.6%. The guard differences are at most 0.06 points, so the right builders were used.
# The gap between clean training and validation accuracy says what kind of problem each network has. Plain-56's is 1.4 points (coarse) and 2.2 (fine): it has not learned the training set, let alone memorized it. The gap of ResNet-56 is 7.7 and 9.1 points, the largest of the four, but far from the 1.00 training accuracy that chapter 1.5's network reached before its augmentation steps. In Part B we find out how far the same network can go.

# %% [markdown]
# # PART B: BUILDING TOWARD THE BEST RESIDUAL NETWORK
#
# A chain, as in chapters 1 and 1.5: one change per step, each tuned by a pilot where it has a knob, the main experiment with 3 seeds on both label sets, and the rule. Comparison (d) was better on both label sets, so the chain starts from ResNet-56 (printed below). Its two steps both change the network.

# %%
#| label: ch2-part-b-start
d_is_worse = "worse" in verdicts_of_comparison["d"].values()
start_name = "resnet20" if d_is_worse else "resnet56"
print(f"comparison (d) is worse on at least one label set: {d_is_worse} -> Part B starts from {start_name}")
current_config, reference_result = demos[start_name]["config"], demos[start_name]["result"]
print("start configuration:", current_config)

# %% [markdown]
# ## B1: PRE-ACTIVATION
#
# This step changes the network, and only how a block is arranged. In the post-activation block a ReLU follows the addition, so the signal on the shortcut path crosses a ReLU in every block. In the pre-activation block (He et al. 2016b, Fig. 4(e)) BN and ReLU move before each convolution and nothing follows the addition:
# ```
# x --+-- BN - ReLU - conv - BN - ReLU - conv --(+)-- out
#     |                                          |
#     +----------------- shortcut ---------------+
# ```
# From the first block to the last, nothing but additions sits on the shortcut path, in the forward and in the backward direction. Following that paper's appendix, the stem keeps its own BN and ReLU, shared by both paths, so the first block skips its first BN and ReLU, and a final BN and ReLU come before the pooling. The change adds no parameters: the count is the same as for the post-activation network, 862,932.
# He et al. (2016b) report that it helps, but mostly at great depth: on CIFAR-10 their test error goes from 6.61 to 6.37 for ResNet-110 and from 7.61 to 4.92 for ResNet-1001, and on CIFAR-100 from 27.82 to 22.71 for ResNet-1001 (their Table 3). They also say the ReLU's harm is not severe at fewer layers (section 4.2). At 56 layers we expected little, and we wrote that expectation in our plan before the run. They note a slightly higher training loss and a lower test error with pre-activation, which they read as a regularization effect, so the curves are worth a look. The starting loss is checked again, because the network changed.

# %%
#| label: ch2-step-preactivation
run_step("preactivation", {"preactivation": True}, check_starting_loss=True)

# %% [markdown]
# The starting-loss check does not pass in inference mode for seed 0, the one printed: 12.27 (coarse, ln 20 = 3.00) and 8.50 (fine, ln 100 = 4.61). In training mode it does: 3.16 and 4.66. Chapter 0 taught that a start far from ln K means something is wrong, and usually it does. Here it is different, and the training will show it. Our explanation, which we did not test: at initialization the moving statistics of batch normalization (the running averages it keeps for inference) are mean 0 and variance 1, so in inference mode it normalizes nothing. In a residual network the signal on the shortcut path is the sum of the outputs of every block, so its variance grows with depth and the untrained network produces large logits (the scores before the softmax). Training mode uses the statistics of the batch itself, which is what the first update sees. For plain-20 the two modes agree, probably because without the additions the signal stays small. The table below repeats the check over several seeds: one draw is not enough to say what the architecture does.
# The result is the same: coarse +0.2 points (threshold 0.8), fine -0.3 (threshold 1.1). Pre-activation reaches 80.4% and 68.3%, against 80.2% and 68.5%, at 5.99 s per epoch and 719 s per run. Dropped, as the paper's numbers suggested it might be at this depth.
# In the figure the two validation curves end together, and the training accuracy ends where ResNet-56's did, about 0.69 and 0.57. The training loss on the fine labels ends slightly higher, 2.190 against 2.162, as in the paper, but the validation accuracy is not better, so we do not see the regularization effect. The new curve is somewhat smoother in the middle on the coarse labels (its largest dip is 12.7 points, against 21.8 for the grey one, near epoch 39) and about the same on the fine labels. It is not enough to move the final number. The next step builds on the post-activation ResNet-56.

# %% [markdown]
# ### The starting loss over four seeds
#
# A diagnosis, not a step: no rule judges it. The weights are random at the start, so the check does not depend on training. We repeat it for the three networks of 56 layers, plain-56 and the post-activation and pre-activation ResNet-56, with seeds 0 to 3, in both modes and on both label sets. Each cell is the mean over the seeds, with the lowest and the highest in brackets. What we look for: whether the plain twin and the residual networks start at ln K, whether it depends on the mode, and how far the seed printed in B1 is from the others.

# %%
#| label: ch2-starting-loss-table
STARTING_LOSS_SEEDS = (0, 1, 2, 3)
STARTING_LOSS_LOG = []  # the numbers of the table, for the book's CSV
starting_loss_configs = {"plain56": PLAIN56, "resnet56 (post-activation)": RESNET56,
                         "resnet56 (pre-activation)": {**RESNET56, "preactivation": True}}
starting_rows = {}
for name, config in starting_loss_configs.items():
    starting_rows[name] = {}
    for label_type in LABEL_TYPES:
        dataset = datasets[label_type]["validation"]
        losses = np.array([starting_losses(config, dataset, seed) for seed in STARTING_LOSS_SEEDS])  # (seeds, 2 modes)
        for column, mode in enumerate(("inference", "training")):
            values = losses[:, column]
            starting_rows[name][f"{label_type} {mode}"] = f"{values.mean():.2f} ({values.min():.2f} to {values.max():.2f})"
            STARTING_LOSS_LOG.append({"network": name, "label_set": label_type, "mode": mode, "mean": round(float(values.mean()), 2),
                                      "min": round(float(values.min()), 2), "max": round(float(values.max()), 2)})
print(f"loss of the untrained model, mean (min to max) over seeds {STARTING_LOSS_SEEDS}; "
      f"ln 20 = {math.log(20):.2f}, ln 100 = {math.log(100):.2f}")
print(pd.DataFrame(starting_rows).T.to_string())

# %% [markdown]
# Plain-56 starts exactly at ln K in inference mode on all four seeds (3.00 and 4.61), and just above it in training mode (3.17 and 4.68). Both residual networks start far above it in inference mode: the post-activation ResNet-56 at 13.48 (coarse) and 13.54 (fine) on average, the pre-activation one at 8.95 and 7.48. In training mode, with batch statistics, the pre-activation network comes back to about ln K (3.15 and 4.68), while the post-activation one stays well above it (6.84 and 7.09, about 2.3 and 1.5 times ln K). Seed 0, the one printed in B1, is the highest of the four for pre-activation in inference mode (12.27 and 8.50), so B1 showed the worst case, not a typical one.
# Both residual networks trained well in Part A and B1, so starting far above ln K is here a property of this architecture with this initialization, not a bug. Why the pre-activation network comes back to ln K in training mode and the post-activation one does not, this chapter does not settle.

# %% [markdown]
# ## B2: NETWORK SIZE, DEPTH AGAINST WIDTH
#
# This step changes the network again: its size. The depth and width of the stages are one entry, `size`, and the cap is the same as in chapter 1.5, about 5 million parameters, with no limit on the number of convolutions. ResNet-56 has 862,932 parameters, so there is room to grow in both directions. The candidates, fixed in advance, are (blocks, base width) = (9, 32) with 3.42 million parameters, (5, 48) with 4.18 million, (3, 64) with 4.31 million and (2, 64) with 2.76 million. The middle two are the clean question: (5, 48) is deeper and thinner, (3, 64) shallower and wider, at almost the same size. (9, 32) is the deepest, (2, 64) the smallest. The pilot trains each for 100 epochs in the form we kept, post-activation, with one seed and the fine labels. ResNet-110 at the thin width is not a candidate: it is slow and has only 1.74 million parameters (see the catalog).

# %%
#| label: ch2-size-pilot
for size in SIZE_CANDIDATES:
    parameters = count_parameters(model_builder({**current_config, "size": size}))
    assert parameters <= SIZE_CAP, f"{size} is over the size cap"
    print(f"candidate {size}: {parameters:,} parameters, {count_convolutions(model_builder({**current_config, 'size': size}))} convolutions")
picked_size = pilot("size", "size", SIZE_CANDIDATES)

# %% [markdown]
# The pilot picks the shallow wide network and puts the deepest thin one last: 75.8% for (9, 32), 78.3% for (5, 48), 79.1% for (3, 64) and 77.1% for (2, 64). The pick is (3, 64), with 4,314,660 parameters, 19 convolutions and the shortest epoch of the three big ones (7.34 s, against 9.18 for (5, 48) and 9.26 for (9, 32)).
# This points the way Zagoruyko and Komodakis (2016) found: a wide 16-layer residual network matches or beats much deeper thin ones and trains several times faster (their abstract), and at a fixed widening factor (8 or 10) accuracy rose from 16 to 28 layers and fell at 40. In their notation, WRN-n-k (n convolutional layers, widening factor k over the original width of 16), our pick is roughly a WRN-20-4. We read the pilot with care: it is one seed. The gap between (3, 64) and (5, 48) is about 0.9 points, within what seeds do to each other here (Part A's standard deviations on the fine labels were 0.2 to 0.9), so those two are not really separated. The deepest candidate is a clearer loser: (9, 32) is 2.5 to 3.3 points below them. Its 1.3 points below (2, 64) is within one-seed noise.

# %%
#| label: ch2-step-size
run_step("size", {"size": picked_size})

# %% [markdown]
# The size step is kept, with the largest gain of Part B: coarse +6.4 points (threshold 0.7), fine +10.4 (threshold 1.0). Validation goes to 86.7% and 79.0%. The parameters grow from 862,932 to 4,314,660 (+3,451,728, five times) and an epoch takes 7.35 s instead of 6.05: the network is five times as large but has far fewer layers. A run takes 786 s, 52 of them beyond the epochs, mostly the compile.
# The figure shows a validation curve well above the grey one almost from the start, with far fewer and smaller dips than ResNet-56's: the largest dips of its mean curve are 5 to 7 points, against up to 21.8 for ResNet-56's. The training accuracy ends at about 0.81 (coarse) and 0.74 (fine), below the validation accuracy, as in chapter 1.5's TrivialAugment step.
# So the wide, shallow network uses its size well. This step does not tell us how much the shortcuts contribute: comparison (e), below, trains its plain twin to ask. We did not retest pre-activation at this size.

# %% [markdown]
# # THE FINAL COMPARISON
#
# The headline. The chain's final network, ResNet-20 at base width 64 (4,314,660 parameters, 19 convolutions, option A shortcuts), goes up against chapter 1.5's final network (4,769,700 parameters, 8 convolutions), the best plain network we could build within the cap. Both are predicted with the mirror trick, which was kept in chapter 1.5 and is not judged again here, and the rule decides, with the reading fixed in advance (see the plan).
# Two sentences of caution. The rule treats the two sets of accuracies as independent, although both were measured on the same validation images, which is conservative. And the two networks differ in many ways at once: strided convolutions against max pooling, no hidden Dense layer, a stem, depth, width and shortcuts. So this comparison can say which network is better, never that the shortcuts caused the gap. That evidence is comparison (c) of Part A, and, at the final size, comparison (e) below.
# The cell also prints the accuracy without the trick, for information, and the size and speed of both networks.

# %%
#| label: ch2-final-vs-chapter15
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

# %% [markdown]
# With the mirror trick, the residual network gets 87.5% (coarse) and 79.7% (fine) on the validation set, against 85.1% and 75.4% for chapter 1.5's network: +2.5 points (threshold 0.7) and +4.3 (threshold 0.6), better on both. The reading fixed in advance applies: the residual network beats our best plain network within the same cap. Without the trick the picture is the same, 86.7% against 84.3% and 79.0% against 74.4%.
# The cost is the speed. As trained, the final network takes 7.35 s per epoch (compiled) and chapter 1.5's takes 3.96 s (eager). That is not the same setting, so the cells below train chapter 1.5's network compiled, once, to compare at equal settings.
# At equal settings, both compiled, the final network costs 2.8 times as much per epoch as chapter 1.5's (7.35 s against 2.66 s, measured in the cell below).
# A whole run takes 786 s (52 s of it beyond the epochs: compiling and the other per-run work) against 398 s (2 s beyond). The final network also has fewer parameters (4.31 million against 4.77 million) and more than twice the convolutions (19 against 8). Whether the better network is worth the longer training is a decision for the reader's budget.

# %%
#| label: ch2-final-curves
figure = plot_training_curves(final_result, reference=chapter15["result"])

# %% [markdown]
# The figure shows the plain per-epoch curves, without the mirror trick (the trick is applied to the final numbers only). The new validation curve starts below the grey one of chapter 1.5, follows it until about epoch 60 on the coarse labels (on the fine labels it is ahead from about epoch 45), then pulls ahead and ends above it on both label sets, while the cosine schedule brings the rate down.

# %% [markdown]
# ### Chapter 1.5's network, compiled
#
# The speed above mixes two settings, and we assumed that compiling does not change what a network learns. One run checks both: chapter 1.5's network, trained again with the same recipe but compiled (seed 0, fine labels only: one run, a rough check, not a proof). We read two things. Its seconds per epoch, against the final network's, give the cost at equal settings. Its validation accuracy, set beside the three eager seeds, tells us whether compiling moved the result outside what seeds do to each other.

# %%
#| label: ch2-compiled-check
chapter15_compiled = train_experiment(f"{PREFIX}_chapter15_compiled", build_reference_model, seeds=(0,), label_types=("fine",),
                                      jit_compile=True)
compiled_run = chapter15_compiled.runs[0]
eager_fine = [run.validation_accuracy for run in chapter15["result"].runs_for("fine")]
print(f"chapter 1.5's network, compiled, seed 0, fine: validation {100 * compiled_run.validation_accuracy:.1f}% "
      f"(eager seeds: {', '.join(f'{100 * accuracy:.1f}%' for accuracy in eager_fine)}) | "
      f"{compiled_run.median_seconds_per_epoch:.2f} s/epoch compiled against "
      f"{np.mean([run.median_seconds_per_epoch for run in chapter15['result'].runs]):.2f} eager")
print(f"per epoch, at equal settings (both compiled), the final network costs "
      f"{np.mean([run.median_seconds_per_epoch for run in final_result.runs]) / compiled_run.median_seconds_per_epoch:.1f} "
      f"times chapter 1.5's network")

# %% [markdown]
# The compiled run reaches 74.1% on the fine labels, inside the range of the three eager seeds (74.0% to 74.8%): compiling did not move the result beyond what seeds do to each other, as far as one run on this network can tell. The residual networks were trained only compiled, so the check does not cover them directly. It is also faster: 2.66 s per epoch against 3.96 s eager, a third less. At equal settings the final network costs 2.8 times as much per epoch, so its 4.3 points on the fine labels are paid for with almost three times the training time per epoch.

# %% [markdown]
# ### Comparison (e): the plain twin of the final network
#
# The final comparison says our network is better than chapter 1.5's, not why: the two differ in layout, depth, width and shortcuts. Part A isolated the shortcuts at width 16: (c) at 56 layers, and (b) at 20 layers, where they gave only +2.4 and +2.0. The final network has 20 layers and width 64. Here we ask it at the final size: the same (3, 64) network with the `residual` entry set to False and nothing else, 3 seeds on both label sets, the same recipe. Option A shortcuts have no parameters, so the twin has exactly the same count. It is a diagnosis, not a step of the chain, which is over: the rule judges the final network against its twin, and nothing is kept or dropped.
# The readings are fixed in the code below, written before the twin was trained. Better: the shortcuts help at the final size too, and part of the gain over chapter 1.5 is theirs. The same: at 20 layers and width 64 they make no measurable difference, and the gain comes from the rest of the network. Worse: the twin is better, and the shortcuts are not what makes the final network good. Mixed: told per label set. For information, the cell also prints the twin against chapter 1.5's network, and draws its curves against the final network's.

# %%
#| label: ch2-plain-twin
TWIN_READING = {  # fixed before the twin was trained
    "better": "the shortcuts help at the final size too: part of the gain over chapter 1.5 is theirs",
    "same": "at 20 layers and width 64 the shortcuts make no measurable difference: the gain over chapter 1.5 comes from "
            "the rest of the network (layout, width, depth)",
    "worse": "the plain twin is better: the shortcuts are not what makes the final network good",
    "mixed": "better on one label set and worse on the other: told per label set",
}
twin_config = {**final_config, "residual": False}
assert one_key_change(final_config, twin_config) == {"residual": False}
twin_result = train_experiment(f"{PREFIX}_final_plain_twin", model_builder(twin_config))
twin = {"name": "final plain twin", "part": "check", "change": {"residual": False}, "result": twin_result, "config": twin_config,
        "build_model": model_builder(twin_config), "kept": False, "verdict": "diagnostic"}
experiments.append(twin)
print(f"plain twin of the final network: {parameter_count(twin_result):,} parameters (fine) | {speed_note(twin_result)}")
twin_decision = decide_keep(final_result, twin_result)  # the residual network judged against its plain twin
print("(e) final (residual) vs its plain twin:", twin_decision.reason)
twin_verdicts = set(comparison.verdict for comparison in twin_decision.comparisons.values())
twin_overall = ("mixed" if {"better", "worse"} <= twin_verdicts else "worse" if "worse" in twin_verdicts else
                "better" if "better" in twin_verdicts else "same")
print("    reading (fixed in advance):", TWIN_READING[twin_overall])
print("for information, the plain twin against chapter 1.5's network (no TTA):", {
    label_type: f"{100 * twin_result.mean_validation_accuracy(label_type):.1f}% against "
                f"{100 * chapter15['result'].mean_validation_accuracy(label_type):.1f}%" for label_type in LABEL_TYPES})
figure = plot_training_curves(twin_result, reference=final_result)

# %% [markdown]
# Without the mirror trick, as in all the rule's comparisons before the final one, the residual network beats its plain twin on both label sets: +1.7 points on the coarse labels (threshold 0.8) and +1.5 on the fine labels (threshold 0.6). The reading fixed in advance applies: the shortcuts help at the final size too, and part of the gain over chapter 1.5 is theirs. The effect is somewhat smaller than in (b), which also compared residual and plain at 20 layers, but at width 16 (+2.4 and +2.0), and nothing like (c) at 56 layers (+39.8 and +33.6): at 20 layers a plain network trains well and the shortcuts add a little; at 56 they decide whether it trains at all.
# In the figure the twin's validation curve stays below the final network's almost all the way. The gap is largest in the first 30 epochs, often 10 points or more, and narrows as the learning rate comes down: the shortcuts make the network learn faster, and most of that lead is gone by the end. The printed "keep" is the rule's output for this pair, not a step: the chain is over.
# For information, the twin itself beats chapter 1.5's network, 85.0% against 84.3% (coarse) and 77.4% against 74.4% (fine), without the trick. Both differences come from the same means, so they split the gain of the final network over chapter 1.5 (without the trick, +2.4 and +4.5). On the coarse labels 1.7 of the 2.4 points come with the shortcuts and 0.7 from the rest of the network; on the fine labels 1.5 of 4.5 come with the shortcuts and 3.0 from the rest. The rule did not judge the twin against chapter 1.5, and 0.7 points is small, so read this as a split of the gain, not as two measured effects.

# %% [markdown]
# ### Training accuracy without augmentation, for the final networks
#
# At the end of chapter 1.5 we read its curves as a network limited by generalization, but we never measured how well it fits its training images as they are: the training accuracy in the curves is on augmented images, which are harder. Here we measure it for the three final networks, chapter 1.5's, chapter 2's and the plain twin, as we did for Part A: the mean and standard deviation over the 3 seeds on the training images without augmentation, next to the validation accuracy (without the mirror trick). A training accuracy near 100% would be memorizing; the gap between the two columns is the generalization gap. A diagnosis, no rule. The guard runs first for each network.

# %%
#| label: ch2-final-train-accuracy
clean_training_datasets = {
    label_type: build_datasets(cifar, label_type, train_indices, validation_indices, build_evaluation_transform())["train"]
    for label_type in LABEL_TYPES
}
final_clean_rows = {}
for experiment in (chapter15, final, twin):
    accuracies = clean_training_accuracies(experiment)  # runs the guard first
    CLEAN_TRAIN[experiment["name"]] = accuracies
    final_clean_rows[experiment["result"].experiment_name] = {
        **{f"{label_type} train acc % (clean)": mean_and_std_percent(accuracies[label_type]) for label_type in LABEL_TYPES},
        **{f"{label_type} val acc % (no TTA)": mean_and_std_percent(
            [run.validation_accuracy for run in experiment["result"].runs_for(label_type)]) for label_type in LABEL_TYPES}}
print(pd.DataFrame(final_clean_rows).T.to_string())
del clean_training_datasets

# %% [markdown]
# The gap between the two columns is each network's generalization gap. None of the three reaches 100% on its training images: chapter 1.5's network fits 94.9% (coarse) and 90.3% (fine), ours 97.3% and 94.1%, the twin 95.6% and 92.2%. The gaps are almost the same: 10.6, 10.6 and 10.7 points on the coarse labels, and 15.9, 15.1 and 14.8 on the fine labels. So the better networks did not close the generalization gap: they fit the training images better, and the validation accuracy rose by about as much.

# %% [markdown]
# ## THE ENSEMBLE OF THE SEEDS (AN EXTRA)
#
# As in chapter 1.5, the ensemble averages the softmax outputs of the 3 seeds of the final model, with the mirror trick on top. It is an extra: one number per label set, with no spread, so the rule cannot judge it. It costs three trained networks and three times the prediction time. The test set is touched once, below.

# %%
#| label: ch2-final-ensemble
ensemble_validation = {
    label_type: ensemble_accuracy(final_result, label_type, final_build_model, datasets[label_type]["validation"], RUNS_DIR,
                                  flip_test_time=True)
    for label_type in LABEL_TYPES
}
print("ensemble of the 3 seeds, validation, with TTA:",
      {label_type: f"{100 * accuracy:.1f}%" for label_type, accuracy in ensemble_validation.items()})

# %% [markdown]
# The ensemble reaches 88.8% (coarse) and 81.0% (fine) on the validation set, against 87.5% and 79.7% for a single model with the trick: +1.3 points on both, at three times the cost. In chapter 1.5 the ensemble added +1.3 and +1.8.

# %% [markdown]
# ## THE FINAL MODEL ON THE TEST SET
#
# The test set is touched once, here, for chapter 2's final network with the mirror trick, for the ensemble of its 3 seeds, and for its fine models scored on the 20 coarse classes by mapping each fine prediction to its superclass. Chapter 1.5's test numbers are quoted from its notebook, not recomputed: 84.9% and 75.4%, and 86.2% and 77.1% for its ensemble. As in chapter 1.5, the decisions of the chapter shared the validation set, so the test score is the honest one.

# %%
#| label: ch2-final-test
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
# The test accuracy is 87.4% on the coarse labels and 79.9% on the fine labels, and the ensemble of the 3 seeds reaches 88.6% and 81.8%. Chapter 1.5's network scored 84.9% and 75.4% (ensemble 86.2% and 77.1%), so the single model gains +2.5 points (coarse) and +4.5 (fine), and the ensemble +2.4 and +4.7. Chapter 1's final model scored 66.9% and 54.5%.
# The test score is within 0.1 points of the validation score for the single models (-0.1 and +0.1) and within 0.8 for the ensemble (-0.1 and +0.8), so we see no sign that the decisions of the chapter inflated the validation numbers. The fine models, asked the 20-class question, score 88.5%, 1.1 points above the 87.4% of the models trained for it. We noticed half a point in chapter 1.5 too, and with 3 seeds we build nothing on it.

# %% [markdown]
# ## SUMMARY
#
# The chapter trained its runs compiled on an RTX 5080.
# It has 47 runs in two jobs: the first 40 in 6 hours 43 minutes, then the plain twin's 6 runs and the compiled check in 1 hour 22 minutes (a job that also re-evaluated saved runs), about 8 hours in all. The square of Part A showed degradation, and showed that shortcuts remove it. Part B kept one of two steps. The table has one row per experiment: the Part A rows are the demonstration, the Part B rows have their verdicts, and the last line is the final comparison. The figure shows each experiment's final validation accuracy, coarse and fine in two colours, with one standard deviation as the bar. Filled means a kept step of Part B. Hollow means everything else: the dropped step, but also the Part A demonstrations, the reference and the plain twin, which are not steps of the chain. Read left to right, the square drops at plain-56 and recovers with shortcuts, and the size step is the big climb after it.

# %%
#| label: ch2-steps-table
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
#| label: ch2-summary-plot
figure = plot_steps([e["result"] for e in experiments], [e["part"] == "B" and e["kept"] for e in experiments])  # demos and the reference are not kept steps

# %% [markdown]
# ## THE TUTORIAL TABLE
#
# The networks of the tutorial side by side. Chapters 1 and 1.5 are quoted from their notebooks, whose test numbers were measured once there; chapter 1.5's validation numbers are measured here with the mirror trick. Chapter 2's network is the best of the three on every accuracy column: 87.4% and 79.9% on the test set against 84.9% and 75.4% for chapter 1.5, with fewer parameters and more convolutions than chapter 1.5's. By the final comparison it is the tutorial's best network, and it is the one chapter 3 has to beat.

# %%
#| label: ch2-tutorial-table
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
# Every architecture tool we did not test, with the reason, next to the ones we did. A few lines need a word.
# Projection shortcuts (1x1 convolutions): He et al. (2016, Table 3, on ImageNet) found option B slightly better than option A and option C marginally better than B, with differences small enough that projections are not essential. With many blocks, though, 1x1 shortcuts on every unit hurt: 12.22% against 6.61% on ResNet-110 (He et al. 2016b, Table 1). Option A also keeps a plain network and its residual twin at the same number of parameters, which Part A needed.
# Zero-initialized last BN of each block (Goyal et al. 2017, section 5.1): set the scale of the last batch normalization of every residual block to 0, so that every block starts as the identity and the signal first goes along the shortcuts. It looks made for the starting state we saw in step B1, but it is an initialization tool, and chapter 1.5 left initializations alone, so we kept Glorot.
# Wide residual networks: Zagoruyko and Komodakis (2016) give 11.0 million parameters for WRN-16-8 and 36.5 million for WRN-28-10, over twice and over seven times our cap. They also put dropout between the two convolutions of a block, which lowered the error of WRN-28-10 by 0.11 points on CIFAR-10 and 0.4 on CIFAR-100; dropout was dropped in chapter 1.5.

# %%
#| label: ch2-catalog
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
    ("Compiled training", "optimization", "torch.compile of the training step", "all experiments of the chapter", "a speed setting, checked once on chapter 1.5's network"),
    ("Flip test-time augmentation, seed ensemble", "inference", "average predictions of the mirror image, of the 3 seeds", "final comparison, ensemble", "kept in chapter 1.5, applied here"),
    # not tested, with the reason
    ("Projection shortcuts, option B (1x1 convolution only where the shape changes)", "network", "learned shortcut where the shape changes", "not tested",
     "He et al. 2016 (Table 3, on ImageNet): slightly better than A (24.52 against 25.03 top-1 error); option A keeps plain and residual twins at equal parameters"),
    ("Projection shortcuts, option C (1x1 convolution on every shortcut)", "network", "learned shortcut on every block", "not tested",
     "marginally better than B on ImageNet (24.19), but 12.22% against 6.61% on ResNet-110 with 1x1 shortcuts on all units (He et al. 2016b, Table 1)"),
    ("Bottleneck blocks (1x1, 3x3, 1x1; ResNet-164)", "network", "cheaper blocks for very deep networks", "not tested", "made for very deep networks"),
    ("Very deep thin networks (ResNet-110, ResNet-1001)", "network", "more depth at 16 base width", "not tested", "slow here: twice the blocks of ResNet-56, so about twice its time per epoch (an estimate)"),
    ("Zero-initialized last BN of each block (Goyal et al. 2017)", "network", "each block starts as the identity", "not tested", "an initialization tool; Glorot kept"),
    ("Dropout inside wide blocks (Zagoruyko and Komodakis 2016)", "network", "dropout between the two convolutions", "not tested", "dropout was dropped in chapter 1.5"),
    ("Stochastic depth, squeeze-and-excitation, ResNeXt, DenseNet", "network", "later refinements of the residual idea", "not tested", "beyond this chapter"),
    ("Bigger wide ResNets (WRN-16-8, WRN-28-10)", "network", "much wider blocks", "not tested", "over the size cap: 11.0M and 36.5M parameters (Zagoruyko and Komodakis 2016, Table 5)"),
    ("SGD, He initialization, MixUp, EMA, dropout, the budget", "optimization", "chapter 1.5's tools", "not retested",
     "they had their step in chapter 1.5: the recipe stays 1.5's so the architecture is the only change"),
]
catalog_table = pd.DataFrame(CATALOG, columns=["tool", "category", "what it does", "where tested", "verdict"])
print(catalog_table.to_string(index=False))

# %% [markdown]
# ## WHAT WE LEARNED
#
# The chapter took us from a plain network with a generalization gap to a residual network that does better with fewer parameters: it fits its training images better and generalizes better, with the same gap. Validation, with the mirror trick, went from 85.1% and 75.4% to 87.5% and 79.7%, and the test set from 84.9% and 75.4% to 87.4% and 79.9%.
# 1. Depth without shortcuts hurt, here a lot. Plain-56 was 32.5 points (coarse) and 23.6 (fine) below plain-20, and worse on the training images too, so the problem is how hard the network is to train, not overfitting. Our gap is much larger than the paper's, and we only have guesses why.
# 2. Shortcuts remove it. The same 56 layers with shortcuts were better by 39.8 and 33.6 points, the only pair that differs by the shortcuts alone at 56 layers, and with them depth paid: ResNet-56 beat ResNet-20 by 4.8 and 8.1. At the final size, 20 layers and width 64, the plain twin (e) says they still help, but by much less: +1.7 and +1.5 without the mirror trick.
# 3. A rearranged block gave nothing at 56 layers. Pre-activation was the same (+0.2 and -0.3), as the paper's numbers suggested: its gains are at 1001 layers. We did not retest it at the final size. Its starting-loss check taught us something else: a residual network can start far above ln K. Over four seeds both ResNet-56 did in inference mode, the post-activation one in training mode too, while plain-56 started at ln K. A likely reason is that the signals add up along the shortcuts while batch normalization's moving statistics are still untrained. Chapter 0's rule, that far from ln K means something is wrong, needs this exception: here both residual networks trained well, so it was a property of the architecture at initialization, not a bug.
# 4. Within the cap, the wider shallow network won the pilot over the deeper thin one (one seed, so a hint), in line with Zagoruyko and Komodakis. The size step was the largest of Part B: +6.4 and +10.4. So depth paid with shortcuts at a fixed width (d), but inside the cap the best network we found is shallow and wide: 20 layers, 19 convolutions.
# 5. The residual network beats our best plain network within the same cap: +2.5 and +4.3 with the trick on validation, +2.5 and +4.5 on the test set. It costs more to train: 2.8 times as much per epoch at equal settings (7.35 s against 2.66 s, both compiled). The two networks differ in many ways, so that comparison says which is better, not that the shortcuts caused the gap. Part A's comparison (c) is where the shortcuts speak at 56 layers, and (e) at the final size: by that reckoning they give part of the gain, roughly 1.7 of 2.4 points on the coarse labels and 1.5 of 4.5 on the fine labels, without the trick.
# 6. The better networks did not close the generalization gap. Measured on the training images without augmentation, chapter 1.5's network, ours and the plain twin all sit about 10.6 points above their validation accuracy on the coarse labels and about 15 on the fine labels: ours fits its training images better and gains about as much on validation. None memorizes them (at most 97.3%).
# One limit to remember: each pilot is one seed, and the final recipe was tuned for a plain network in chapter 1.5, not for this one. The plain twin (e) is our only evidence about the shortcuts at the final size. It says they help there, with 3 seeds and margins twice their thresholds or more. It does not say what makes the rest of the gain: the twin differs from chapter 1.5's network in layout, width and depth at once, and we did not separate them.
# Chapter 3 changes where the weights come from: pretrained ResNets, trained on ImageNet, 1.28 million images (He et al. 2016). They are relatives of our network, not copies. ResNet-18 and 34 use two-convolution blocks like ours, but start with a 7x7 convolution of stride 2 and a max pooling instead of our 3x3 stem (Table 1 there). ResNet-50 and larger use bottleneck blocks (1x1, 3x3, 1x1) and, in the paper, projection shortcuts where the size changes (option B), and all of them see images far larger than 32x32. The question is how much that adds to our best network, 87.4% and 79.9% on the test set, which learned from CIFAR-100 alone.


# %% [markdown]
# The numbers of this chapter are saved to small CSV files in `book/data/`, which the book pages read.

# %%
#| label: ch2-save-results
BOOK_DATA = Path("book/data") if Path("book").exists() else Path("../book/data")
BOOK_DATA.mkdir(parents=True, exist_ok=True)


def percent(value):
    return None if value is None else round(100 * float(value), 4)


def comparison_row(comparison_id, question, change, new_result, reference_result_, comparisons, kept=None):
    """One row of ch2_comparisons.csv from the two experiments and the `Comparison` objects of the two label sets."""
    row = {"id": comparison_id, "question": question, "change": change, "new": new_result.experiment_name,
           "reference": reference_result_.experiment_name}
    for label_type in LABEL_TYPES:
        comparison = comparisons[label_type]
        row[f"{label_type}_mean"] = percent(new_result.mean_validation_accuracy(label_type))
        row[f"{label_type}_reference_mean"] = percent(reference_result_.mean_validation_accuracy(label_type))
        row[f"{label_type}_difference"] = percent(comparison.difference)
        row[f"{label_type}_threshold"] = percent(comparison.threshold)
        row[f"{label_type}_verdict"] = comparison.verdict
    row["kept_or_better"] = kept
    return row


comparison_questions = {  # id: (plain-language question, what changed)
    "a": ("A1", "Does depth hurt a plain network?", "plain20 -> plain56: blocks per stage 3 -> 9"),
    "b": ("A2", "Do shortcuts help a 20-layer network?", "plain20 -> resnet20: shortcuts added"),
    "c": ("A3", "Do shortcuts help a 56-layer network?", "plain56 -> resnet56: shortcuts added"),
    "d": ("A4", "Does depth help a network with shortcuts?", "resnet20 -> resnet56: blocks per stage 3 -> 9"),
}
comparison_rows = []
for letter, new_name, reference_name, meaning in COMPARISONS:
    comparison_id, question, change = comparison_questions[letter]
    comparisons = COMPARISON_LOG[letter]
    comparison_rows.append(comparison_row(comparison_id, question, change, demos[new_name]["result"], demos[reference_name]["result"], comparisons,
                                          kept=all(c.verdict != "worse" for c in comparisons.values())
                                          and any(c.verdict == "better" for c in comparisons.values())))
part_b_questions = {"preactivation": ("B1", "Does putting batch norm and ReLU before each convolution help?"),
                    "size": ("B2", "Is a deeper or wider residual network better, inside the size cap?")}
for experiment in experiments:
    if experiment["name"] in part_b_questions:
        comparison_id, question = part_b_questions[experiment["name"]]
        decision = experiment["decision"]
        comparison_rows.append(comparison_row(
            comparison_id, question, f"{experiment['change']} (pilot pick {PILOT_PICKS.get(experiment['name'], '-')})",
            experiment["result"], next(e["result"] for e in experiments if e["result"].experiment_name == experiment["reference_name"]),
            decision.comparisons, kept=decision.keep))
comparison_rows.append(comparison_row(
    "E", "Do the shortcuts matter in the final network?", "final network -> its plain twin (residual False), judged as residual vs twin",
    final_result, twin_result, twin_decision.comparisons, kept=twin_decision.keep))
comparison_rows.append(comparison_row(
    "F", "Does the final residual network beat chapter 1.5's best plain network (both with TTA)?",
    "chapter 1.5 final -> chapter 2 final", final_tta, chapter15_tta,
    final_decision.comparisons, kept=final_decision.keep))
pd.DataFrame(comparison_rows).to_csv(BOOK_DATA / "ch2_comparisons.csv", index=False)

# The networks: validation (no TTA) from the experiments, clean training accuracy where the chapter measured it.
network_rows = []
for experiment in experiments:
    result, name = experiment["result"], experiment["name"]
    config = experiment.get("config")
    row = {"name": name, "experiment": result.experiment_name, "part": experiment["part"],
           "layers": count_convolutions(experiment["build_model"]) + 2 if config is None
           else 6 * config["size"][0] + 2,
           "residual": None if config is None else config["residual"],
           "preactivation": None if config is None else config["preactivation"],
           "size": "-" if config is None else str(config["size"]),
           "parameters_coarse": parameter_count(result, "coarse"), "parameters_fine": parameter_count(result),
           "seconds_per_epoch": round(float(np.mean([run.median_seconds_per_epoch for run in result.runs])), 2)}
    for label_type in LABEL_TYPES:
        row[f"{label_type}_validation_mean"] = percent(result.mean_validation_accuracy(label_type))
        row[f"{label_type}_validation_std"] = percent(result.std_validation_accuracy(label_type))
        clean = CLEAN_TRAIN.get(name)
        row[f"{label_type}_train_mean"] = None if clean is None else percent(np.mean(clean[label_type]))
        row[f"{label_type}_train_std"] = None if clean is None else percent(np.std(clean[label_type], ddof=1))
    network_rows.append(row)
pd.DataFrame(network_rows).to_csv(BOOK_DATA / "ch2_networks.csv", index=False)

# Final test table: chapter 2 with TTA (as printed), the ensemble, fine as coarse; chapter 1.5 with TTA for validation.
final_rows = []
for name in validation_scores:
    final_rows.append({"model": "chapter 2 final", "label_set": name, "tta": True,
                       "validation_mean": percent(np.mean(validation_scores[name])),
                       "validation_std": percent(np.std(validation_scores[name], ddof=1)),
                       "test_mean": percent(np.mean(test_scores[name])), "test_std": percent(np.std(test_scores[name], ddof=1))})
for label_type in LABEL_TYPES:
    final_rows.append({"model": "chapter 2 final", "label_set": f"{label_type}_ensemble", "tta": True,
                       "validation_mean": percent(ensemble_validation[label_type]), "validation_std": None,
                       "test_mean": percent(test_scores[f"{label_type}_ensemble"]), "test_std": None})
for label_type in LABEL_TYPES:
    accuracies = [run.validation_accuracy for run in chapter15_tta.runs_for(label_type)]
    final_rows.append({"model": "chapter 1.5 final", "label_set": label_type, "tta": True,
                       "validation_mean": percent(np.mean(accuracies)), "validation_std": percent(np.std(accuracies, ddof=1)),
                       "test_mean": CHAPTER15_TEST[label_type], "test_std": None})
    final_rows.append({"model": "chapter 1.5 final", "label_set": f"{label_type}_ensemble", "tta": True,
                       "validation_mean": None, "validation_std": None,
                       "test_mean": CHAPTER15_TEST[f"{label_type}_ensemble"], "test_std": None})
    final_rows.append({"model": "chapter 1 final", "label_set": label_type, "tta": False,
                       "validation_mean": CHAPTER1_FINAL["validation"][label_type], "validation_std": None,
                       "test_mean": CHAPTER1_FINAL["test"][label_type], "test_std": None})
for label_type in LABEL_TYPES:
    final_rows.append({"model": "chapter 2 final", "label_set": f"{label_type}_without_tta", "tta": False,
                       "validation_mean": percent(final_result.mean_validation_accuracy(label_type)),
                       "validation_std": percent(final_result.std_validation_accuracy(label_type)),
                       "test_mean": None, "test_std": None})
pd.DataFrame(final_rows).to_csv(BOOK_DATA / "ch2_final.csv", index=False)

# The pilot of the size step, the starting-loss table, the speed check and the catalog.
pilot_rows = [{"tool": record["tool"], "candidate": record["candidate"], "coarse_validation": None,
               "fine_validation": percent(record["fine_validation"]), "picked": record["picked"],
               "parameters": record["parameters"], "seconds_per_epoch": round(record["seconds_per_epoch"], 2)}
              for record in PILOT_LOG]
pd.DataFrame(pilot_rows).to_csv(BOOK_DATA / "ch2_pilots.csv", index=False)
pd.DataFrame(STARTING_LOSS_LOG).to_csv(BOOK_DATA / "ch2_starting_losses.csv", index=False)
eager_seconds = float(np.mean([run.median_seconds_per_epoch for run in chapter15["result"].runs]))
final_seconds = float(np.mean([run.median_seconds_per_epoch for run in final_result.runs]))
pd.DataFrame([
    {"item": "chapter15_compiled_fine_validation_seed0", "value": percent(compiled_run.validation_accuracy)},
    {"item": "chapter15_compiled_seconds_per_epoch", "value": round(compiled_run.median_seconds_per_epoch, 2)},
    {"item": "chapter15_eager_seconds_per_epoch", "value": round(eager_seconds, 2)},
    {"item": "final_seconds_per_epoch", "value": round(final_seconds, 2)},
    {"item": "final_over_chapter15_cost_both_compiled", "value": round(final_seconds / compiled_run.median_seconds_per_epoch, 2)},
]).to_csv(BOOK_DATA / "ch2_speed.csv", index=False)
catalog_table.to_csv(BOOK_DATA / "ch2_catalog.csv", index=False)
print("saved", sorted(path.name for path in BOOK_DATA.glob("ch2_*.csv")))
