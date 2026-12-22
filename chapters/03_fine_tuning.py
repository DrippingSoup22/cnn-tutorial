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
# ## CHAPTER 3: FINE-TUNING A PRETRAINED NETWORK
#
# Chapter 2 ended with a residual network trained from CIFAR-100 alone: 87.4% (coarse labels) and 79.9% (fine labels) on the test set with the mirror trick (averaging the prediction of each image and of its mirror image, "TTA" in the tables). Its remaining limit is data: 45,000 small images teach a network a lot, but not everything. This chapter asks how much more a network gets from weights that were learned on 1.28 million photographs of ImageNet before CIFAR-100 was ever seen.
# The idea is called transfer learning. A network trained on ImageNet has learned edges, textures, parts of objects: things that any photograph contains. Its weights are the starting point of a new network, which is then trained on CIFAR-100, a little (only a new last layer) or fully (every layer, at a small learning rate). The second is called fine-tuning. The network is a ResNet-50 (He et al., 2016) with the weights shipped with Keras.
# The chapter goes in three parts, each a few steps of the same chain as before: one change at a time, 3 seeds on both label sets, and the rule decides.
# 1. Section 3.1, borrowed weights: step 0, the reference (chapter 2's network, no training here); step 1, only a new head on top of the frozen ResNet-50;
# 2. Section 3.2, fine-tuning: step 2, every layer trains; step 3, batch normalization uses the batch statistics again; step 4, the head learns faster than the backbone;
# 3. Section 3.3, is it the weights?: step 5, the same network from random weights; step 6, the final test.
# A word on honesty: the comparison with chapter 2 is a comparison of recipes, not of one change. The two networks differ in size (23.6 million parameters against 4.3 million), image size (128 pixels against 32) and number of epochs (10 against 100). It answers "which should a new project use?", not "why is one better?". Step 5 is the experiment that comes closest to "why".

# %% [markdown]
# ## SETUP
#
# The setup is that of the earlier chapters: Keras 3 on the PyTorch backend, `channels_first` images, the backend chosen before Keras is imported. Environment variables let the notebook run without editing it. They set the runs folder, the experiment prefix (`03`), the number of epochs (10), the numeric precision, compiled or eager training, and the sizes of a quick test run (a "smoke run" on a few images, used to check that the whole chapter runs; it must use its own runs folder).
# Two things are new. The numeric precision is bfloat16 for the backbone (the "mixed" policy of Keras: the weights stay in float32, the arithmetic of the convolutions is done in bfloat16), because a ResNet-50 on 128-pixel images is much bigger than anything so far. The resizing, the preprocessing and the head stay in float32. And the weights come from outside, so the experiment's definition cannot see them: their source is part of the model's name, and every experiment of the chapter has its own name.

# %%
#| label: ch3-setup
import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # keeps the compiler's current behaviour and silences its warning

import dataclasses
import gc
import math
import platform
import statistics
import warnings
from datetime import datetime
from pathlib import Path

import keras

keras.config.set_image_data_format("channels_first")

import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.transforms import v2

warnings.filterwarnings("ignore", message="Dynamo detected a call to a `functools.lru_cache`")  # harmless, printed at every compilation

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
    decide_keep,
    evaluate_experiment_runs,
    evaluate_final_model,
    evaluate_run,
    untrained_loss,
)
from cnn_tutorial.plotting import plot_experiment_comparison, plot_steps, plot_training_curves
from cnn_tutorial.training import LABEL_TYPES, ExperimentResult, run_experiment
from cnn_tutorial.transfer import (
    ImageNetPreprocessing,
    build_resnet50_classifier,
    two_speed_optimizer,
)


def numbers_from_environment(name, default):
    """A tuple of integers from an environment variable such as "32,64,96", else the default."""
    return tuple(int(part) for part in os.environ[name].split(",")) if name in os.environ else default


DEFAULT_RUNS_DIR = DATA_DIR / "runs"
RUNS_DIR = Path(os.environ.get("CNN_TUTORIAL_RUNS_DIR", DEFAULT_RUNS_DIR))
BOOK_DATA = Path(os.environ.get("CHAPTER3_BOOK_DATA_DIR", "book/data" if Path("book").exists() else "../book/data"))
PREFIX = os.environ.get("CHAPTER3_PREFIX", "03")
EPOCHS = int(os.environ.get("CHAPTER3_EPOCHS", 10))
LONG_EPOCHS = int(os.environ.get("CHAPTER3_LONG_EPOCHS", 100))  # the two long controls of step 5
SMALL_DATA_EPOCHS = int(os.environ.get("CHAPTER3_SMALL_DATA_EPOCHS", 30))
SMALL_DATA = os.environ.get("CHAPTER3_SMALL_DATA", "0") == "1"  # the optional experiment with 50 images per class
IMAGE_SIZE = int(os.environ.get("CHAPTER3_IMAGE_SIZE", 128))  # side of the upscaled image the backbone sees
PILOT_SIZES = numbers_from_environment("CHAPTER3_PILOT_SIZES", (32, 128, 224))
PRECISION = os.environ.get("CHAPTER3_PRECISION", "mixed_bfloat16")
JIT_COMPILE = os.environ.get("CHAPTER3_JIT", "1") == "1"  # compiled training: about 3 times faster per epoch here, 2 minutes more per run
SMOKE_IMAGES = numbers_from_environment("CHAPTER3_SMOKE_IMAGES", None)  # (train, validation, test) images of a smoke run
NUM_WORKERS = int(os.environ.get("CHAPTER3_WORKERS", 8))
SEEDS = numbers_from_environment("CHAPTER3_SEEDS", (0, 1, 2))
PILOT_SEED = 100  # used by no main experiment
REAL_SETTINGS = (EPOCHS == 10 and LONG_EPOCHS == 100 and IMAGE_SIZE == 128 and SMOKE_IMAGES is None
                 and PILOT_SIZES == (32, 128, 224) and SEEDS == (0, 1, 2))
assert REAL_SETTINGS or RUNS_DIR.resolve() != DEFAULT_RUNS_DIR.resolve(), (
    "a run with other settings than the chapter's must use its own runs folder (CNN_TUTORIAL_RUNS_DIR)")
assert REAL_SETTINGS or BOOK_DATA.resolve() != Path("book/data").resolve(), (
    "a run with other settings than the chapter's must not overwrite the book's results (CHAPTER3_BOOK_DATA_DIR)")
WARMUP_EPOCHS = 1 if EPOCHS > 1 else 0
WEIGHT_DECAY_SHRINK = 0.05  # S: the total shrink of the weights over the run; chapter 2's S = 10 would erase borrowed weights
LONG_CONTROL_SHRINK = 10  # S of the two long controls: chapter 2's value, tuned for networks trained from random weights
LABEL_SMOOTHING = 0.1
CUTOUT_SIDE = 16
BATCH_SIZE = 128
FROZEN_HEAD_RATE = 0.001  # the head of step 1 is new and random: the usual rate for a new layer with Adam
HEAD_SPEED_UP = 10  # step 4: the head learns this many times faster than the backbone
SCRATCH_RATES = (0.0003, 0.001, 0.003)  # candidates of step 5's own pilot

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, running on the CPU")
print("python", platform.python_version(), "| torch", torch.__version__, "| keras", keras.__version__,
      "| torchvision", torchvision.__version__)
print("keras backend:", keras.backend.backend(), "| image data format:", keras.config.image_data_format())
print("DATA_DIR:", DATA_DIR)
print("RUNS_DIR:", RUNS_DIR)
print(f"experiment prefix: {PREFIX} | epochs: {EPOCHS} (long controls {LONG_EPOCHS}) | warmup: {WARMUP_EPOCHS} | "
      f"image size: {IMAGE_SIZE} | precision: {PRECISION} | compiled training: {JIT_COMPILE} | seeds: {SEEDS}")
if not REAL_SETTINGS:
    print("NOT THE CHAPTER'S SETTINGS: a test run, results are not the chapter's")

# %% [markdown]
# ## DATA
#
# The data and the training pipeline are those of chapter 2: the same stratified split (45,000 training, 5,000 validation and 10,000 test images), the same channel statistics (used by chapter 2's network; this chapter's network applies ImageNet's own), both label sets, and the same augmentation, a random crop and flip, then TrivialAugment, then Cutout of 16. The loaders keep the images at 32 x 32 in [0, 1]: the model upscales them and applies the preprocessing the borrowed weights expect, so the same loaders serve every image size.
# Chapter 2's network is loaded from the cache in step 0, and a cache hit needs the very same data, so the full datasets are kept for it even in a smoke run.

# %%
#| label: ch3-data
cifar = load_cifar100()
train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, seed=0)
mean, std = compute_channel_mean_and_std(cifar.train_images[train_indices])

training_transform = v2.Compose([
    build_training_transform(standard_cifar_augmentation() + [v2.TrivialAugmentWide()]),
    Cutout(CUTOUT_SIDE, tuple(float(value) for value in mean)),
])


def build_all_datasets(indices, limits=None):
    """Train, validation and test datasets of both label sets, the training ones on the given training indices.

    `limits` (train, validation, test) keeps only the first images of each split, for a smoke run; None keeps them all.
    """
    data = {label_type: build_datasets(cifar, label_type, indices, validation_indices, training_transform)
            for label_type in LABEL_TYPES}
    for label_datasets in data.values():
        for split, count in zip(("train", "validation", "test"), limits or (None, None, None)):
            label_datasets[split].images = label_datasets[split].images[:count]
            label_datasets[split].labels = label_datasets[split].labels[:count]
    return data


reference_datasets = build_all_datasets(train_indices)  # the full data, for chapter 2's cached network
datasets = build_all_datasets(train_indices, SMOKE_IMAGES)
for label_type, label_datasets in datasets.items():
    sizes = {name: len(dataset) for name, dataset in label_datasets.items()}
    print(f"{label_type:>6}: {label_datasets['train'].num_classes} classes, images per split: {sizes}")


def steps_per_epoch_of(data):
    """Updates per epoch (the loader drops the last, incomplete batch)."""
    return len(data["fine"]["train"]) // BATCH_SIZE


print("updates per epoch:", steps_per_epoch_of(datasets), "| total updates per run:", EPOCHS * steps_per_epoch_of(datasets))

# %% [markdown]
# ## THE PLAN AND THE RULES
#
# The rules are those of chapters 0 to 2. Every experiment trains 3 seeds on both label sets, coarse (20 classes) and fine (100 classes). A change is used in the example if it is better than the noise (two pooled standard deviations) on at least one label set and worse on none. "Not used in this example" means that it did not improve the result here, not that the tool is bad. A pilot (one seed, fine labels only) picks the value of a knob; it is a rough choice, and the 3-seed experiment that follows decides.
# Four things are fixed here, before any result.
# 1. The recipe is chapter 2's, except where the borrowed weights force a change: Adam with a cosine schedule and 1 epoch of warmup (not 5: there are only 10 epochs), decoupled weight decay with one small total shrink of S = 0.05 for every 10-epoch run (chapter 2's S = 10 would shrink the weights to a fraction of 0.00005 of their size and erase what was borrowed), label smoothing 0.1, batch 128, the same augmentation. The number of epochs is 10.
# 2. The image size is 128 pixels for every main experiment (the final feature map is 4 x 4). Only step 1 has a pilot of the size (32, 128 and 224), a table and not a decision: 224 pixels is the size the weights were trained at, but every epoch would take about three times longer, and without compilation the network would not fit in the 16 GB of the graphics card (an estimate). With compiled training it probably would, so 224 pixels is a good next thing to try, not tested here.
# 3. Step 1 uses a learning rate of 0.001 for the new head. Step 2 has a pilot of one rate for the whole network (0.001, 0.0003, 0.0001, 0.00003), and steps 3 and 4 use its pick. Step 4 gives the head 10 times the backbone's rate.
# 4. The readings are fixed in advance. After step 5, if the pretrained network (step 4's chain) is used against the control, we say that the borrowed weights add accuracy within 10 epochs. If the control is worse than the pretrained network on neither label set and better on one, the borrowed weights did not help here. If the two are the same, the weights are not shown to help. The claim is limited to 10 epochs; the two long runs say what happens with 100.
# The chain is 1, 2, 3, 4: each step is compared with the last result that was used, and step 1 is the start of the chain. If step 3 is not used, step 4 builds on step 2.

# %% [markdown]
# ## THE RECIPE AND THE FACTORIES
#
# One experiment is a dictionary of settings: the image size, whether the weights are pretrained, the backbone's mode ("frozen", "inference" or "training", explained at step 1 and step 3), the learning rate and the head's speed-up. A step changes exactly one setting; `one_key_change` asserts it (a pilot-picked learning rate may come along with its step, which is declared). The model is built from the first three, the optimizer from the last two.
# The weight decay is set from the total shrink as in chapter 2, `wd = S / (sum of the learning rate over all updates)`, separately for the backbone and the head when their rates differ, so each part shrinks by the same exp(-S). The schedule is a linear warmup and a cosine decay to 0.

# %%
#| label: ch3-recipe
LOSS = keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)


def make_adam(peak_rate, epochs, steps_per_epoch, name, shrink=WEIGHT_DECAY_SHRINK):
    """Adam with a cosine schedule (a linear warmup first) and the weight decay of total shrink S."""
    total, warmup = epochs * steps_per_epoch, min(WARMUP_EPOCHS, epochs - 1) * steps_per_epoch
    sum_of_learning_rates = peak_rate * (warmup / 2 + (total - warmup) / 2)  # of the cosine schedule with warmup
    weight_decay = float(f"{shrink / sum_of_learning_rates:.3g}")
    if warmup:
        schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0, decay_steps=total - warmup, alpha=0.0, warmup_target=peak_rate, warmup_steps=warmup)
    else:
        schedule = keras.optimizers.schedules.CosineDecay(initial_learning_rate=peak_rate, decay_steps=total, alpha=0.0)
    return keras.optimizers.Adam(learning_rate=schedule, weight_decay=weight_decay, name=name)


def optimizer_builder(settings, epochs, steps_per_epoch, shrink=WEIGHT_DECAY_SHRINK):
    """The harness's `build_optimizer` factory: one Adam, or two (backbone and head) when the head is sped up."""
    def build():
        rate, speed_up = settings["learning_rate"], settings["head_speed_up"]
        if speed_up == 1:
            return make_adam(rate, epochs, steps_per_epoch, "adam", shrink)
        return two_speed_optimizer(make_adam(rate, epochs, steps_per_epoch, "backbone", shrink),
                                   make_adam(speed_up * rate, epochs, steps_per_epoch, "head", shrink))
    return build


def model_builder(settings):
    """The harness's `build_model` factory (number of classes in, fresh model out) for a configuration."""
    return lambda num_classes: build_resnet50_classifier(
        num_classes, settings["image_size"], settings["pretrained"], settings["backbone"], PRECISION)


def train_experiment(name, settings, data=None, epochs=EPOCHS, seeds=SEEDS, label_types=LABEL_TYPES, jit_compile=JIT_COMPILE,
                     shrink=WEIGHT_DECAY_SHRINK):
    """Run (or load from the cache) the experiment `name` with the chapter's fixed recipe: the seeds, the label sets."""
    data = datasets if data is None else data
    result = run_experiment(
        experiment_name=name,
        build_model=model_builder(settings),
        build_optimizer=optimizer_builder(settings, epochs, steps_per_epoch_of(data), shrink),
        loss=LOSS,
        build_callbacks=lambda: [],
        datasets_by_label_type=data,
        epochs=epochs,
        seeds=seeds,
        batch_size=BATCH_SIZE,
        runs_dir=RUNS_DIR,
        num_workers=NUM_WORKERS,
        verbose=0,  # one log line per epoch would add thousands of lines; the table and figure say it all
        label_types=label_types,
        jit_compile=jit_compile,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return result


def one_key_change(old_settings, new_settings, tuned=()):
    """The entry that differs between two configurations, not counting the `tuned` ones; asserts that exactly one does."""
    assert old_settings.keys() == new_settings.keys()
    differing = {key: value for key, value in new_settings.items() if old_settings[key] != value and key not in tuned}
    assert len(differing) == 1, f"a step changes exactly one entry of the configuration, got {differing}"
    return differing


# %% [markdown]
# ## THE NETWORK
#
# The model, from the package (`cnn_tutorial/transfer.py`): the 32 x 32 image in [0, 1] is resized to the working size (bilinear, float32), converted to what the ResNet-50 weights expect (BGR order, pixels 0-255, the ImageNet channel means subtracted; Keras calls it the "caffe" mode), passed through the ResNet-50 without its top, averaged over the final feature map (global average pooling) and sent to one Dense softmax layer, the head. The backbone has 23,587,712 parameters and 53 batch normalization layers; the head has 2,048 x K + K for K classes.
# Three modes of the backbone are tested:
# - `frozen`: the backbone does not train; its batch normalization uses the statistics stored in the weights (it is in inference mode);
# - `inference`: the backbone trains, but batch normalization still uses the stored statistics, fixed. Gamma and beta, the scale and shift that batch normalization learns, still train. This is `backbone(x, training=False)` in Keras;
# - `training`: the backbone trains and batch normalization uses, and updates, the statistics of each batch, as in every network of the earlier chapters.
# The check below prints the parameters of each mode and asserts the two facts the chapter depends on: the preprocessing equals Keras's own, and a frozen backbone leaves only the head trainable.

# %%
#| label: ch3-network
def parameters_of(settings, num_classes=100):
    """(trainable, not trainable) parameters of the model of a configuration."""
    keras.backend.clear_session()
    model = model_builder(settings)(num_classes)
    trainable = sum(int(np.prod(variable.shape)) for variable in model.trainable_variables)
    return trainable, model.count_params() - trainable


sample = np.random.default_rng(0).random((4, 3, 32, 32), dtype=np.float32)
expected = keras.applications.resnet.preprocess_input(sample * 255.0, data_format="channels_first")
assert np.allclose(keras.ops.convert_to_numpy(ImageNetPreprocessing()(sample)), expected, atol=1e-3), "preprocessing differs from Keras's"
rows = {}
for backbone_mode in ("frozen", "inference", "training"):
    settings = {"image_size": IMAGE_SIZE, "pretrained": True, "backbone": backbone_mode}
    trainable, frozen = parameters_of(settings)
    rows[backbone_mode] = {"trainable, 100 classes": trainable, "not trainable": frozen,
                           "trainable, 20 classes": parameters_of(settings, 20)[0]}
print(pd.DataFrame(rows).T.to_string())
assert rows["frozen"]["trainable, 100 classes"] == 2048 * 100 + 100, "a frozen backbone leaves only the head trainable"
assert rows["frozen"]["trainable, 100 classes"] + rows["frozen"]["not trainable"] == (
    rows["training"]["trainable, 100 classes"] + rows["training"]["not trainable"]), "the three modes are one network"
print("the preprocessing equals keras.applications.resnet.preprocess_input; precision of the backbone:", PRECISION)

# %% [markdown]
# ## STEP 0: THE REFERENCE, CHAPTER 2'S FINAL NETWORK
#
# Chapter 2's final network is loaded, not trained again: the residual network of 3 blocks per stage and base width 64 (4,314,660 parameters with fine labels), trained from random weights on 32-pixel images for 100 epochs, compiled. Its definition is rebuilt exactly (the code below is chapter 2's, copied, with chapter 2's recipe) and `run_experiment` finds the cached runs; the harness raises an error if the definition differs in any detail, so a cache hit proves it is the same experiment. This cell reads the real runs folder whatever `CNN_TUTORIAL_RUNS_DIR` says, and refuses to train: if the cached runs are missing, it stops.
# It is a reference, not a step. The two networks differ in size, image size and epochs, so a comparison with it says which to use, not why.

# %%
#| label: ch3-reference
class DownsampleShortcut(keras.layers.Layer):
    """Chapter 2's shortcut of a block that halves the size and doubles the width (option A): every second pixel, zero channels added."""

    def call(self, x):
        x = x[:, :, 1::2, 1::2]
        return keras.ops.concatenate([x, keras.ops.zeros_like(x)], axis=1)


def convolution(x, width, stride=1):
    return keras.layers.Conv2D(width, 3, strides=stride, padding="same", use_bias=False)(x)


def batch_norm(x):
    return keras.layers.BatchNormalization(axis=1)(x)


def relu(x):
    return keras.layers.ReLU()(x)


def build_block(x, width, stride):
    """Chapter 2's post-activation residual block of two 3x3 convolutions with an option A shortcut."""
    y = relu(batch_norm(convolution(x, width, stride)))
    y = batch_norm(convolution(y, width))
    return relu(keras.layers.Add()([y, x if stride == 1 else DownsampleShortcut()(x)]))


def build_reference_model(num_classes, blocks=3, base_width=64):
    """Chapter 2's final network: the CIFAR ResNet layout, 3 stages of `blocks` blocks (widths w, 2w, 4w)."""
    inputs = keras.Input((3, 32, 32))
    x = build_normalization_layer(mean, std)(inputs)
    x = relu(batch_norm(convolution(x, base_width)))
    for stage, width in enumerate((base_width, 2 * base_width, 4 * base_width)):
        for block in range(blocks):
            x = build_block(x, width, 2 if stage > 0 and block == 0 else 1)
    x = keras.layers.GlobalAveragePooling2D()(x)
    return keras.Model(inputs, keras.layers.Dense(num_classes, activation="softmax")(x))


def reference_optimizer():
    """Chapter 2's recipe: Adam, peak rate 0.002, 5 warmup epochs, cosine decay over 100 epochs, S = 10 (weight decay 0.285)."""
    steps = 100 * (len(train_indices) // BATCH_SIZE)
    total, warmup = steps, 5 * (len(train_indices) // BATCH_SIZE)
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0, decay_steps=total - warmup, alpha=0.0, warmup_target=0.002, warmup_steps=warmup)
    weight_decay = float(f"{10 / (0.002 * (warmup / 2 + (total - warmup) / 2)):.3g}")
    return keras.optimizers.Adam(learning_rate=schedule, weight_decay=weight_decay)


REFERENCE_NAME = "02_size"  # chapter 2's final experiment
reference_files = [DEFAULT_RUNS_DIR / REFERENCE_NAME / label_type / f"seed_{seed}" / "result.json"
                   for label_type in LABEL_TYPES for seed in (0, 1, 2)]
missing = [str(path) for path in reference_files if not path.exists()]
assert not missing, f"chapter 2's cached runs are missing, this chapter does not train them: {missing}"
reference_result = run_experiment(
    experiment_name=REFERENCE_NAME, build_model=build_reference_model, build_optimizer=reference_optimizer, loss=LOSS,
    build_callbacks=lambda: [], datasets_by_label_type=reference_datasets, epochs=100, seeds=(0, 1, 2),
    batch_size=BATCH_SIZE, runs_dir=DEFAULT_RUNS_DIR, num_workers=8, verbose=0, jit_compile=True)  # a mismatch raises an error
print(f"{REFERENCE_NAME}: loaded from the cache, {reference_result.runs[0].parameter_count:,} parameters (fine), "
      f"validation (mean of 3 seeds, no TTA): coarse {100 * reference_result.mean_validation_accuracy('coarse'):.1f}%, "
      f"fine {100 * reference_result.mean_validation_accuracy('fine'):.1f}%")

# %% [markdown]
# ## THE BOOKKEEPING
#
# Helpers, as in chapter 2. `run_step` changes one setting, trains the 6 runs, draws the curves with the last used result as a dashed grey line, applies the rule and updates the chain. `pilot` is the rough tuning of one knob (one seed, fine labels only). The evaluation guard of chapter 2 checks, before any evaluation of saved runs, that the first fine run of an experiment, evaluated again eagerly with its own builder, scores what it saved. Two experiments with the same shapes would load each other's weights silently, so each experiment keeps its own builder.

# %%
#| label: ch3-harness
# ResNet-50 at 128 pixels does not fit in memory with the package's 1000 images per prediction batch
cnn_tutorial.evaluation.PREDICTION_BATCH_SIZE = BATCH_SIZE

experiments = []  # one dict per experiment of the chain: name, part, change, result, settings, builder, used, verdict
PILOT_LOG = []  # one record per pilot run, for the book's CSV
PILOT_PICKS = {}
COMPARISON_LOG = []  # one record per comparison, for the book's CSV


def parameter_count(result, label_type="fine"):
    """All parameters of an experiment's model (all seeds share one architecture)."""
    return result.runs_for(label_type)[0].parameter_count


def mean_and_std_percent(accuracies):
    """'mean ± sample std' of accuracies, in percent."""
    return f"{100 * np.mean(accuracies):.1f} ± {100 * np.std(accuracies, ddof=1):.1f}"


def seconds_of_a_run(result):
    """Median wall-clock seconds from one run of the experiment to the next (fine labels), or None for a single run."""
    finished = sorted(datetime.fromisoformat(run.date) for run in result.runs_for("fine"))
    gaps = [(later - earlier).total_seconds() for earlier, later in zip(finished, finished[1:])]
    return statistics.median(gaps) if gaps else None


def speed_note(result):
    """'x s/epoch, y s per run' of an experiment."""
    seconds_per_epoch = np.mean([run.median_seconds_per_epoch for run in result.runs])
    per_run = seconds_of_a_run(result)
    return f"{seconds_per_epoch:.2f} s/epoch" + ("" if per_run is None else f", {per_run:.0f} s per run")


def guard(result, build_model, validation_dataset):
    """Assert that the saved first fine run of an experiment, re-evaluated eagerly with its builder, scores what it saved."""
    run = result.runs_for("fine")[0]
    accuracy = evaluate_run(run.experiment_name, "fine", run.seed, build_model, validation_dataset,
                            DEFAULT_RUNS_DIR if run.experiment_name == REFERENCE_NAME else RUNS_DIR)
    # a wrong factory scores near chance; a few images may flip, more of them in 16-bit arithmetic with another batch size
    tolerance = max(2e-3 if PRECISION == "float32" else 5e-3, 2 / len(validation_dataset))
    assert abs(accuracy - run.validation_accuracy) < tolerance, (
        f"{run.experiment_name}: re-evaluated {accuracy:.4f}, saved {run.validation_accuracy:.4f}: wrong factory?")
    print(f"guard {run.experiment_name}: re-evaluated {100 * accuracy:.2f}%, saved {100 * run.validation_accuracy:.2f}% "
          f"(difference {100 * (accuracy - run.validation_accuracy):+.2f} points)")


def pilot(name, key, values, base_settings, label):
    """Rough tuning of one entry: one seed (100), fine labels only. Returns the best value (no tie-break: noise is larger than any window)."""
    scores = {}
    for value in values:
        result = train_experiment(f"{PREFIX}_{name}_pilot_{value}", {**base_settings, key: value},
                                  seeds=(PILOT_SEED,), label_types=("fine",))
        scores[value] = result.mean_validation_accuracy("fine")
        run = result.runs[0]
        PILOT_LOG.append({"tool": name, "candidate": str(value), "fine_validation": scores[value],
                          "parameters": run.parameter_count, "seconds_per_epoch": run.median_seconds_per_epoch})
        print(f"pilot {name} = {value}: fine validation {100 * scores[value]:.1f}% | {run.parameter_count:,} parameters, "
              f"{run.median_seconds_per_epoch:.2f} s/epoch")
    best = max(scores, key=scores.get)
    print(f"picked {label}: {best} (one seed, fine labels: a rough choice, not a decision)")
    PILOT_PICKS[name] = str(best)
    for record in PILOT_LOG:
        if record["tool"] == name:
            record["picked"] = record["candidate"] == str(best)
    return best


current_settings = None  # the chain: the last used configuration and its result
chain_result = None


def run_step(name, change, tuned=(), part=None):
    """Change ONE setting of the chain's current configuration (plus the `tuned` ones), run it, draw it, apply the rule."""
    global current_settings, chain_result
    new_settings = {**current_settings, **change}
    assert set(one_key_change(current_settings, new_settings, tuned)) <= set(change)
    print(f"{name}: change {change}")
    result = train_experiment(f"{PREFIX}_{name}", new_settings)
    print(f"parameters (fine): {parameter_count(result):,} | {speed_note(result)}")
    plot_training_curves(result, reference=chain_result)
    decision = decide_keep(result, chain_result)
    print(decision.reason.replace("→ keep", "→ used in this example").replace("→ drop", "→ not used in this example"))
    print("USED" if decision.keep else "NOT USED IN THIS EXAMPLE (the next step builds on the unchanged chain)")
    experiments.append({"name": name, "part": part, "change": change, "result": result, "settings": new_settings,
                        "build_model": model_builder(new_settings), "kept": decision.keep,
                        "verdict": "used" if decision.keep else "not used", "decision": decision,
                        "reference_name": chain_result.experiment_name})
    if decision.keep:
        current_settings, chain_result = new_settings, result


# %% [markdown]
# # SECTION 3.1: BORROWED WEIGHTS
#
# ## STEP 1: A NEW HEAD ON THE FROZEN RESNET-50
#
# The cheapest use of borrowed weights: keep all of them fixed and train only a new last layer. The backbone turns an image into 2,048 numbers (its features), and the head learns which combination of them means which CIFAR-100 class. Nothing else changes, so the experiment is a test of the question "are ImageNet's features good for CIFAR-100?".
# The backbone is frozen and its batch normalization uses the stored statistics (inference mode). The head is new, and starts from random weights. That is why the head goes first and the rest of the network stays frozen: a random head gives large, meaningless gradients, and if they flowed into the backbone, the first updates would damage the borrowed weights before the head had learned anything. Training the head alone first is the usual protocol, and the unfreezing of step 2 comes after it. The learning rate of this step is 0.001, a usual rate for a new layer.
# Before training, the starting loss: a head with random weights on 100 classes should start not far from ln(100) = 4.61; it can start above it, because the random head's first predictions are not exactly uniform.

# %%
#| label: ch3-starting-loss
step1_settings = {"image_size": IMAGE_SIZE, "pretrained": True, "backbone": "frozen",
                  "learning_rate": FROZEN_HEAD_RATE, "head_speed_up": 1}
for label_type, label_datasets in datasets.items():
    dataset = label_datasets["validation"]
    print(f"{label_type:>6}: ln({dataset.num_classes}) = {math.log(dataset.num_classes):.2f} | loss of the untrained model: "
          f"{untrained_loss(model_builder(step1_settings), dataset, LOSS, seed=0):.2f}")

# %% [markdown]
# ### Pilot: the image size
#
# The weights were trained on 224-pixel photographs. CIFAR images are 32 pixels, and the backbone downsamples by 32: at 32 pixels the last feature map is a single pixel. The pilot trains the frozen head at three sizes (one seed, fine labels). It is a table, not a decision: the main size is 128 pixels (a 4 x 4 final map), a compromise between accuracy and time that was fixed before the run (see the plan). The pilot says how much accuracy the size costs or gains, for the frozen network.

# %%
#| label: ch3-size-pilot
for size in PILOT_SIZES:
    result = train_experiment(f"{PREFIX}_size_pilot_{size}", {**step1_settings, "image_size": size},
                              seeds=(PILOT_SEED,), label_types=("fine",))
    run = result.runs[0]
    PILOT_LOG.append({"tool": "image_size", "candidate": str(size), "fine_validation": run.validation_accuracy,
                      "parameters": run.parameter_count, "seconds_per_epoch": run.median_seconds_per_epoch,
                      "picked": size == IMAGE_SIZE})
    print(f"pilot image size {size}: fine validation {100 * run.validation_accuracy:.1f}% | {run.median_seconds_per_epoch:.2f} s/epoch "
          f"(the main size is {IMAGE_SIZE}, fixed in advance)")

# %% [markdown]
# Going from 32 to 128 pixels more than doubles the accuracy of the frozen head (32.1% to 68.8%), with the same photographs and no new information in them: the borrowed filters expect objects at the scale they were trained on. Going on to 224 adds another 3.6 points (72.3%) and makes an epoch 2.4 times longer (8.3 s against 3.4 s).

# %%
#| label: ch3-step-frozen-head
frozen_result = train_experiment(f"{PREFIX}_frozen_head", step1_settings)
print(f"frozen_head: {parameter_count(frozen_result):,} parameters (fine), of which {2048 * 100 + 100:,} train | {speed_note(frozen_result)}")
plot_training_curves(frozen_result, reference=reference_result)
guard(frozen_result, model_builder(step1_settings), datasets["fine"]["validation"])
experiments.append({"name": "frozen_head", "part": "3.1", "change": "-", "result": frozen_result, "settings": step1_settings,
                    "build_model": model_builder(step1_settings), "kept": True, "verdict": "start",
                    "reference_name": reference_result.experiment_name})
current_settings, chain_result = step1_settings, frozen_result
information = decide_keep(frozen_result, reference_result)
print("for information, against chapter 2's network (a comparison of recipes, not of one change):",
      information.reason.replace("→ keep", "").replace("→ drop", ""))
COMPARISON_LOG.append({"id": "S1", "question": "Does a new head on the frozen ResNet-50 reach chapter 2's network?",
                       "change": "chapter 2 final -> step 1 (information only)", "new": frozen_result, "reference": reference_result,
                       "decision": information, "kept": None})

# %% [markdown]
# The frozen head reaches 77.1% (coarse) and 69.1% (fine), about 10 points below chapter 2's network on both label sets. ImageNet's features separate the CIFAR-100 classes well for a layer that trains in half a minute, but not as well as features learned on CIFAR-100 itself.
# The training accuracy (54% and 46%) is below the validation accuracy because it is measured on augmented images, so this gap says nothing about overfitting. The curves flatten at the end because the learning rate decays to zero; whether a longer training of the head alone would add more was not tested.
# Step 1 is the start of the chain: the frozen backbone with a new head. It stays as the reference of step 2.

# %% [markdown]
# # SECTION 3.2: FINE-TUNING
#
# ## STEP 2: UNFREEZE THE BACKBONE
#
# The step that gives the chapter its name. Every layer now trains, the backbone from the borrowed weights, the head from step 1's recipe, together. The batch normalization layers still use the statistics stored in the weights: the backbone is called with `training=False`, which fixes the statistics but leaves gamma and beta trainable.
# The rate matters more now: a rate that is good for a new head is too large for weights that are already good, and the first updates can undo what was learned on 1.28 million photographs. The pilot compares four rates for the whole network, one seed, fine labels, and its pick is used from here on. The rate comes with the step, as in chapter 1.5's steps.

# %%
#| label: ch3-pilot-learning-rate
unfrozen_settings = {**current_settings, "backbone": "inference"}
picked_rate = pilot("learning_rate", "learning_rate", (0.001, 0.0003, 0.0001, 0.00003), unfrozen_settings, "the rate of steps 2 to 4")

# %% [markdown]
# The four rates draw a smooth curve with its top inside the range: 68.5% at 0.001, 80.0% at 0.0003, 80.2% at 0.0001 and 77.1% at 0.00003. The pick is 0.0001, but one seed cannot separate it from 0.0003. The clear message is at the high end: 0.001, a usual rate for a new layer, loses more than 11 points when it is applied to the whole borrowed network.

# %%
#| label: ch3-step-unfreeze
run_step("unfrozen", {"backbone": "inference", "learning_rate": picked_rate}, tuned=("learning_rate",), part="3.2")

# %% [markdown]
# Fine-tuning every layer adds 11.7 points on the coarse labels (threshold 0.5) and 11.5 on the fine ones (threshold 1.2): 88.8% and 80.7%. The network that trains has grown from 204,900 to 23.7 million parameters, and an epoch takes 10.1 s instead of 3.5 s. After 10 epochs it is already above chapter 2's network, which trained for 100.
# **In this example.** Fine-tuning the whole network is used: it is the largest gain of the chapter.

# %% [markdown]
# ## STEP 3: LET BATCH NORMALIZATION USE THE BATCH STATISTICS
#
# Until now the backbone's batch normalization layers used the means and variances they stored from ImageNet. Those statistics describe ImageNet photographs. CIFAR images, upscaled from 32 pixels, are blurrier and have different colours, so the stored statistics may not fit them. This step changes one argument (the backbone is called without `training=False`): batch normalization uses, and updates, the statistics of each batch, as in every network of the earlier chapters.
# There is a trade-off. Batch statistics fit the new data, but they are noisy in a batch of 128 and they shift the activations the borrowed weights were trained on. Which effect is larger is an empirical question.

# %%
#| label: ch3-step-batch-norm
run_step("batch_norm_training", {"backbone": "training", "learning_rate": picked_rate}, tuned=("learning_rate",), part="3.2")

# %% [markdown]
# The two versions are the same within the noise: +0.2 points on both label sets (thresholds 0.5 and 0.7). Each epoch takes 14% longer (11.5 s against 10.1 s).
# **In this example.** Batch statistics are not used: they gave no measurable gain here, so the chain keeps the stored statistics. They remain an option to test in a new project, above all when its images look less like ImageNet's; with small batches the stored statistics are the safer choice, because the statistics of a few images are noisy.

# %% [markdown]
# ## STEP 4: THE HEAD LEARNS FASTER THAN THE BACKBONE
#
# The head is new and random, the backbone is good: they do not need the same rate. A common rule (discriminative learning rates) trains the new layers faster than the borrowed ones. Here the head gets 10 times the backbone's rate, with `keras.optimizers.MultiOptimizer`: the backbone is the default optimizer and the layer named `head` is mapped to the second one (a test in `tests/test_transfer.py` checks that the two move at different rates and that both schedules advance). The weight decay of each part has the same total shrink.
# The step changes one thing: the head's speed-up goes from 1 to 10.

# %%
#| label: ch3-step-two-speeds
run_step("two_speeds", {"head_speed_up": HEAD_SPEED_UP}, part="3.2")

# %% [markdown]
# The faster head adds 0.7 points on the coarse labels (threshold 0.5) and 1.5 on the fine ones (threshold 0.6): 89.5% and 82.1%. The curves show where it helps first: after one epoch the fine accuracy is about 60%, against 51% with a single rate. A rate small enough for the backbone is slow for a layer that starts from random weights, and 10 epochs leave little time to recover.
# **In this example.** The faster head is used.

# %% [markdown]
# # SECTION 3.3: IS IT THE WEIGHTS?
#
# ## STEP 5: THE CONTROL, THE SAME NETWORK FROM RANDOM WEIGHTS
#
# The chain gave a number, and the number could come from three places: the borrowed weights, the ResNet-50 architecture, or the bigger images. The control trains the same ResNet-50 at the same image size, from random weights, for the same 10 epochs, with batch normalization in training mode (a random network has no statistics worth keeping). The cell below prints every setting that differs from the chain's final network. It has its own learning rate, because the best rate for borrowed weights need not be the best for random ones; a pilot of three rates picks it. The weight decay is the chain's, S = 0.05, not tuned for the control. The claim is limited to what was tested: within 10 epochs. The two long controls below train it for 100.

# %%
#| label: ch3-pilot-scratch
scratch_settings = {**current_settings, "pretrained": False, "backbone": "training", "head_speed_up": 1}
print("the control differs from the chain's final network in:",
      {key: (current_settings[key], value) for key, value in scratch_settings.items() if current_settings[key] != value})
scratch_rate = pilot("scratch_learning_rate", "learning_rate", SCRATCH_RATES, scratch_settings, "the rate of the control")
scratch_settings["learning_rate"] = scratch_rate

# %%
#| label: ch3-step-scratch
scratch_result = train_experiment(f"{PREFIX}_scratch", scratch_settings)
print(f"scratch: {parameter_count(scratch_result):,} parameters (fine) | {speed_note(scratch_result)}")
plot_training_curves(scratch_result, reference=chain_result)
control_decision = decide_keep(chain_result, scratch_result)  # the chain's final network against the control
verdicts = {label_type: comparison.verdict for label_type, comparison in control_decision.comparisons.items()}
print(control_decision.reason.replace("→ keep", "").replace("→ drop", ""))
if control_decision.keep:
    control_reading = "the borrowed weights add accuracy within 10 epochs"
elif "worse" in verdicts.values():
    control_reading = "the control is better: the borrowed weights did not help here"
else:
    control_reading = "the borrowed weights are not shown to help within 10 epochs"
print("READING (fixed in advance):", control_reading)
COMPARISON_LOG.append({"id": "C", "question": "Do the borrowed weights add accuracy, with the same network, size and epochs?",
                       "change": "scratch -> chain's final network (random weights replaced by ImageNet's)",
                       "new": chain_result, "reference": scratch_result, "decision": control_decision,
                       "kept": control_decision.keep})
experiments.append({"name": "scratch", "part": "3.3", "change": "pretrained False", "result": scratch_result,
                    "settings": scratch_settings, "build_model": model_builder(scratch_settings), "kept": False,
                    "verdict": "control", "reference_name": chain_result.experiment_name})

# %% [markdown]
# With the same architecture, image size and number of epochs, the control reaches 46.3% (coarse) and 35.5% (fine), against 89.5% and 82.1% with the borrowed weights. The gap is 43 and 47 points, far beyond the noise. The control starts lower (4% against 60% on the fine labels after one epoch) and is still climbing when the training ends. An epoch costs about the same (11.5 s against 10.5 s).
# One caution: the pilot picked the lowest of its three rates (0.0003), so a still lower rate could suit the control better. It would have to recover more than 40 points to change the reading.
# The control is not a step of the chain. Its reading is the one fixed in advance: the borrowed weights add accuracy within 10 epochs. The claim stops there; what happens with more epochs is the next question.

# %% [markdown]
# ### Two long controls: do the weights add accuracy, or only save time?
#
# A network from random weights may only be slower, not worse. So the control is trained for 100 epochs, once per label set (one seed, an illustration outside the rule: with one run there is no noise estimate). It uses chapter 2's weight decay strength, a total shrink of S = 10, tuned there for 100 epochs from random weights; the gentle S = 0.05 that protects borrowed weights would leave this network with too little regularization. Its learning rate is the pick of the 10-epoch pilot, not tuned again for 100 epochs. If it catches up with the pretrained network's 10 epochs, the borrowed weights only saved time; if it stays below, they added accuracy. Nothing is decided by this experiment.

# %%
#| label: ch3-long-control
long_result = train_experiment(f"{PREFIX}_scratch_long_S{LONG_CONTROL_SHRINK}", scratch_settings, epochs=LONG_EPOCHS, seeds=(0,),
                               shrink=LONG_CONTROL_SHRINK)
LONG_ROWS = []
for label_type in LABEL_TYPES:
    long_run = long_result.runs_for(label_type)[0]
    pretrained_10 = chain_result.mean_validation_accuracy(label_type)
    scratch_10 = scratch_result.mean_validation_accuracy(label_type)
    LONG_ROWS.append({"label_set": label_type, "pretrained_epochs": EPOCHS, "pretrained_validation": 100 * pretrained_10,
                      "scratch_epochs": EPOCHS, "scratch_validation": 100 * scratch_10,
                      "scratch_long_epochs": long_run.epochs_run, "scratch_long_validation": 100 * long_run.validation_accuracy,
                      "scratch_long_seconds_per_epoch": long_run.median_seconds_per_epoch})
    print(f"{label_type:>6}: pretrained {EPOCHS} epochs {100 * pretrained_10:.1f}% | scratch {EPOCHS} epochs {100 * scratch_10:.1f}% | "
          f"scratch {long_run.epochs_run} epochs (one seed) {100 * long_run.validation_accuracy:.1f}%")
figure = plot_experiment_comparison([chain_result, scratch_result, long_result], metric="val_accuracy")

# %% [markdown]
# Ten times more epochs do not close the gap. The control ends at 84.3% (coarse) and 76.0% (fine), still 5.1 and 6.1 points below the pretrained network's 10 epochs, and it never reaches them at any point of its training. In this example the borrowed weights did more than save time.
# How much more is uncertain. This is one seed, with a learning rate picked for 10 epochs, and the validation accuracy swings widely until the rate has decayed. Chapter 2's much smaller network, whose recipe was tuned, reached 86.7% and 79.0% from random weights, so a better recipe would probably lift this control too.

# %% [markdown]
# # STEP 6: THE FINAL TEST
#
# The chain's final network (the last used configuration, after steps 1 to 4) against chapter 2's final network, the best network trained from random weights in this tutorial. Both are predicted with the mirror trick (flip TTA, kept in chapter 1.5 and not judged again), and the rule decides, with the readings fixed before the run (the same as chapter 2's final comparison): if the pretrained network is used against chapter 2's (none worse, one better), we say that it beats the best network trained from scratch; if it is the same on both label sets or mixed with none worse, it is not shown to beat it; if it is worse on one, the network from scratch is still better. The two differ in many things at once (see the introduction), so this says which to use, not why.
# Then the test set is touched, once, for these two networks: the table of the whole book follows.

# %%
#| label: ch3-final-vs-chapter2
final = next(experiment for experiment in reversed(experiments) if experiment["result"] is chain_result)
final_settings, final_result, final_build_model = final["settings"], final["result"], final["build_model"]
assert final_settings == current_settings
print("final experiment:", final_result.experiment_name, "| configuration:", final_settings)
guard(final_result, final_build_model, datasets["fine"]["validation"])
guard(reference_result, build_reference_model, reference_datasets["fine"]["validation"])


def result_with_tta(result, build_model, data):
    """The experiment with each run's validation accuracy replaced by the one with the flip test-time augmentation."""
    runs = []
    for label_type in LABEL_TYPES:
        accuracies = evaluate_experiment_runs(result, label_type, build_model, data[label_type]["validation"],
                                              DEFAULT_RUNS_DIR if result is reference_result else RUNS_DIR, flip_test_time=True)
        runs += [dataclasses.replace(run, validation_accuracy=accuracy)
                 for run, accuracy in zip(result.runs_for(label_type), accuracies)]
    return ExperimentResult(f"{result.experiment_name} + TTA", tuple(runs))


final_tta = result_with_tta(final_result, final_build_model, datasets)
reference_tta = result_with_tta(reference_result, build_reference_model, reference_datasets)
final_decision = decide_keep(final_tta, reference_tta)
print("with TTA (the comparison):")
for label_type in LABEL_TYPES:
    print(f"  {label_type}: chapter 3 final {mean_and_std_percent([r.validation_accuracy for r in final_tta.runs_for(label_type)])}"
          f" | chapter 2 final {mean_and_std_percent([r.validation_accuracy for r in reference_tta.runs_for(label_type)])}")
print(final_decision.reason.replace("→ keep", "→ used in this example").replace("→ drop", "→ not used in this example"))
verdicts = {label_type: comparison.verdict for label_type, comparison in final_decision.comparisons.items()}
if final_decision.keep:
    final_reading = "the pretrained network beats the best network trained from scratch"
elif "worse" in verdicts.values():
    final_reading = "the best network trained from scratch is still better"
else:
    final_reading = "not shown to beat the best network trained from scratch"
print("READING (fixed in advance):", final_reading)
COMPARISON_LOG.append({"id": "F", "question": "Does the pretrained network beat chapter 2's best network (both with TTA)?",
                       "change": "chapter 2 final -> chapter 3 final", "new": final_tta, "reference": reference_tta,
                       "decision": final_decision, "kept": final_decision.keep})

# %% [markdown]
# With the mirror trick on both sides, the pretrained network reaches 90.1% (coarse) and 82.7% (fine) on the validation set, against 87.5% and 79.7% for chapter 2's network: +2.6 and +3.0 points, beyond the thresholds of 0.6 and 0.3. The reading fixed in advance applies: it beats the best network trained from scratch in this tutorial. This compares two complete recipes, with different networks, image sizes and numbers of epochs, so it says which one to use and not which difference made it better.

# %%
#| label: ch3-final-test
test_scores = evaluate_final_model(  # the one touch of the test set, for the two final networks
    final_result, final_build_model, datasets, cifar.coarse_label_of_fine_label, RUNS_DIR, flip_test_time=True, with_ensemble=True)
reference_test_scores = evaluate_final_model(
    reference_result, build_reference_model, reference_datasets, cifar.coarse_label_of_fine_label, DEFAULT_RUNS_DIR,
    flip_test_time=True, with_ensemble=True)
FINAL_ROWS = []
for model, scores, validation_result in (("chapter 3 final", test_scores, final_tta), ("chapter 2 final", reference_test_scores, reference_tta)):
    for label_type in LABEL_TYPES:
        validation = [run.validation_accuracy for run in validation_result.runs_for(label_type)]
        FINAL_ROWS.append({"model": model, "label_set": label_type, "tta": True, "validation_mean": 100 * np.mean(validation),
                           "validation_std": 100 * np.std(validation, ddof=1), "test_mean": 100 * np.mean(scores[label_type]),
                           "test_std": 100 * np.std(scores[label_type], ddof=1)})
        FINAL_ROWS.append({"model": model, "label_set": f"{label_type}_ensemble", "tta": True, "validation_mean": None,
                           "validation_std": None, "test_mean": 100 * scores[f"{label_type}_ensemble"], "test_std": None})
    FINAL_ROWS.append({"model": model, "label_set": "fine_as_coarse", "tta": True, "validation_mean": None, "validation_std": None,
                       "test_mean": 100 * np.mean(scores["fine_as_coarse"]), "test_std": 100 * np.std(scores["fine_as_coarse"], ddof=1)})
print(pd.DataFrame(FINAL_ROWS).round(2).to_string(index=False))

# %% [markdown]
# On the test set the pretrained network scores 89.7% (coarse) and 82.3% (fine), against 87.4% and 79.9% for chapter 2's: +2.2 and +2.4 points. Averaging the predictions of the three seeds gives 90.2% and 83.0%, as an extra. The pretrained network's test accuracy is about 0.5 points below its validation accuracy, a small and expected drop: the validation set was used to make the choices, the test set was not.

# %% [markdown]
# ## THE TABLE OF THE WHOLE BOOK
#
# Every final network of the tutorial in one table: chapter 1 and chapter 1.5 are quoted from their chapters (no test is run again), chapters 2 and 3 are computed above. The training time is the seconds per epoch of the final network times its epochs, without the compilation (per run, on the RTX 5080 for chapters 1.5, 2 and 3).

# %%
#| label: ch3-tutorial-table
def percent_mean(accuracies):
    return round(100 * float(np.mean(accuracies)), 1)


def seconds_per_epoch(result):
    return round(float(np.mean([run.median_seconds_per_epoch for run in result.runs])), 2)


chain_parameters = parameter_count(final_result)
TUTORIAL_ROWS = [  # quoted: chapters 1 and 1.5 (parameters, image size, epochs, seconds per epoch, test with TTA for 1.5)
    {"network": "chapter 1 final (no TTA)", "parameters": 316_420, "image_size": 32, "epochs": 40, "seconds_per_epoch": 1.64,
     "test_coarse": 66.9, "test_fine": 54.5, "ensemble_test_coarse": None, "ensemble_test_fine": None},
    {"network": "chapter 1.5 final (TTA)", "parameters": 4_769_700, "image_size": 32, "epochs": 100, "seconds_per_epoch": 3.96,
     "test_coarse": 84.9, "test_fine": 75.4, "ensemble_test_coarse": 86.2, "ensemble_test_fine": 77.1},
    {"network": "chapter 2 final (TTA)", "parameters": parameter_count(reference_result), "image_size": 32, "epochs": 100,
     "seconds_per_epoch": seconds_per_epoch(reference_result),
     "test_coarse": percent_mean(reference_test_scores["coarse"]), "test_fine": percent_mean(reference_test_scores["fine"]),
     "ensemble_test_coarse": round(100 * reference_test_scores["coarse_ensemble"], 1),
     "ensemble_test_fine": round(100 * reference_test_scores["fine_ensemble"], 1)},
    {"network": f"chapter 3 final: {final_result.experiment_name} (TTA)", "parameters": chain_parameters, "image_size": final_settings["image_size"],
     "epochs": EPOCHS, "seconds_per_epoch": seconds_per_epoch(final_result),
     "test_coarse": percent_mean(test_scores["coarse"]), "test_fine": percent_mean(test_scores["fine"]),
     "ensemble_test_coarse": round(100 * test_scores["coarse_ensemble"], 1), "ensemble_test_fine": round(100 * test_scores["fine_ensemble"], 1)},
]
for row in TUTORIAL_ROWS:
    row["minutes_per_run"] = round(row["seconds_per_epoch"] * row["epochs"] / 60, 1)
print(pd.DataFrame(TUTORIAL_ROWS).set_index("network").to_string())
print("the tutorial's best network:", "chapter 3 final" if final_decision.keep else "chapter 2 final")

# %% [markdown]
# For a new project with photographs, borrowed weights are the first thing to try. Here they gave the best accuracy of the tutorial after 10 epochs instead of 100.
# The minutes in the table count the epochs only. Compiling the network adds about two minutes to every run of this chapter, so a complete run took 3.7 minutes, against 13.1 for chapter 2's network: still 3.5 times faster.
# The price is a network 5.5 times bigger than chapter 2's, which also has to process enlarged images every time it is used. Where the network must be small, chapter 2's is only 2.4 points behind on the fine labels.
# The gain can be smaller on images unlike ImageNet's, such as medical scans: 24 of the 100 fine classes of CIFAR-100 share their name with an ImageNet class (not always the same object: ImageNet's mouse is a computer mouse), which probably makes this example a favourable one.
# One warning applies everywhere: the images must be prepared exactly as the borrowed weights expect (here BGR order, values from 0 to 255, the ImageNet channel means removed). Nothing fails when they are not; the accuracy is just lower.

# %% [markdown]
# ## AN EXTRA: 50 IMAGES PER CLASS
#
# Transfer learning is usually sold for small datasets. This optional experiment (it runs only with `CHAPTER3_SMALL_DATA=1`) trains the chain's final network and the control on 50 training images per fine class (5,000 images, the same for every seed), for 30 epochs, both label sets. The rule is not applied; the numbers are printed side by side.

# %%
#| label: ch3-small-data
SMALL_ROWS = []
if SMALL_DATA:
    fine_labels = cifar.train_fine_labels
    small_indices = np.sort(np.concatenate(
        [train_indices[fine_labels[train_indices] == fine_class][:50] for fine_class in range(100)]))
    small_data = build_all_datasets(small_indices, None if SMOKE_IMAGES is None else (None,) + SMOKE_IMAGES[1:])
    print("training images:", len(small_indices))
    for label, settings in (("pretrained", final_settings), ("scratch", scratch_settings)):
        result = train_experiment(f"{PREFIX}_small_{label}", settings, data=small_data, epochs=SMALL_DATA_EPOCHS)
        for label_type in LABEL_TYPES:
            SMALL_ROWS.append({"network": label, "label_set": label_type, "train_images": len(small_indices), "epochs": SMALL_DATA_EPOCHS,
                               "validation_mean": 100 * result.mean_validation_accuracy(label_type),
                               "validation_std": 100 * result.std_validation_accuracy(label_type)})
    print(pd.DataFrame(SMALL_ROWS).round(2).to_string(index=False))
else:
    print("skipped (set CHAPTER3_SMALL_DATA=1 to run it)")

# %% [markdown]
# ## THE CATALOG
#
# The tools of transfer learning that this chapter did not test, with the reason, next to the ones it did. "Not tested" means that it was not part of this example, not that it does not work.

# %%
#| label: ch3-catalog
def verdict_of(step_name):
    """The result of an experiment of the chain in words."""
    experiment = next(e for e in experiments if e["name"] == step_name)
    return {"start": "start of the chain", "used": "used in this example", "not used": "not used in this example"}[experiment["verdict"]]


CATALOG = [  # (tool, category, what it does, where tested, result)
    ("Frozen backbone, new head", "transfer", "train only a new last layer on the borrowed features", "step 1", verdict_of("frozen_head")),
    ("Fine-tuning the whole network", "transfer", "every layer trains from the borrowed weights, at a small rate", "step 2", verdict_of("unfrozen")),
    ("Batch normalization with batch statistics", "transfer", "the backbone uses and updates the statistics of the batches", "step 3", verdict_of("batch_norm_training")),
    ("Faster head (discriminative learning rates)", "transfer", "the new layer learns 10 times faster than the backbone", "step 4", verdict_of("two_speeds")),
    ("Control from random weights", "comparison", "the same network without the borrowed weights", "step 5", control_reading),
    ("Image size 32, 128, 224", "data", "how large the upscaled image is", "step 1 pilot", "128 fixed in advance; the pilot is a table"),
    ("Mixed precision (bfloat16)", "speed", "the backbone computes in bfloat16, weights in float32", "all experiments", "a speed and memory setting, not judged"),
    ("Gradual unfreezing (unfreeze layer by layer)", "transfer", "train the layers nearest the output first, then the earlier ones", "not tested", "beyond this chapter; step 1 then step 2 is its two-stage form"),
    ("Layer-wise learning-rate decay", "transfer", "a smaller rate the closer a layer is to the image", "not tested", "step 4 is its two-group form"),
    ("Other backbones (ResNet-101, EfficientNet, vision transformers)", "network", "a different pretrained network", "not tested", "one backbone keeps the comparison with chapter 2 simple"),
    ("Pretrained weights on larger images (224)", "data", "the size the weights were trained at", "pilot only", "about three times the time per epoch; the natural next thing to try"),
    ("Self-supervised or ImageNet-21k weights", "transfer", "other sources of borrowed weights", "not tested", "only the Keras ImageNet-1k weights were used"),
]
catalog_table = pd.DataFrame(CATALOG, columns=["tool", "category", "what it does", "where tested", "result"])
print(catalog_table.to_string(index=False))

# %% [markdown]
# ## SUMMARY

# %%
#| label: ch3-steps-table
PILOT_OF_STEP = {"unfrozen": "learning_rate", "scratch": "scratch_learning_rate"}  # the pilot that picked a value of each step


def steps_table():
    """The experiments so far, one row each: validation accuracy (mean ± std over seeds, in percent), size and speed."""
    def percent(result, label_type):
        return f"{100 * result.mean_validation_accuracy(label_type):.1f} ± {100 * result.std_validation_accuracy(label_type):.1f}"
    return pd.DataFrame({
        "step": [e["name"] for e in experiments],
        "section": [e["part"] for e in experiments],
        "change": [str(e["change"]) for e in experiments],
        "pilot pick": [PILOT_PICKS.get(PILOT_OF_STEP.get(e["name"]), "-") for e in experiments],
        "coarse val acc %": [percent(e["result"], "coarse") for e in experiments],
        "fine val acc %": [percent(e["result"], "fine") for e in experiments],
        "parameters (fine)": [parameter_count(e["result"]) for e in experiments],
        "s/epoch": [round(np.mean([run.median_seconds_per_epoch for run in e["result"].runs]), 2) for e in experiments],
        "result": [e["verdict"] for e in experiments],
    })


print(steps_table().to_string())
print("final comparison (TTA, chapter 3 final against chapter 2 final):", final_decision.reason.replace("→ keep", "").replace("→ drop", ""), "|", final_reading)

# %%
#| label: ch3-summary-plot
chain_experiments = [e for e in experiments if e["verdict"] != "control"]
figure = plot_steps([reference_result] + [e["result"] for e in chain_experiments],
                    [True] + [e["kept"] for e in chain_experiments])  # the first point is chapter 2's network

# %% [markdown]
# ## WHAT WE LEARNED
#
# 1. **Borrowed features alone go a long way, but not all the way.** A new last layer on a frozen ResNet-50 reached 77.1% (coarse) and 69.1% (fine), about 10 points below chapter 2's network. The size of the images mattered most: 32.1% at 32 pixels, 68.8% at 128.
# 2. **Fine-tuning every layer was the biggest gain:** +11.7 and +11.5 points. The learning rate decides whether it works: 0.0001 gave 80.2% in the pilot, 0.001 only 68.5%.
# 3. **Batch normalization with batch statistics made no measurable difference here:** +0.2 points on both label sets, within the noise.
# 4. **A head that learns 10 times faster than the backbone helped:** +0.7 and +1.5 points.
# 5. **The gain comes with the weights.** The same network from random weights reached 46.3% and 35.5% in 10 epochs, and 84.3% and 76.0% in 100 (one seed). On the test set the fine-tuned network scored 89.7% and 82.3%, against 87.4% and 79.9% for chapter 2's: the best result of the tutorial.

# %% [markdown]
# The numbers of this chapter are saved to small CSV files in `book/data/`, which the book pages read.

# %%
#| label: ch3-save-results
BOOK_DATA.mkdir(parents=True, exist_ok=True)


def percent(value):
    return None if value is None else round(100 * float(value), 4)


def comparison_row(entry):
    """One row of ch3_comparisons.csv from a comparison record: both experiments and the `Decision` of the rule."""
    new, reference, decision = entry["new"], entry["reference"], entry["decision"]
    row = {"id": entry["id"], "question": entry["question"], "change": entry["change"], "new": new.experiment_name,
           "reference": reference.experiment_name}
    for label_type in LABEL_TYPES:
        comparison = decision.comparisons[label_type]
        row[f"{label_type}_mean"] = percent(new.mean_validation_accuracy(label_type))
        row[f"{label_type}_reference_mean"] = percent(reference.mean_validation_accuracy(label_type))
        row[f"{label_type}_difference"] = percent(comparison.difference)
        row[f"{label_type}_threshold"] = percent(comparison.threshold)
        row[f"{label_type}_verdict"] = comparison.verdict
    row["kept_or_better"] = entry["kept"]
    return row


step_comparisons = [  # the steps of the chain, judged against the chain's result at the time
    {"id": {"unfrozen": "2", "batch_norm_training": "3", "two_speeds": "4"}[e["name"]],
     "question": {"unfrozen": "Does fine-tuning the whole network beat training only the head?",
                  "batch_norm_training": "Does batch normalization with batch statistics help the fine-tuned network?",
                  "two_speeds": "Does a head that learns 10 times faster help?"}[e["name"]],
     "change": f"{e['change']} (pilot pick {PILOT_PICKS['learning_rate']})" if e["name"] == "unfrozen" else str(e["change"]),
     "new": e["result"], "reference": next(x["result"] for x in experiments if x["result"].experiment_name == e["reference_name"]),
     "decision": e["decision"], "kept": e["kept"]}
    for e in experiments if "decision" in e]
pd.DataFrame([comparison_row(entry) for entry in COMPARISON_LOG[:1] + step_comparisons + COMPARISON_LOG[1:]]).to_csv(
    BOOK_DATA / "ch3_comparisons.csv", index=False)

network_rows = []
for result, name, settings, part in ([(reference_result, "chapter 2 final", None, "reference")]
                                      + [(e["result"], e["name"], e["settings"], e["part"]) for e in experiments]):
    row = {"name": name, "experiment": result.experiment_name, "part": part,
           "pretrained": None if settings is None else settings["pretrained"],
           "backbone_mode": None if settings is None else settings["backbone"],
           "image_size": 32 if settings is None else settings["image_size"],
           "learning_rate": None if settings is None else settings["learning_rate"],
           "head_speed_up": None if settings is None else settings["head_speed_up"],
           "epochs": result.runs[0].epochs_run, "parameters_coarse": parameter_count(result, "coarse"),
           "parameters_fine": parameter_count(result), "seconds_per_epoch": round(float(np.mean([r.median_seconds_per_epoch for r in result.runs])), 2),
           "result": next((e["verdict"] for e in experiments if e["result"] is result), "reference")}
    for label_type in LABEL_TYPES:
        row[f"{label_type}_validation_mean"] = percent(result.mean_validation_accuracy(label_type))
        row[f"{label_type}_validation_std"] = percent(result.std_validation_accuracy(label_type))
    network_rows.append(row)
pd.DataFrame(network_rows).to_csv(BOOK_DATA / "ch3_networks.csv", index=False)

pd.DataFrame(FINAL_ROWS).to_csv(BOOK_DATA / "ch3_final.csv", index=False)
pd.DataFrame(TUTORIAL_ROWS).to_csv(BOOK_DATA / "ch3_tutorial_table.csv", index=False)
pd.DataFrame([{"tool": r["tool"], "candidate": r["candidate"], "coarse_validation": None, "fine_validation": percent(r["fine_validation"]),
               "picked": r["picked"], "parameters": r["parameters"], "seconds_per_epoch": round(r["seconds_per_epoch"], 2)}
              for r in PILOT_LOG]).to_csv(BOOK_DATA / "ch3_pilots.csv", index=False)
pd.DataFrame(LONG_ROWS).to_csv(BOOK_DATA / "ch3_long_control.csv", index=False)
if SMALL_ROWS:
    pd.DataFrame(SMALL_ROWS).to_csv(BOOK_DATA / "ch3_small_data.csv", index=False)
catalog_table.to_csv(BOOK_DATA / "ch3_catalog.csv", index=False)
print("saved", sorted(path.name for path in BOOK_DATA.glob("ch3_*.csv")))
