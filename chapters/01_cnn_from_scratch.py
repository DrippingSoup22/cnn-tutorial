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
# In this chapter we build, step by step, a small convolutional network that classifies CIFAR-100 well, and we try to understand what each piece does.
# We start from a very small network and add one idea at a time. After every step we look at the curves and ask the question of chapter 0: did this change really help?
# Some changes will help and some will not. We keep the ones that do, and the others stay in the notebook as honest bad results, because a change that fails teaches something too.

# %% [markdown]
# ## SETUP
#
# The setup is the one of chapter 0: Keras 3 on the PyTorch backend, the `channels_first` image layout, and the backend chosen before Keras is imported.
# Three environment variables let us run this notebook without editing it: `CNN_TUTORIAL_RUNS_DIR` (where the runs are saved), `CHAPTER1_EPOCHS` (the number of epochs, 40 by default) and `CHAPTER1_PREFIX` (the prefix of the experiment names, `01` by default).
# A quick test run sets all three to other values, so it never touches the saved runs that this text describes.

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
# The data is the one of chapter 0: the same stratified split (45,000 training, 5,000 validation and 10,000 test images), the same channel means and standard deviations computed on the training images only, and both label sets, coarse (20 classes) and fine (100 classes).
# We build every dataset twice, without and with the standard CIFAR augmentation of chapter 0 (a random crop after padding by 4 pixels, and a random horizontal flip). Only the training transform differs: validation and test images are never augmented.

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
# We start from a small baseline and change one thing at a time:
# 1. depth: a third block of convolutions;
# 2. global average pooling instead of a flatten layer;
# 3. batch normalization;
# 4. a higher learning rate;
# 5. a cosine learning-rate schedule;
# 6. two convolutions per block;
# 7. wider layers;
# 8. data augmentation;
# 9. label smoothing;
# 10. dropout;
# 11. weight decay.
#
# The rule is the one of chapter 0 (see "The rule to keep or drop a change"). Every experiment is trained with 3 seeds on both label sets, and a change is compared with the last change we kept, not with the baseline.
# We keep a change if it is better than the noise on at least one label set and worse on none. Otherwise we drop it, and the next step builds on the unchanged network.
# About a dozen decisions share one validation set, so the validation score of the final model is a little optimistic: the honest number is the test score, which we use once, at the end.
#
# Some things are fixed before we look at any result. Every experiment trains for 40 epochs with no early stopping, and we score the last epoch, not the best one: choosing the best epoch with the validation set would make the score optimistic. This is hard on a network that overfits early, on purpose.
# The budget is fixed, so a change that needs more epochs is at a disadvantage.
# The values of the learning rate and of the weight decay are chosen by us, not tuned (the learning rate with a tiny pilot, shown in step 4), so a dropped change might work at another value.

# %% [markdown]
# ## THE FACTORIES
#
# A configuration is a plain dictionary: the widths of the blocks, the number of convolutions per block, the head, batch normalization on or off, the dropout rate, the learning rate and its schedule, the augmentation, the label smoothing and the weight decay.
# `BASELINE_CONFIG` is the starting network, and a step changes exactly one entry (`run_step` checks it).
#
# `build_cnn` is the lesson of this chapter, so we read it once, line by line. It starts with the normalization layer of chapter 0.
# Then, for each width, it stacks `convs_per_stage` convolutions (3 x 3 filters, `padding="same"` so the image keeps its size), each followed by an optional batch normalization and a ReLU, and a max pooling that halves the image by keeping the strongest response in every 2 x 2 window.
# After the blocks comes the head: `Flatten` lays all the numbers in one row, or global average pooling averages each channel into one number. Then a dense layer of 128 units, an optional dropout, and the output layer with one softmax unit per class.
#
# The other factories turn a configuration into what the training harness of chapter 0 expects: the model, the optimizer (Adam, Kingma & Ba 2015, with a constant or cosine learning rate and maybe weight decay) and the loss.
# `run_step` changes one entry, trains the 6 runs (3 seeds, 2 label sets), prints the change in parameters, draws the curves with the previous kept experiment's validation curve in dashed grey, applies the rule and updates the chain.

# %%
#| label: ch1-build-cnn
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
    steps.append({"name": name, "change": change, "result": result, "kept": decision.keep,
                  "decision": decision, "reference_name": reference_result.experiment_name})
    if decision.keep:
        current_config, reference_result = new_config, result


# %% [markdown]
# ## STEP 0: BASELINE
#
# We start from the smallest network that is still a CNN: the normalization layer, two blocks of convolution + ReLU + max pooling (16 and 32 filters), a flatten layer, a dense layer of 128 units and the output layer.
# It trains with Adam at the Keras default learning rate of 0.001, with no augmentation and no callbacks.
# Before the run we repeat the check of chapter 0: an untrained network spreads its probability evenly, so its starting loss should be about ln K, that is 3.00 for 20 classes and 4.61 for 100.

# %%
#| label: ch1-starting-loss
print_starting_loss(current_config)

# %%
#| label: ch1-step-baseline
baseline_result = train_config(f"{PREFIX}_baseline", current_config)
figure = plot_training_curves(baseline_result)
reference_result = baseline_result
steps.append({"name": "baseline", "change": "-", "result": baseline_result, "kept": True})
print(f"parameters (coarse / fine): {parameter_count(baseline_result, 'coarse'):,} / {parameter_count(baseline_result):,}")
print(f"validation accuracy: coarse {100 * baseline_result.mean_validation_accuracy('coarse'):.1f}%, fine {100 * baseline_result.mean_validation_accuracy('fine'):.1f}% (mean of 3 seeds)")

# %% [markdown]
# The check passes: the untrained loss is 3.05 (ln 20 = 3.00) and 4.64 (ln 100 = 4.61).
# The baseline has 269,940 parameters (coarse) and 280,260 (fine), and reaches a validation accuracy of 43.6% coarse and 30.9% fine, against 5% and 1% for guessing.
# The figure shows a textbook case of overfitting. Training accuracy climbs to about 0.96 (coarse) and 0.86 (fine), while validation accuracy peaks around epoch 8-10, at about 0.49 and 0.36, and then slowly falls.
# The validation loss tells the same story: it bottoms out near epoch 8 and then rises to about 5 and 6, while the training loss keeps falling. The network memorizes the training images.
# We score the last epoch, so the 43.6% and 30.9% are below the peak on purpose.
# Most of the weights sit in the first dense layer: it reads the 2,048 numbers of the flattened 8 x 8 map (32 channels), which is 2,048 x 128 = about 262,000 of the 280,260 parameters.
# That layer can memorize a lot. A third block shrinks the map it reads from, so going deeper also shrinks that layer: that is our first try.

# %% [markdown]
# ## STEP 1: DEPTH
#
# In step 0 the network memorized: training accuracy near 0.96 on the coarse labels, validation stuck below 0.49. The memorizing probably happens in the large dense layer after the flatten.
# The idea is depth. After each max pooling the image is smaller, so a convolution in a later block looks at a larger part of the original picture. A third block (64 filters) lets the network combine small patterns into larger ones, an edge into a corner into a wheel.
# It also shrinks the final map to 4 x 4, so the flatten layer hands 1,024 numbers to the dense layer instead of 2,048: the network gets deeper and, at the same time, smaller.
# The change: `widths` goes from (16, 32) to (16, 32, 64).

# %%
#| label: ch1-step-depth
run_step("depth", {"widths": (16, 32, 64)})

# %% [markdown]
# Depth helps on both label sets: +4.6 points on coarse (threshold 1.0) and +2.9 on fine (threshold 1.2), so it is kept. The validation accuracy goes to 48.2% and 33.8%.
# The parameters went down, from 280,260 to 167,684: the dense layer lost 131,072 weights and the new convolution costs far fewer.
# Two things changed at once, a deeper stack and a smaller dense layer, and this one step cannot say which one helped.
# In the figure the validation curve sits above the baseline's from about epoch 5, but the shape is the same. Training accuracy still reaches about 0.93, validation peaks near epoch 10 at about 0.52 and falls back, and the validation loss turns up again.
# Depth gave a better network, not a cured one, and most of the weights (about 131,000 of 167,684) are still in the dense layer. What if we removed the flatten altogether?

# %% [markdown]
# ## STEP 2: GLOBAL AVERAGE POOLING
#
# After step 1 the validation loss still turns upward after epoch 10. The flatten layer keeps every position of the last map apart, so each of the 1,024 inputs of the dense layer is tied to a place in the image. "This value, at this place" is easy to memorize.
# Global average pooling (Lin et al. 2014) replaces the flatten with the average of each channel over the whole map: 64 channels become 64 numbers. It has no parameters, and it forgets where a pattern was found and keeps how strongly it was found, which is a sensible thing to ignore when we only name the object.
# Lin et al. used it to remove the dense layers altogether. We are more cautious: we keep the dense layer of 128 units, which now has 64 inputs instead of 1,024.
# The change: `head` goes from "flatten" to "gap". The head changed, so we check the starting loss again.

# %%
#| label: ch1-step-gap
run_step("gap", {"head": "gap"}, check_starting_loss=True)

# %% [markdown]
# The starting loss is still about ln K (3.02 and 4.62). The network drops to 44,804 parameters (122,880 fewer) and gets better: +3.7 points coarse (threshold 1.2) and +4.6 fine (threshold 1.1), to 51.9% and 38.4%. Kept.
# The figure shows what changed. Training and validation now rise together and the validation loss no longer turns up: it flattens at about 1.6 and 2.4. The overfitting is mostly gone.
# The price is slower learning. The new curve starts behind the old one (grey) and passes it only after about 25 epochs, and at epoch 40 the training accuracy is just 0.60 on the coarse labels while the validation curve is still creeping up.
# The network no longer memorizes, but it learns slowly. Is the next problem the speed of learning? Batch normalization is the standard answer.

# %% [markdown]
# ## STEP 3: BATCH NORMALIZATION
#
# In step 2 the network stopped overfitting but learns slowly: after 40 epochs the training accuracy is only 0.60 and the validation accuracy is still rising. A natural guess is that it needs help to learn faster.
# Batch normalization (Ioffe & Szegedy 2015) is the usual help. After a convolution, for each channel, it recenters and rescales the values to mean 0 and spread 1, measured on the current batch of images, and then applies a learned scale and shift. The values entering each layer stay in a comfortable range, which usually makes training steadier and faster (why exactly is still discussed: Santurkar et al. 2018).
# We put it after each convolution and before the ReLU. The learned shift replaces the convolution's bias, so we drop the bias.
# The check below is about the axis: Keras normalizes the last axis by default, which in our `channels_first` layout is the image width, not the channels. We pass `axis=1` and assert it.
# The change: `batch_norm` goes from False to True.

# %%
# The check: Keras 3 batch normalization defaults to axis=-1, which under channels_first is the image width.
# We build the model of this step and assert that every BatchNormalization layer normalizes axis 1 (the channels).
candidate_model = model_builder({**current_config, "batch_norm": True})(100)
batch_norm_layers = [layer for layer in candidate_model.layers if isinstance(layer, keras.layers.BatchNormalization)]
assert batch_norm_layers and all(layer.axis == 1 for layer in batch_norm_layers)
print(f"{len(batch_norm_layers)} BatchNormalization layers, all with axis = 1; gamma shapes:",
      sorted({tuple(layer.gamma.shape) for layer in batch_norm_layers}))

# %%
#| label: ch1-step-batch-norm
run_step("batch_norm", {"batch_norm": True})

# %% [markdown]
# Batch normalization did not help: coarse -1.9 points (threshold 1.0), worse; fine -0.5 (threshold 1.4), the same. Dropped. Validation ends at 50.0% and 37.9%, against 51.9% and 38.4%.
# It adds 336 parameters (a scale, a shift and two running statistics per channel, minus the biases we removed) and makes an epoch slower, 1.29 s against 1.05 s.
# The figure shows why it is not a failure of the layer. The network does learn faster: from about epoch 3 to epoch 15 the validation curve is above the grey one, and the training accuracy ends higher, about 0.64 against 0.60 (coarse).
# Then the reference catches up and passes it. The new validation curve also zigzags from epoch to epoch, and its loss stops falling near 1.7 (coarse) while the reference goes on to 1.56.
# Our guess, not a tested fact: a network that learns faster also starts to memorize sooner, so the early lead is spent before epoch 40. The reference, slower, is still improving at the end.
# It may well help a bigger network or a longer budget, but here it is left out. Will a higher learning rate do better?

# %% [markdown]
# ## STEP 4: LEARNING RATE
#
# Batch normalization made the network learn faster, not better. A simpler way to learn faster is a larger learning rate, the size of the step Adam takes at every update. Too small and the training is slow; too large and it overshoots, or diverges. We have used 0.001, the Keras default, since step 0.
# This step adds no parameters. It only changes how we walk.

# %% [markdown]
# We do not want to run a tuning exercise, so we only look at three values, 0.003, 0.01 and 0.03, with one seed (seed 100, which no experiment uses), on both label sets. This is a rough pilot, not a decision by the rule: it picks the value that we then test properly, with 3 seeds.

# %%
#| label: ch1-lr-pilot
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
#| label: ch1-step-learning-rate
run_step("learning_rate", {"learning_rate": picked_learning_rate})

# %% [markdown]
# The pilot shows a cliff. 0.003 is the best (50.2% coarse, 37.8% fine), 0.01 is clearly worse (36.7% and 21.9%), and 0.03 collapses to chance (5.0% and 1.0%): the steps are probably so large that the network never learns. We take 0.003.
# With 3 seeds the result is no better than the reference: coarse -1.3 points (threshold 1.8), the same; fine -2.1 (threshold 0.5), worse. Dropped. Validation ends at 50.6% and 36.3%, and no parameters were added.
# The figure repeats the pattern of batch normalization. The network is ahead at the start (at epoch 5 it is where the reference is at epoch 10), flat from about epoch 15, and from about epoch 20 its validation loss rises, from about 1.6 to 1.74 (coarse): it starts to overfit.
# Twice now, learning faster has only made this network overfit sooner. The value came from a one-seed pilot and another one might do differently, but we move on. Perhaps the problem is the end of the training rather than the start.

# %% [markdown]
# ## STEP 5: COSINE SCHEDULE
#
# With a constant learning rate the steps stay the same size even near the end of the training, when we would like to take small, careful ones. A schedule lowers the rate as the training goes on.
# The cosine schedule (Loshchilov & Hutter 2017) starts at the peak rate and follows a half cosine down to 0 exactly at the last update: large steps early, tiny steps late. There is no warmup. We use the baseline rate of 0.001 as the peak, since 0.003 was dropped.
# It adds no parameters either.
# The change: `schedule` goes from "constant" to "cosine".

# %%
#| label: ch1-step-cosine
run_step("cosine", {"schedule": "cosine"})

# %% [markdown]
# The cosine schedule did not help: coarse -1.1 points (threshold 1.0), worse; fine -1.3 (threshold 1.7), the same. Dropped. Validation ends at 50.9% and 37.1%, against 51.9% and 38.4%.
# In the figure the new curves follow the reference closely for about 20 epochs, because the rate is still large. Later the rate gets small and the curves flatten: the training accuracy stops at about 0.57 (coarse) instead of 0.60, and the validation accuracy stops with it.
# The reference was still improving slowly at epoch 40, so taking the rate away early cost a little. Our guess: a schedule pays off when the network has already converged or the budget is long, and ours had neither.
# Three steps about how we train have now failed. We stop trying to make this small network learn faster and give it more room instead.

# %% [markdown]
# ## STEP 6: DOUBLE CONVOLUTIONS
#
# The three failed steps point the same way, to a network held back by how little it can compute, not by how it learns. It reaches only 0.60 training accuracy and 51.9% validation (coarse), so we make it bigger. There are two ways, and we take them one at a time.
# The first is more convolutions in each block, as in the VGG networks (Simonyan & Zisserman 2015): two 3 x 3 convolutions in a row see the same 5 x 5 patch as one 5 x 5 convolution, with a ReLU in between, so the network can compute more complex patterns with fewer weights.
# The widths stay the same, and the network now has 6 convolutions instead of 3.
# The change: `convs_per_stage` goes from 1 to 2.

# %%
#| label: ch1-step-double-conv
run_step("double_conv", {"convs_per_stage": 2})

# %% [markdown]
# More depth inside the blocks helps on both label sets: coarse +1.9 points (threshold 1.1), fine +2.3 (threshold 1.1). Kept. Validation goes to 53.8% and 40.7%.
# The parameters grow from 44,804 to 93,300 (+48,496) and an epoch takes 1.25 s instead of 1.05 s.
# In the figure the validation curve moves above the reference from about epoch 10. The training accuracy rises much more, to about 0.78 (coarse) and 0.64 (fine), so a gap between training and validation is back, and the validation loss turns up after epoch 20.
# So the extra capacity brings overfitting with it, but the accuracy is still better at epoch 40. The other way to add capacity is more filters.

# %% [markdown]
# ## STEP 7: WIDTH
#
# The network can still be bigger: at the end it reaches only 0.78 training accuracy on the coarse labels, and validation accuracy was still the best so far, so we keep going on capacity and deal with overfitting if it returns. The second way to add capacity is width. Each convolution has more filters, so it looks for more kinds of patterns at the same time.
# We double all the widths, from (16, 32, 64) to (32, 64, 128). The weights of a convolution grow with both its input and output channels, so doubling the widths multiplies the convolution weights by about 4.
# The change: `widths` goes from (16, 32, 64) to (32, 64, 128).

# %%
#| label: ch1-step-width
run_step("width", {"widths": tuple(2 * width for width in current_config["widths"])})

# %% [markdown]
# Width helps again: coarse +4.0 points (threshold 1.8), fine +2.2 (threshold 1.2). Kept. Validation goes to 57.8% and 42.9%, and the parameters from 93,300 to 316,420 (+223,120). An epoch takes 1.49 s.
# But the figure shows an old friend: the network now memorizes the training set. The training accuracy goes to about 0.96 (coarse) and 0.92 (fine), the coarse validation accuracy peaks near 0.60 around epoch 15 and slides back to 0.578, and the validation loss rises from about epoch 13 to about 3.1 and 4.5.
# We score the last epoch, so this is the number we keep, and it is still better than the reference.
# Capacity works, and overfitting is again the thing that stops us. We cannot get more images, but we can make more out of the ones we have.

# %% [markdown]
# ## STEP 8: AUGMENTATION
#
# In step 7 the training accuracy is about 0.96 while the coarse validation accuracy is 0.578, and the validation loss climbs from epoch 13. The network has more capacity than the training set can teach it, so it memorizes.
# Data augmentation changes what the network sees: every time an image is used, we show a randomly altered copy. We use the standard CIFAR augmentation of chapter 0, a random crop after padding by 4 pixels (the object moves by up to 4 pixels) and a random horizontal flip. The network never sees exactly the same image twice, so it cannot memorize pixels and has to learn what stays the same when the object moves or is mirrored.
# It adds no parameters, and only the training images are altered: the validation images stay as they are.
# The change: `augmentation` goes from False to True.

# %%
#| label: ch1-step-augmentation
run_step("augmentation", {"augmentation": True})

# %% [markdown]
# Augmentation is the biggest jump of the chapter: coarse +8.5 points (threshold 1.8), fine +9.6 (threshold 1.0). Kept. Validation goes to 66.3% and 52.5%, with the same 316,420 parameters. An epoch takes 1.64 s, a little more, for the altered images.
# The figure shows the cure. Training and validation accuracy are much closer again (about 0.76 and 0.66 at epoch 40, coarse), and the validation loss no longer rises: it stays near 1.2 on the coarse labels, where the reference had gone to 3.1.
# The price is a slower start: for the first 10 epochs or so the reference is ahead, probably because a network that cannot memorize learns more slowly. Then it keeps improving while the reference flattens.
# The remedy fitted the problem we had seen in the curves, and that is why it worked so well. A gap between training and validation is still there. Is the network too sure of itself?

# %% [markdown]
# ## STEP 9: LABEL SMOOTHING
#
# After augmentation the training accuracy is still above the validation accuracy (about 0.76 against 0.66, coarse). Cross-entropy rewards a network for pushing the probability of the right class to 1, so the network keeps growing its outputs and becomes very sure, including on training images it has only memorized.
# Label smoothing (Szegedy et al. 2016) asks for a little less: the target for the right class becomes about 0.9 instead of 1, and the remaining 0.1 is shared among all the classes. The network is no longer pushed to be certain, which tends to help it on images it has not seen.
# It adds no parameters. One warning for the figure: the smoothed loss cannot go down to 0, so from this step on the loss curves are on a different scale from the earlier ones and cannot be compared with the grey curve.
# The change: `label_smoothing` goes from 0.0 to 0.1.

# %%
#| label: ch1-step-label-smoothing
run_step("label_smoothing", {"label_smoothing": 0.1})

# %% [markdown]
# A small gain: coarse +1.0 point (threshold 1.7), the same; fine +1.4 (threshold 0.9), better. The rule keeps it, because it is better on one label set and worse on none. Validation goes to 67.4% and 53.9%.
# The gap between training and validation did not narrow (about 0.77 against 0.67, coarse). So the small gain does not come from a visibly less confident fit, and we cannot say why it helps.
# This is the kind of gain the rule can barely see with 3 seeds, so we do not oversell it. In the figure the validation accuracy curves are very close to the grey ones, and the loss curves sit higher only because of the different scale.
# We keep it and move on.

# %% [markdown]
# ## STEP 10: DROPOUT
#
# Training 0.77, validation 0.67 (coarse, in the previous step): a ten-point gap remains, so we attack it from the head. Dropout (Srivastava et al. 2014), the classic regularizer, switches off a random 30% of the units of the dense layer at every training update, and every update chooses different ones. No unit can rely on a particular partner, so the network has to spread what it knows over many units. At evaluation time all the units are on.
# It adds no parameters. We place it after the dense layer of 128 units, with a rate of 0.3 chosen by us. We check the starting loss once more: dropout is switched off when the model predicts, so it must not change it.
# The change: `dropout_rate` goes from 0.0 to 0.3.

# %%
#| label: ch1-step-dropout
run_step("dropout", {"dropout_rate": 0.3}, check_starting_loss=True)

# %% [markdown]
# Dropout did not help: coarse -0.1 points (threshold 1.5), the same; fine -0.7 (threshold 1.3), the same. Dropped. Validation ends at 67.3% and 53.2%, against 67.4% and 53.9%, and no parameters were added.
# In the figure the training accuracy starts lower and the validation curve is behind the reference for the first 15-25 epochs, because the network is being handicapped while it learns (0.74 training accuracy against 0.77 in the previous step: it did make fitting harder). At epoch 40 it has caught up with the reference, but it has not passed it.
# "The same" means not shown to help with 3 seeds. Our guess is that augmentation and label smoothing already do the regularizing, and dropout on one small dense layer adds little. A longer budget might tell a different story, but we did not test it.
# Dropout added noise inside the head and left the gap where it was. Weight decay attacks the weights themselves.

# %% [markdown]
# ## STEP 11: WEIGHT DECAY
#
# Weight decay (Loshchilov & Hutter 2019) keeps the weights small. It shrinks every weight a tiny bit at each update, so large weights survive only if they keep paying for themselves, and the network tends to learn smoother functions.
# We choose its strength by the total shrink: the cell below picks a value for which the weights would shrink to about 0.37 of their size over the whole run if nothing pushed them back. The reference for this step is the label-smoothing experiment, because dropout was dropped.
# It adds no parameters.
# The change: `weight_decay` goes from None to 0.0712.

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
#| label: ch1-step-weight-decay
run_step("weight_decay", {"weight_decay": weight_decay})

# %% [markdown]
# Weight decay did not help either: coarse -0.3 points (threshold 1.8), the same; fine +0.1 (threshold 1.1), the same. Dropped. Validation ends at 67.0% and 54.0%, against 67.4% and 53.9%.
# In the figure the validation curves lie on top of the grey ones. The training accuracy is a little lower, about 0.75 against 0.77 in the previous step (coarse), which suggests the weights were held back a little, but nothing shows on the validation images.
# We read it like dropout: once augmentation is regularizing the network, there is little left for another regularizer to fix at this budget. The strength was our choice, and a different one might behave differently.
# That was the last step. The network we keep is the one of the label-smoothing step.

# %% [markdown]
# ## THE FINAL MODEL ON THE TEST SET
#
# The final model is the last configuration we kept: three blocks of two convolutions each with widths (32, 64, 128), global average pooling, a dense layer of 128 units, augmentation and label smoothing of 0.1. It has no batch normalization, no dropout and no weight decay, and trains with a constant learning rate of 0.001.
# It is already trained (the experiment `01_label_smoothing`), so there is no retraining. The test set is touched once, here, for the 3 seeds and both label sets.
# How to read the result: we used the validation set a dozen times to choose, so its score is a little optimistic, and the test score is the honest one. With 5,000 and 10,000 images, the standard error of the difference between the two scores is about 0.9 points at 50%, so differences of a point or less are noise.
# The table also scores the fine model on the coarse question: each prediction is mapped to its superclass.

# %%
#| label: ch1-final-test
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
# The test accuracy is 66.9% on the coarse labels and 54.5% on the fine labels. The fine model, asked only for the superclass, scores 67.1%.
# The test score is within a point of the validation score everywhere (-0.5, +0.6 and -0.1 points), which is about the size of the noise, so we see no sign that our many decisions inflated the validation numbers much.
# The fine model's 67.1% on the coarse question and the 66.9% of the model trained on the coarse labels are the same within the noise: we cannot see that learning the 100 classes costs anything on the 20.

# %% [markdown]
# ## SUMMARY
#
# The table below has one row per step, and the figure after it shows the validation accuracy of every step, filled for the kept changes and hollow for the dropped ones.
# We started at 43.6% (coarse) and 30.9% (fine) and ended at 67.4% and 53.9% on the validation set, and 66.9% and 54.5% on the test set. Six changes were kept (depth, global average pooling, double convolutions, width, augmentation, label smoothing) and five were dropped (batch normalization, a higher learning rate, the cosine schedule, dropout, weight decay).
#
# What we learned:
# 1. The curves tell us what to do next. The gap between training and validation accuracy says whether the network lacks capacity or memorizes.
# 2. A technique fixes a specific problem and helps only when the network has that problem. Batch normalization and a higher rate made the network learn faster and it ended no better; the cosine schedule only slowed the end. This small network was not limited by how it learned, and it gained when we gave it more room.
# 3. Capacity and regularization work as a pair. Width brought the overfitting back, and augmentation took it away.
# 4. "Dropped" means not shown to help, with 3 seeds, one value and 40 epochs. Dropout and weight decay came out the same once augmentation was in place. Batch normalization and a higher rate may well help a bigger network or a longer budget, but we have not shown it.
# 5. The budget is part of every verdict, and the test set is the honest number: ours is within a point of validation.
#
# The biggest single jump came from augmentation (+8.5 and +9.6 points), aimed at the overfitting that the width step had just shown. The other large gains came from giving the network more room (and, with global average pooling, fewer weights where they were memorizing). These verdicts come from the saved runs; another GPU could move a borderline one.
#
# Our network has six convolutions. Far deeper plain stacks, of 20 layers and more, become harder to train as they grow (He et al. 2016). In chapter 2 we add residual connections, which let a network go much deeper, and we test them with the same rule. Batch normalization comes back there, inside residual networks, where it is part of the design.

# %%
#| label: ch1-steps-table
print(steps_table().to_string())

# %%
#| label: ch1-summary-plot
figure = plot_steps([step["result"] for step in steps], [step["kept"] for step in steps])

# %% [markdown]
# The numbers of this chapter are saved to small CSV files in `book/data/`, which the book pages read.

# %%
#| label: ch1-save-results
import csv

BOOK_DATA = Path("book/data") if Path("book").exists() else Path("../book/data")
BOOK_DATA.mkdir(parents=True, exist_ok=True)
step_rows = []
for step in steps:
    row = {"step": step["name"], "change": step["change"] if step["change"] == "-" else str(step["change"]),
           "kept": step["kept"], "reference": step.get("reference_name", "")}
    for label_type in ("coarse", "fine"):
        row[f"{label_type}_mean"] = round(100 * step["result"].mean_validation_accuracy(label_type), 4)
        row[f"{label_type}_std"] = round(100 * step["result"].std_validation_accuracy(label_type), 4)
        comparison = step["decision"].comparisons[label_type] if "decision" in step else None
        row[f"{label_type}_difference"] = None if comparison is None else round(100 * comparison.difference, 4)
        row[f"{label_type}_threshold"] = None if comparison is None else round(100 * comparison.threshold, 4)
        row[f"{label_type}_verdict"] = "" if comparison is None else comparison.verdict
    row["parameters_coarse"] = parameter_count(step["result"], "coarse")
    row["parameters_fine"] = parameter_count(step["result"])
    row["seconds_per_epoch"] = round(float(np.mean([run.median_seconds_per_epoch for run in step["result"].runs])), 4)
    row["experiment"] = step["result"].experiment_name
    step_rows.append(row)
pd.DataFrame(step_rows).to_csv(BOOK_DATA / "ch1_steps.csv", index=False)
final_rows = [{"label_set": name, "validation_mean": round(100 * np.mean(validation_scores[name]), 4),
               "validation_std": round(100 * np.std(validation_scores[name], ddof=1), 4),
               "test_mean": round(100 * np.mean(test_scores[name]), 4),
               "test_std": round(100 * np.std(test_scores[name], ddof=1), 4)} for name in validation_scores]
pd.DataFrame(final_rows).to_csv(BOOK_DATA / "ch1_final.csv", index=False)
print("saved", sorted(path.name for path in BOOK_DATA.glob("ch1_*.csv")))
