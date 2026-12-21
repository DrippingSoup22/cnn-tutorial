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
# ## CHAPTER 0: DATA AND TOOLS
#
# This tutorial trains convolutional neural networks (CNNs) on image classification and asks one question again and again: **did this change really help?**
# We start from a very small network and add one idea per step: more depth, batch normalization, a better learning rate, data augmentation, residual connections, transfer learning.
# After every step we look at the numbers and keep the change only if it beats the noise.
#
# The tutorial grew out of an exam project on a grocery-store dataset. That project taught us three things the hard way:
# - Our validation set was so small that one image moved the accuracy by a third of a point, so many "improvements" were noise.
# - We reported the *best epoch* of a run instead of the model we actually kept.
# - We normalized the test images but not the training images, so the test score was lower than the validation score for a reason that was, at least in part, not overfitting.
#
# This chapter fixes all three before we train anything. We use **CIFAR-100** (Krizhevsky, 2009, *Learning Multiple Layers of Features from Tiny Images*, University of Toronto technical report; <https://www.cs.toronto.edu/~kriz/cifar.html>) and keep the idea of the old project: every image has two labels, so every model is trained twice, once on the **coarse** labels (20 superclasses) and once on the **fine** labels (100 classes).
#
# In this chapter we do not train a real model. We build the tools that every later part uses:
# 1. the dataset and its split into training, validation and test images;
# 2. the normalization of the images;
# 3. the data augmentation;
# 4. the data loaders;
# 5. the training harness: it trains a model with several seeds on both label sets, saves the results to disk and plots them.
#
# The code lives in the small package `cnn_tutorial`, in the folder above this notebook's folder. Here we explain it and run it.

# %% [markdown]
# ## SETUP
#
# We use **Keras 3 on the PyTorch backend** and the `channels_first` image layout, which means an image is stored as `(channels, height, width)`, the layout PyTorch uses.
# The backend must be chosen *before* Keras is imported, so the environment variable comes first.
# Importing `cnn_tutorial` would do both steps for us (it sets the backend with `os.environ.setdefault` and the data format), but we write them here so you can see them.
#
# The next cell also prints the GPU and the library versions, so that a result can always be traced back to the software that produced it, and `DATA_DIR`, the folder where downloads and run results are stored.
# It is `~/data/cnn-tutorial` unless the environment variable `CNN_TUTORIAL_DATA_DIR` says otherwise.

# %%
import os

os.environ["KERAS_BACKEND"] = "torch"  # must be set before keras is imported

import math
import platform
import time

import keras

keras.config.set_image_data_format("channels_first")

import numpy as np
import pandas as pd
import torch
import torchvision

import cnn_tutorial  # sets up the backend too; imported first, it would have done what the lines above do
from cnn_tutorial.data import (
    DATA_DIR,
    build_data_loaders,
    build_datasets,
    build_normalization_layer,
    build_training_transform,
    compute_channel_mean_and_std,
    load_cifar100,
    split_train_validation,
    standard_cifar_augmentation,
)
from cnn_tutorial.plotting import plot_training_curves, show_image_grid
from cnn_tutorial.training import (
    run_experiment,
    set_global_seed,
    summarize_experiments,
)

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, running on the CPU")
print("python", platform.python_version(), "| torch", torch.__version__, "| keras", keras.__version__,
      "| torchvision", torchvision.__version__)
print("keras backend:", keras.backend.backend(), "| image data format:", keras.config.image_data_format())
print("DATA_DIR:", DATA_DIR)

# %% [markdown]
# ## THE DATASET
#
# CIFAR-100 has 60,000 color images of 32 x 32 pixels: 50,000 for training and 10,000 for testing (Krizhevsky, 2009).
# The images show 100 **fine classes** (apple, bicycle, maple tree, ...) with 600 images each, 500 for training and 100 for testing.
# The 100 classes are grouped into 20 **coarse classes** (superclasses) of 5 fine classes each, for example "fruit and vegetables" or "vehicles 1".
# So the dataset is balanced: no class is more frequent than another, and a model that guesses at random has a 5% chance on the coarse labels and 1% on the fine labels.
#
# `load_cifar100` downloads the archive from the authors' site the first time and checks its MD5 hash against the value they publish before it opens the files.
# The check matters because the files are Python pickles, and a tampered pickle can run code when it is loaded.
# The first download can be slow: the archive is 169 MB, and from the Toronto server we once saw a speed of about 75 KB/s, at which it takes more than half an hour.
# It is downloaded once; after that the data is read from `DATA_DIR / "downloads"`.

# %%
cifar = load_cifar100()

print("train images:", cifar.train_images.shape, cifar.train_images.dtype)
print("test images: ", cifar.test_images.shape, cifar.test_images.dtype)
print("fine classes:", len(cifar.fine_class_names), "| coarse classes:", len(cifar.coarse_class_names))

# %% [markdown]
# Images are stored as `uint8` arrays of shape `(N, 3, 32, 32)`: N images, 3 color channels, 32 x 32 pixels, values from 0 to 255.
# Here is the hierarchy, one row per superclass.
# The fine-to-coarse mapping is read from the training labels, and `load_cifar100` checks that every fine class belongs to exactly one superclass.

# %%
hierarchy = pd.DataFrame(
    {
        "coarse class": name.replace("_", " "),
        "fine classes": ", ".join(
            cifar.fine_class_names[fine].replace("_", " ")
            for fine in np.flatnonzero(cifar.coarse_label_of_fine_label == coarse)
        ),
    }
    for coarse, name in enumerate(cifar.coarse_class_names)
)
pd.set_option("display.max_colwidth", None)
hierarchy

# %% [markdown]
# Notice that the grouping is by meaning, not by looks: "large man-made outdoor things" contains a bridge, a road and a skyscraper, which share little.
# So the coarse task is not just the fine task with fewer, bigger classes.
#
# Now we look at the images. We draw 24 random training images with the title `fine class / coarse class`.
# This is also our first check that the data is read correctly: the pickles store each image as 3,072 bytes (the red plane, then green, then blue), and if our reshape were wrong, the pictures would look like noise or have wrong colors.
# So we check by eye that a picture matches its label.

# %%
sample_generator = np.random.default_rng(0)
sample_indices = sample_generator.choice(len(cifar.train_images), 24, replace=False)
sample_titles = [
    f"{cifar.fine_class_names[cifar.train_fine_labels[index]].replace('_', ' ')} /\n"
    f"{cifar.coarse_class_names[cifar.train_coarse_labels[index]].replace('_', ' ')}"
    for index in sample_indices
]
figure = show_image_grid(cifar.train_images[sample_indices], sample_titles, columns=6)
figure.subplots_adjust(hspace=0.45)  # a little room between a title and the picture above it

# %% [markdown]
# The images are tiny, and some are hard for a human too, but each one matches its label and the colors look natural.
# This low resolution is also the reason we chose CIFAR-100 for this tutorial: small images keep a training run short, so we can afford to repeat every experiment with several seeds.

# %% [markdown]
# ## SPLITS
#
# We need three sets of images, and each has a different job:
# - the **training set** is what the network learns from;
# - the **validation set** is what we use to compare models and choose between changes;
# - the **test set** is used once at the end of a chapter, to report how well the final model does on images it never influenced.
#
# CIFAR-100 comes with a training set (50,000) and a test set (10,000). The validation set must come out of the training set: if we chose models by looking at the test set, we would slowly fit our decisions to it, and its score would no longer be an honest estimate.
# So the test set waits until the end of a chapter.
#
# We take 50 images of each fine class out of the training set, which gives **5,000 validation images** and **45,000 training images**.
# The split is **stratified**: we take the same number of images from every class instead of drawing 5,000 images at random, so each class is equally present in the validation set and the coarse classes are balanced too (each has 5 fine classes, so 250 images).
# The split uses its own random generator with a fixed seed, so it is the same in every run and every chapter.

# %%
train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, validation_per_class=50, seed=0)

assert len(np.intersect1d(train_indices, validation_indices)) == 0  # no image in both sets

split_labels = {
    "train": (cifar.train_fine_labels[train_indices], cifar.train_coarse_labels[train_indices]),
    "validation": (cifar.train_fine_labels[validation_indices], cifar.train_coarse_labels[validation_indices]),
    "test": (cifar.test_fine_labels, cifar.test_coarse_labels),
}
rows = {}
for split_name, (fine_labels, coarse_labels) in split_labels.items():
    fine_counts = np.bincount(fine_labels, minlength=100)
    coarse_counts = np.bincount(coarse_labels, minlength=20)
    rows[split_name] = {
        "images": len(fine_labels),
        "per fine class (min-max)": f"{fine_counts.min()}-{fine_counts.max()}",
        "per coarse class (min-max)": f"{coarse_counts.min()}-{coarse_counts.max()}",
    }
pd.DataFrame(rows).T

# %% [markdown]
# Every class has exactly the same number of images in every split: the minimum equals the maximum in each column.
# This matters later: because the classes are balanced, plain accuracy is a fair metric and we do not need class weights.
#
# ### TWO KINDS OF NOISE
#
# Whenever two models score differently, the difference has two possible causes besides "one model is better". We keep them apart, because they behave differently.
#
# **1. Sampling error of the validation set.** The validation set is a sample of 5,000 images. If a model has a true accuracy $p$ on the kind of images CIFAR-100 contains, its score on a random sample of $n$ images varies around $p$ with the binomial standard error $\sqrt{p(1-p)/n}$.
# This is a statement about *one* model and one validation set. It limits how precisely we know the absolute accuracy.
# It shrinks when we compare two models on the *same* 5,000 images: the difference between the two scores depends only on the images where exactly one of the models is right.
# If the two models disagree on a fraction $d$ of the images, the standard error of the difference is about $\sqrt{d/n}$: for $n = 5{,}000$ that is 0.6 points for $d = 20\%$, instead of 1.0 point for two unrelated models.
# It does not vanish, so a difference of a point or less is weak evidence even if it passes the rule below.
# (Dietterich, 1998, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*, Neural Computation 10(7), 1895-1923, discusses tests built on this idea, such as McNemar's test, and notes that they do not measure the variation caused by the training itself: that is the second kind of noise.)
# This is why every model is scored on the same validation images.
#
# **2. Run-to-run variance of training.** Even for the same model and the same data, two runs give different scores because the random weight initialization, the order of the batches and the random augmentation differ.
# This noise is not removed by a larger validation set. We measure it by repeating every experiment with **3 seeds** (a seed fixes the random numbers of one run) and looking at the spread of the results.

# %%
#| label: ch0-sampling-error
validation_size = len(validation_indices)
for accuracy in (0.2, 0.5, 0.8):
    standard_error = math.sqrt(accuracy * (1 - accuracy) / validation_size)
    print(f"accuracy {accuracy:.0%}: standard error with {validation_size:,} images = {standard_error * 100:.2f} points")

print()
print(f"one validation image is worth {100 / validation_size:.2f} points here")

# %% [markdown]
# At 50% accuracy the standard error is about 0.7 points: with 5,000 images we cannot say that a model with 50.0% is better than one with 50.5% *in absolute terms*.
# Compare this with our old project, where 296 validation images made one image worth 0.34 points.
#
# ### THE RULE TO KEEP OR DROP A CHANGE
#
# In every chapter we compare the experiment *with* a change against the experiment *without* it, each with 3 seeds on the same validation images.
# For each label set we compute the difference of the mean validation accuracies and a threshold:
#
# $$\text{difference} = \text{mean}_{\text{new}} - \text{mean}_{\text{old}}, \qquad \text{threshold} = 2 \cdot s_{\text{pooled}}, \qquad s_{\text{pooled}} = \sqrt{\tfrac{s_{\text{new}}^2 + s_{\text{old}}^2}{2}},$$
#
# where `mean` is the mean validation accuracy over the seeds and $s$ is the **sample** standard deviation over the seeds (divided by $n-1$, which is what `ddof=1` means in NumPy and pandas, because 3 seeds are a small sample of all possible runs).
# The change is **better** on that label set if the difference is above the threshold, **worse** if it is below minus the threshold, and **the same** otherwise.
# We **keep the change if it is better on at least one label set and worse on none**; otherwise we drop it.
#
# This is a rule of thumb, not a statistical test. With 3 seeds the standard error of a difference of two means is $s\sqrt{2/3}$, about 0.82 $s$, so the threshold is about 2.45 standard errors. A $t$ test at the 5% level with 4 degrees of freedom would ask for 2.78.
# The cell below shows what that means in practice. It simulates many comparisons in which every run is the true accuracy plus normal noise with the same spread $s$ on both label sets, and counts how often the rule keeps the change.

# %%
#| label: ch0-rule-simulation
simulation_generator = np.random.default_rng(0)
trials = 200_000


def keep_rate(true_gain_in_spreads):
    # shape (trials, label sets, seeds); the noise has standard deviation 1, so the gain is in units of s
    new = simulation_generator.normal(true_gain_in_spreads, 1, (trials, 2, 3))
    old = simulation_generator.normal(0, 1, (trials, 2, 3))
    difference = new.mean(axis=2) - old.mean(axis=2)
    threshold = 2 * np.sqrt((new.var(axis=2, ddof=1) + old.var(axis=2, ddof=1)) / 2)
    better, worse = difference > threshold, difference < -threshold
    return (better.any(axis=1) & ~worse.any(axis=1)).mean()


for gain in (0, 1, 2):
    print(f"true gain of {gain} seed standard deviations on both label sets: kept {keep_rate(gain):.0%} of the time")

# %% [markdown]
# So the rule is not a guarantee in either direction.
# A change with no real effect still passes about 7 times in 100, and three seeds that happen to agree make the threshold very small.
# A real gain as large as the spread of the seeds is kept only about one time in three.
# With a seed spread near 1 point, which is what we will see, a real gain below 2–3 points is usually *not shown*: when the rule says "the same", read it as "not shown to help with 3 seeds", not as "does not help".
# We accept this because the rule is simple and the table of every step is always shown, so you can judge a borderline case yourself.
# A change that helps by less than the noise is not worth the extra complexity anyway.

# %% [markdown]
# ## NORMALIZATION
#
# Networks learn better when their inputs are on a similar scale, with an average near 0 and a spread near 1.
# For images this means subtracting from every color channel its mean and dividing by its standard deviation, computed over the dataset.
#
# We compute these two statistics **on the 45,000 training images only**.
# The validation and test images must not influence anything the model uses: otherwise a little information from the images we want to judge the model on would leak into the model. (Here the leak would be tiny, but the habit is the point.)
# `compute_channel_mean_and_std` works on the `[0, 1]` scale (pixels divided by 255) and accumulates in 64-bit floats for precision.

# %%
#| label: ch0-channel-statistics
mean, std = compute_channel_mean_and_std(cifar.train_images[train_indices])
print("channel mean (R, G, B):", np.round(mean, 4))
print("channel std  (R, G, B):", np.round(std, 4))

# %% [markdown]
# ### THE NORMALIZATION LAYER LIVES INSIDE THE MODEL
#
# The data loaders will deliver images scaled to `[0, 1]` and nothing else.
# The subtraction of the mean and the division by the standard deviation are done by the **first layer of the model**, a Keras `Normalization` layer that is given the statistics and has nothing to learn (Keras documentation, `keras.layers.Normalization`).
# `build_normalization_layer` creates it. In `channels_first` layout the channel axis is axis 1.
#
# Why inside the model? Because of a bug in the old project: we trained a ResNet-18 on images in `[0, 1]` and tested it with images normalized for ImageNet.
# The network saw one kind of input in training and another at test time. On the coarse labels we measured 81.8% on the validation set (the best epoch) and 74.2% on the test set, and the test images were prepared differently from the training images: without normalization in training, with ImageNet normalization at test time.
# The gap looked like overfitting; part of it, we do not know how much, was this mismatch.
# If the model owns its normalization, every image that goes in, whether from the training, validation or test set, passes through the same layer, and there is no second place where the preprocessing could differ.
# When we later use a pretrained ResNet, we give it the ImageNet statistics in the same kind of first layer.
#
# We check that the layer does what we expect. We feed it 5,000 images from each split, scaled to `[0, 1]`, and measure the mean and standard deviation of its output per channel.
# The Keras layer returns a PyTorch tensor on the GPU, so we convert the output to NumPy before we compute with it.

# %%
normalization_layer = build_normalization_layer(mean, std)

split_images = {
    "train": cifar.train_images[train_indices][:5000],
    "validation": cifar.train_images[validation_indices],
    "test": cifar.test_images[:5000],
}
for split_name, images in split_images.items():
    batch = torch.from_numpy(images).float() / 255
    normalized = keras.ops.convert_to_numpy(normalization_layer(batch))
    print(f"{split_name:>10}: mean {np.round(normalized.mean(axis=(0, 2, 3)), 3)}  std {np.round(normalized.std(axis=(0, 2, 3)), 3)}")

# %% [markdown]
# The output has a mean close to 0 and a standard deviation close to 1 in every channel. None of the three sets is exactly 0 and 1: the layer uses the statistics of all 45,000 training images, and every subset of 5,000 images has slightly different ones.
# The differences are small, and the same layer with the same numbers is applied to all three.

# %% [markdown]
# ## AUGMENTATION MECHANICS
#
# **Data augmentation** shows the network a slightly changed version of a training image each time the image is used: a cat that is flipped is still a cat.
# It acts as a source of extra, free training data and often reduces **overfitting** (a network that fits its training images very well but does worse on new ones).
# An **epoch** is one pass over all training images.
# In this chapter we only look at how it works; chapter 1 tests whether it helps (with the rule above).
#
# We use the usual CIFAR recipe, as in the CIFAR-10 experiments of He et al. (2016, section 4.2), *Deep Residual Learning for Image Recognition*: pad the image with 4 pixels on every side, then cut a random 32 x 32 crop out of the padded image or its horizontal flip.
# Our flip has probability 0.5 and our padding is black (torchvision's default); the paper does not state these two details. So a crop can contain a black border and the object appears shifted by up to 4 pixels.
# `standard_cifar_augmentation()` returns these two steps as `torchvision.transforms.v2` transforms.
#
# We apply the transform eight times to the same image. The first picture is the original.

# %%
torch.manual_seed(0)  # only so that the figure is always the same
example_index = 7
example_image = torch.from_numpy(cifar.train_images[example_index])
augment = build_training_transform(standard_cifar_augmentation())

versions = [example_image] + [(augment(example_image) * 255).round().to(torch.uint8) for _ in range(7)]
example_name = cifar.fine_class_names[cifar.train_fine_labels[example_index]]
figure = show_image_grid(
    torch.stack(versions), ["original"] + [f"{example_name}, try {number}" for number in range(1, 8)], columns=8)

# %% [markdown]
# Every try gives a different crop and, sometimes, a mirror image.
# Three things to remember about how this works in our code:
# - It happens **per image**, and every time the image is fetched from the dataset: in epoch 1 the network sees one version, in epoch 2 another.
# - It runs in the **loader workers**, which are separate CPU processes, while the GPU trains on the previous batch. Keras's `RandomCrop` layer (version 3.16) cuts the same window from every image of a batch, which is why we use torchvision here.
# - It is applied to **training images only**. Validation and test images pass through `build_evaluation_transform`, which only converts them to floats in `[0, 1]`.
#
# From here on, a "transform" is the whole chain: the augmentation steps (possibly none), then the conversion to `float32` in `[0, 1]`.

# %% [markdown]
# ## DATA LOADERS
#
# A PyTorch `DataLoader` takes a dataset and delivers it in batches. Our `LabeledImageDataset` holds all images in memory as one `uint8` tensor and applies the transform to one image at a time in `__getitem__`.
# Labels are **one-hot** vectors: a vector as long as the number of classes, with a 1 at the position of the true class and 0 everywhere else.
# We need them as vectors because later steps such as label smoothing change the label vector, which an integer cannot do.
#
# `build_datasets` returns the training, validation and test datasets for one label type. For this chapter the training transform has no augmentation (the empty list), as in the baseline of the next chapter.

# %%
training_transform = build_training_transform([])  # no augmentation
datasets_by_label_type = {
    label_type: build_datasets(cifar, label_type, train_indices, validation_indices, training_transform)
    for label_type in ("coarse", "fine")
}
for label_type, datasets in datasets_by_label_type.items():
    sizes = {name: len(dataset) for name, dataset in datasets.items()}
    print(f"{label_type:>6}: {datasets['train'].num_classes} classes, images per split: {sizes}")

# %% [markdown]
# `build_data_loaders` makes the three loaders. The choices:
# - **Batch size 128.** The weights are updated once per batch, so with 45,000 images an epoch is 351 updates.
#   A bigger batch gives a more accurate gradient (the direction in which the weights are changed) but fewer updates per epoch; we use 128 for every experiment, so that it is never a hidden change.
# - **The training loader shuffles** the images in a new order every epoch, and **drops the last incomplete batch** (`drop_last=True`), because a tiny batch gives noisy statistics to batch normalization (a layer, introduced in chapter 1, that computes statistics over each batch). The 45,000 images do not divide by 128, so each epoch leaves out the last 72 images of the shuffled order, a different 72 each time.
# - **Evaluation loaders do not shuffle and keep every image.** The score of a model must not depend on the order of the images or lose any.
# - **8 worker processes** load and augment the training batches in parallel with the GPU. The evaluation loaders use none (they do no augmentation, so workers would only cost memory, and workers that are not persistent would restart at every validation pass).
#   `pin_memory=True` puts batches in page-locked memory, which speeds up the copy to the GPU (PyTorch documentation, `torch.utils.data.DataLoader`).
#
# We build the loaders for the fine labels and look at one batch.
# We also time the start of the workers: the first batch of a training loader includes the start-up of the worker processes, later batches and later epochs do not, because the workers are kept alive (`persistent_workers=True`).

# %%
start = time.perf_counter()
loaders = build_data_loaders(datasets_by_label_type["fine"], batch_size=128, num_workers=8, seed=0)
batch_images, batch_labels = next(iter(loaders["train"]))
first_batch_seconds = time.perf_counter() - start

start = time.perf_counter()
next(iter(loaders["train"]))  # a second pass over the loader: the workers are already running
second_pass_seconds = time.perf_counter() - start

print(f"images: shape {tuple(batch_images.shape)}, dtype {batch_images.dtype}, "
      f"min {batch_images.min().item():.2f}, max {batch_images.max().item():.2f}")
print(f"labels: shape {tuple(batch_labels.shape)}, dtype {batch_labels.dtype}, "
      f"every row sums to 1: {bool((batch_labels.sum(dim=1) == 1).all())}")
print("updates per epoch:", len(loaders["train"]), "| batches in the validation loader:", len(loaders["validation"]))
print(f"time to the first batch, workers included: {first_batch_seconds:.2f} s")
print(f"time to the first batch of the second pass: {second_pass_seconds:.2f} s")
del loaders  # stops the worker processes

# %% [markdown]
# The images are `float32` in `[0, 1]` with the shape `(batch, 3, 32, 32)`, and each label is a one-hot vector of 100 numbers.
# The start of the workers costs the time printed above, once per run, which is small compared with the minutes a run takes.
#
# ### WHY THE DATASET CLASS LIVES IN THE PACKAGE
#
# The workers are started with **`forkserver`**, the default way Python 3.14 starts processes on Linux (Python documentation, `multiprocessing`, "Contexts and start methods").
# A helper process is started once, and it creates each worker from a clean state. The objects the worker needs (our dataset and its transform) are sent to it by **pickling**, Python's way of turning an object into bytes.
# Pickling a class that was defined in a notebook cell does not work, because the worker cannot find that class by name. This is why the dataset and the transforms are defined in the package `cnn_tutorial`, and why you should not write a lambda or a class for the workers in a cell.
#
# Two consequences:
# - **A plain Python script** (not a notebook) that builds loaders with workers must put its code under `if __name__ == "__main__":`. The `forkserver` imports the main script again, and without the guard that import tries to build the loaders again, so Python stops with `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`.
# - **The loaders are built fresh for every run** (`train_one_run` does it). A worker takes its random seed from the loader's generator when it starts, so a loader reused across runs would carry the augmentation randomness of the earlier runs, and the result of a seed would depend on what ran before it.

# %% [markdown]
# ## THE TRAINING HARNESS
#
# The harness is the function `run_experiment`. One call trains a model on **both label sets** with **every seed**, so for 3 seeds it makes 6 runs, and it returns an `ExperimentResult` that holds all of them.
# It replaces the `compile_and_train` of the old project, with these differences.
#
# **Factories instead of objects.** We do not pass a model, an optimizer or a list of callbacks. We pass functions that *build* them: `build_model(num_classes)`, `build_optimizer()` and `build_callbacks()` (callbacks are functions that Keras calls during training, such as early stopping).
# The harness calls them again for every run, so nothing leaks from one run to the next: no optimizer state, no counters of a learning-rate scheduler, no weights restored by early stopping.
# Models are built by a function of `num_classes` too, so the coarse (20 classes) and the fine (100 classes) models are built the same way, without cutting and re-attaching layers.
#
# **Seeds.** Every run is seeded with its seed: weight initialization, batch order and augmentation depend only on it, not on which other runs happened before.
# On a GPU the same seed gives the same run only up to small differences, not bit for bit: the GPU libraries pick different algorithms and add numbers in different orders.
# In a short run the differences stay small: with the tiny model below (3 epochs, 8 workers, the same seed trained twice) the final validation losses differed by a few thousandths.
# Over tens of epochs they grow, with or without batch normalization. The same seed trained twice for 20 epochs gave a final validation accuracy of 33.2% and 34.6% for a small network without batch normalization, and 52.1%, 52.2% and 49.9% (three times) for a larger one with it.
# This is part of the noise the 3 seeds measure.
# Forcing exact determinism would slow training down, and we do not need it, because of the cache below.
#
# **What is reported.** After training, the harness evaluates the **model it kept** on the validation set and stores that score. If a callback such as `EarlyStopping` restores the best weights, the kept model is the restored one.
# It never reports the best epoch of the history, which was the mistake of the old project: the best epoch is picked by looking at the validation set, so its score is too optimistic, and it is not even the model we would use.
# The accuracy of a run is therefore the accuracy of the model that could be used for the test set later.
#
# **The cache and the fingerprint.** Every run is saved in `DATA_DIR/runs/<experiment>/<label type>/seed_<n>/`: the history of every metric, a `result.json` and the weights.
# The run is written to a temporary folder and renamed at the end, so an interruption never leaves a result that looks finished.
# When a run with the same name exists, the harness does not train again: it returns the saved result. So a chapter can be executed again, or continued after an interruption, and finished runs are not repeated.
# To make sure the saved result belongs to what you asked for, every run stores a **fingerprint**: a hash of the model architecture, the optimizer and loss settings, the callbacks (including the source of a learning-rate schedule function), the number of epochs, the batch size, the augmentation, the training and validation images and labels, and whether workers are used.
# If you change any of these and call the same experiment name again, the harness **raises an error** instead of returning old numbers. Pass `retrain=True` to overwrite, or use a new name.
# Because of this, a finished experiment can always be reproduced from the disk exactly, even if a new training run would differ slightly.
#
# ### THE STARTING LOSS AS A SANITY CHECK
#
# Before we train, there is a check we repeat in every chapter. A network with random weights gives almost the same probability to every class, $1/K$ for $K$ classes, so its **categorical cross-entropy** loss (the average of $-\ln$ of the probability given to the true class) must be about $\ln K$ at the start: $\ln 20 \approx 3.0$ for the coarse labels and $\ln 100 \approx 4.6$ for the fine labels.
# If the first loss is far from this value, something is wrong before training even begins: wrong labels, wrong scaling of the inputs, or an output layer that is not a softmax (the function that turns the network's 20 or 100 outputs into probabilities that add up to 1).
#
# We build a tiny model for the demonstration of the tools: three convolution layers (with two max-pooling layers between them), a global average pooling and a dense output layer with softmax. Its first layer is the normalization layer from above.
# We evaluate the untrained model on one batch of the validation set.

# %%
def build_smoke_model(num_classes):
    return keras.Sequential([
        keras.Input((3, 32, 32)),
        build_normalization_layer(mean, std),
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


loss = keras.losses.CategoricalCrossentropy()
set_global_seed(0)
for label_type, datasets in datasets_by_label_type.items():
    num_classes = datasets["train"].num_classes
    validation_images, validation_labels = next(iter(torch.utils.data.DataLoader(datasets["validation"], batch_size=1000)))
    untrained_model = build_smoke_model(num_classes)
    with torch.no_grad():
        starting_loss = float(loss(validation_labels, untrained_model(validation_images)))
    print(f"{label_type:>6}: ln({num_classes}) = {math.log(num_classes):.2f} | loss of the untrained model = {starting_loss:.2f}")

# %% [markdown]
# The two numbers agree: the untrained model is "uniformly unsure", and we know the first epoch will start from there.
# (In the loss of a training run the first epoch is an average over many updates, so its value is already a bit lower than $\ln K$.)

# %% [markdown]
# ### A DEMONSTRATION OF THE TOOLS, NOT A RESULT
#
# Now we call `run_experiment` once, with the tiny model above, **2 epochs** and **1 seed** (`seeds=(0,)`), under the experiment name `00_smoke_test`.
# **This run is a demonstration of the tools. It is not a result, and its accuracy tells us nothing about CNNs.** We wrap the call in a function so we can call it twice.
#
# The cell below trains 2 epochs for each label set (the log lines are Keras's, one per epoch). Because the experiment is saved on disk, **if you execute the cell again it returns the saved result at once** without training.
# That is the cache at work.

# %%
def run_smoke_test(epochs=2):
    return run_experiment(
        experiment_name="00_smoke_test",
        build_model=build_smoke_model,
        build_optimizer=lambda: keras.optimizers.Adam(1e-3),
        loss=keras.losses.CategoricalCrossentropy(),
        build_callbacks=lambda: [],
        datasets_by_label_type=datasets_by_label_type,
        epochs=epochs,
        seeds=(0,),
    )


start = time.perf_counter()
smoke_result = run_smoke_test()
print(f"\nDEMONSTRATION OF THE TOOLS, NOT A RESULT: run_experiment took {time.perf_counter() - start:.1f} s")

# %% [markdown]
# We call the same experiment a second time. The harness finds the saved runs, checks that their fingerprints match, and returns them without training.
# Then we change the number of epochs, so the definition no longer matches the saved runs, and the harness refuses.

# %%
start = time.perf_counter()
run_smoke_test()
print(f"second call, from the cache: {time.perf_counter() - start:.1f} s")

try:
    run_smoke_test(epochs=3)
except ValueError as error:
    print("\nValueError:", error)

# %% [markdown]
# The second call returns almost at once, because nothing is trained. The harness still builds the model and computes the fingerprint, which takes a moment.
# The call with 3 epochs raises an error: the saved runs were made with 2 epochs, and the harness will not return them as if they were what you asked for.
#
# Here is what the harness wrote to disk for one run.

# %%
run_folder = DATA_DIR / "runs" / "00_smoke_test"
for path in sorted(run_folder.rglob("*")):
    if path.is_file():
        print(path.relative_to(run_folder), f"({path.stat().st_size:,} bytes)")

# %% [markdown]
# `history.json` has every metric of every epoch, `result.json` the final validation score of the kept model, the number of epochs, the median seconds per epoch, the parameter count, the library versions and the date, and `model.weights.h5` the weights (Keras requires this file ending for weights files).
#
# Now the plots. `plot_training_curves` draws the layout of the old project: coarse and fine labels in the rows, accuracy and loss in the columns, training and validation in each plot.
# With several seeds each curve is the **mean over the seeds** with a shaded band from the lowest to the highest seed, and the title shows the final validation accuracy as mean ± standard deviation over the seeds.
# With one seed, as here, the title says so instead of showing a standard deviation, which does not exist for a single number.
# The function returns the figure, so we store it in a variable; if the last line of a cell were the bare figure, the notebook would show it twice.

# %%
figure = plot_training_curves(smoke_result)

# %% [markdown]
# Both accuracies rise and both losses fall, as they should, and the lines are straight because there are only two points.
# One detail is worth knowing: the validation curve is *better* than the training curve here. This is not a bug. Keras reports the training metrics as an average over all updates of the epoch, while the weights were still improving, and measures the validation metrics once at the end of the epoch with the final weights of that epoch.
# Do not read this as "the model generalizes better than it fits": it is a side effect of how the numbers are taken, and it usually shrinks as the learning slows down.

# %% [markdown]
# `summarize_experiments` makes the table that grows through every chapter: one row per experiment with the mean and standard deviation of the validation accuracy for both label sets, the number of parameters and the seconds per epoch.
# The standard deviation is `NaN` here, because we used one seed. The accuracies are fractions between 0 and 1.
# If you delete the folder `DATA_DIR/runs/00_smoke_test` and execute the chapter again, your numbers will differ slightly from ours, in the third decimal of the accuracy or the loss for this 2-epoch run (and by more for long runs): as said above, the same seed does not give the same run bit for bit on a GPU.
# This is also why the cache matters: it keeps the one run we looked at.

# %%
summarize_experiments([smoke_result]).round(4)

# %% [markdown]
# Finally, the time. Each run stores the **median seconds per epoch** (training plus the validation pass), which is what we need to estimate the cost of the next chapter. With only 2 epochs the median is the mean of the two, so here the first epoch, which pays for the start of the workers, is included; in a run with many epochs the median hides it.

# %%
for label_type in ("coarse", "fine"):
    seconds = smoke_result.runs_for(label_type)[0].median_seconds_per_epoch
    print(f"DEMONSTRATION ONLY ({label_type} labels, tiny model, 2 epochs): median {seconds:.2f} s per epoch")

# %% [markdown]
# These times belong to the tiny model, so they are not an estimate for the real ones, which are larger.
# To plan a chapter we estimate its cost with a simple formula, for each step:
#
# cost of a step = seconds per epoch × epochs × 6 runs (3 seeds × 2 label sets)
#
# and the cost of the chapter is the sum over its steps. Chapter 1 measures the seconds per epoch of the first real model.

# %% [markdown]
# ## WHAT WE HAVE
#
# - **Data:** CIFAR-100 with 45,000 training, 5,000 validation and 10,000 test images, balanced in every class and split. The test set stays closed until the end of a chapter.
# - **A fair comparison:** 3 seeds on the same validation images, and the rule to keep a change only if the difference of the means is larger than twice the pooled standard deviation of the seeds.
# - **Normalization** by a layer inside the model, with statistics of the training split only, so training and test images are always treated the same.
# - **Augmentation** as a list of per-image transforms, which runs in the loader workers and which we have not yet used.
# - **A harness** that trains on both label sets, reports the kept model and not the best epoch, saves every run and refuses to return results that no longer match their definition.
#
# In chapter 1 we use all of this to build a CNN from scratch, one change at a time.

# %% [markdown]
# ## SAVED NUMBERS
#
# The numbers of the rule simulation and of the sampling error are saved to a small CSV file in `book/data/`, which the book pages read.
# The simulation is run again from the same seed, so it gives the numbers printed above.

# %%
#| label: ch0-save-results
from pathlib import Path

BOOK_DATA = Path("book/data") if Path("book").exists() else Path("../book/data")
BOOK_DATA.mkdir(parents=True, exist_ok=True)
simulation_generator = np.random.default_rng(0)  # the same seed as above: the same numbers
rows = [{"quantity": "keep_rate", "setting": gain, "value": round(100 * keep_rate(gain), 1)} for gain in (0, 1, 2)]
rows += [{"quantity": "standard_error_points", "setting": accuracy,
          "value": round(100 * math.sqrt(accuracy * (1 - accuracy) / validation_size), 2)} for accuracy in (0.2, 0.5, 0.8)]
rows += [{"quantity": "validation_images", "setting": 0, "value": validation_size},
         {"quantity": "trials", "setting": 0, "value": trials}]
pd.DataFrame(rows).to_csv(BOOK_DATA / "ch0_simulation.csv", index=False)
print(pd.DataFrame(rows))
