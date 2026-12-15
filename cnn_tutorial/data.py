"""CIFAR-100: download, splits, statistics, transforms, datasets and data loaders."""

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import keras
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate
from torchvision.transforms import v2

import cnn_tutorial  # noqa: F401  (sets up the backend and the image data format)

# `or`, so an empty variable means the default; resolve(), so a relative value cannot silently depend on the cwd later.
DATA_DIR = Path(os.environ.get("CNN_TUTORIAL_DATA_DIR") or "~/data/cnn-tutorial").expanduser().resolve()

CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
# Published on https://www.cs.toronto.edu/~kriz/cifar.html
CIFAR100_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"


@dataclass(frozen=True)
class Cifar100:
    """The CIFAR-100 images and both label sets.

    Attributes:
        train_images, test_images: uint8 arrays of shape (N, 3, 32, 32), channels first
            (50,000 and 10,000 images).
        train_fine_labels, test_fine_labels: int64 arrays with the fine class (0-99) of every image.
        train_coarse_labels, test_coarse_labels: int64 arrays with the superclass (0-19) of every image.
        fine_class_names, coarse_class_names: The 100 and the 20 class names, indexed by label.
        coarse_label_of_fine_label: int64 array of 100 entries; entry `f` is the superclass of
            fine class `f`.
    """

    train_images: np.ndarray
    test_images: np.ndarray
    train_fine_labels: np.ndarray
    train_coarse_labels: np.ndarray
    test_fine_labels: np.ndarray
    test_coarse_labels: np.ndarray
    fine_class_names: list[str]
    coarse_class_names: list[str]
    coarse_label_of_fine_label: np.ndarray


def load_cifar100(data_dir: Path = DATA_DIR) -> Cifar100:
    """Download CIFAR-100 into `data_dir / "downloads"` (once) and load it.

    Args:
        data_dir: Folder whose `downloads` subfolder holds the archive; created if missing.

    Returns:
        The images, labels and class names as a `Cifar100`.
    """
    # Keras get_file silently falls back to /tmp/.keras when the cache folder does not exist.
    (data_dir / "downloads").mkdir(parents=True, exist_ok=True)
    # get_file checks the md5 of the archive before extracting it. That matters because
    # the files are pickles, and unpickling a tampered file can run arbitrary code.
    # With extract=True and a name without extension, fname is the extraction folder.
    extracted_dir = keras.utils.get_file(
        fname="cifar-100-python",
        origin=CIFAR100_URL,
        file_hash=CIFAR100_MD5,
        extract=True,
        cache_dir=data_dir,
        cache_subdir="downloads",
    )
    pickle_dir = Path(extracted_dir) / "cifar-100-python"

    def read_pickle(name: str) -> dict:
        with open(pickle_dir / name, "rb") as file:
            return pickle.load(file, encoding="bytes")  # keys are bytes, e.g. b"fine_labels"

    train, test, meta = read_pickle("train"), read_pickle("test"), read_pickle("meta")

    def to_images(split: dict) -> np.ndarray:
        # Each image is 3072 bytes: the red plane, then green, then blue (channels first).
        return split[b"data"].reshape(-1, 3, 32, 32)

    train_fine_labels = np.array(train[b"fine_labels"], dtype=np.int64)
    train_coarse_labels = np.array(train[b"coarse_labels"], dtype=np.int64)
    coarse_label_of_fine_label = np.zeros(100, dtype=np.int64)
    coarse_label_of_fine_label[train_fine_labels] = train_coarse_labels
    assert np.array_equal(coarse_label_of_fine_label[train_fine_labels], train_coarse_labels), (
        "a fine class belongs to more than one superclass"
    )

    return Cifar100(
        train_images=to_images(train),
        test_images=to_images(test),
        train_fine_labels=train_fine_labels,
        train_coarse_labels=train_coarse_labels,
        test_fine_labels=np.array(test[b"fine_labels"], dtype=np.int64),
        test_coarse_labels=np.array(test[b"coarse_labels"], dtype=np.int64),
        fine_class_names=[name.decode() for name in meta[b"fine_label_names"]],
        coarse_class_names=[name.decode() for name in meta[b"coarse_label_names"]],
        coarse_label_of_fine_label=coarse_label_of_fine_label,
    )


def split_train_validation(
    fine_labels: np.ndarray, validation_per_class: int = 50, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out the same number of images of every fine class for validation.

    Stratifying by fine label also balances the coarse classes. The split uses its own
    random generator, so it does not depend on the global seed.

    Args:
        fine_labels: Fine label of every training image.
        validation_per_class: Validation images taken from each fine class.
        seed: Seed of the split.

    Returns:
        Sorted `(train_indices, validation_indices)`, disjoint.
    """
    labels, counts = np.unique(fine_labels, return_counts=True)
    smallest_class = counts.argmin()
    if validation_per_class >= counts[smallest_class]:
        raise ValueError(
            f"Class {labels[smallest_class]} has {counts[smallest_class]} images: cannot hold out "
            f"{validation_per_class} of them and keep some for training."
        )
    generator = np.random.default_rng(seed)
    validation_indices = np.concatenate(
        [
            generator.choice(np.flatnonzero(fine_labels == label), validation_per_class, replace=False)
            for label in np.unique(fine_labels)
        ]
    )
    validation_indices.sort()
    train_indices = np.setdiff1d(np.arange(len(fine_labels)), validation_indices)
    return train_indices, validation_indices


def compute_channel_mean_and_std(images_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation of images, on the [0, 1] scale.

    Call it on the training-split images only: the validation and test images must not
    influence anything the model learns.

    Args:
        images_uint8: uint8 array of shape (N, 3, H, W).

    Returns:
        `(mean, std)`, two float64 arrays of 3 values (red, green, blue).
    """
    pixels = images_uint8.astype(np.float64) / 255
    return pixels.mean(axis=(0, 2, 3)), pixels.std(axis=(0, 2, 3))


def build_normalization_layer(mean: np.ndarray, std: np.ndarray) -> keras.layers.Normalization:
    """A Keras layer that standardizes channels-first images with fixed statistics.

    The model, not the loader, owns normalization, so training and test images always get
    the same treatment. Put this layer first in a model.

    Args:
        mean: Per-channel mean on the [0, 1] scale.
        std: Per-channel standard deviation on the [0, 1] scale.

    Returns:
        A `Normalization` layer over axis 1 (channels), with nothing to learn.
    """
    return keras.layers.Normalization(axis=1, mean=mean, variance=np.square(std))


def standard_cifar_augmentation() -> list:
    """The usual CIFAR augmentation (He et al. 2016, "Deep Residual Learning for Image Recognition").

    Pads the image with 4 px on every side, takes a random 32 x 32 crop, then flips it
    horizontally with probability 0.5.

    Returns:
        A list of torchvision v2 transforms for `build_training_transform`.
    """
    return [v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip()]


def build_training_transform(augmentation_steps: list) -> v2.Compose:
    """Augmentation followed by the conversion to float32 in [0, 1].

    Args:
        augmentation_steps: torchvision v2 transforms for a uint8 CHW tensor; empty for none.

    Returns:
        A transform from a uint8 CHW tensor to a float32 CHW tensor in [0, 1].
    """
    return v2.Compose([*augmentation_steps, v2.ToDtype(torch.float32, scale=True)])


class Cutout:
    """Cutout (DeVries & Taylor 2017, section 3.2): paint one square of the image with a fixed colour.

    The square's centre is uniform over the whole image, so near the border part of the square
    falls outside and is clipped (the paper found this clipping important). Put it after
    `v2.ToDtype` in the augmentation, so the image is a float tensor in [0, 1]. It lives in the
    package because `forkserver` workers pickle the transform.

    Args:
        side: Side of the square in pixels.
        fill: Colour of the square on the [0, 1] scale: one number, or one per channel (e.g. the
            channel means, which are zero after the model's normalization).
    """

    def __init__(self, side: int, fill: float | tuple[float, ...] = 0.0):
        self.side = side
        self.fill = fill

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Return a copy of a float (C, H, W) image with the square painted."""
        height, width = image.shape[-2:]
        top = int(torch.randint(height, ())) - self.side // 2
        left = int(torch.randint(width, ())) - self.side // 2
        image = image.clone()
        fill = torch.as_tensor(self.fill, dtype=image.dtype).reshape(-1, 1, 1)  # one number or one per channel
        image[:, max(top, 0):top + self.side, max(left, 0):left + self.side] = fill
        return image

    def __repr__(self) -> str:
        return f"Cutout(side={self.side}, fill={self.fill})"


def build_evaluation_transform() -> v2.Compose:
    """The conversion to float32 in [0, 1] and nothing else (no augmentation).

    Returns:
        A transform from a uint8 CHW tensor to a float32 CHW tensor in [0, 1].
    """
    return build_training_transform([])


class LabeledImageDataset(Dataset):
    """Images and one-hot labels, transformed one image at a time.

    Labels are one-hot (not integers) because label smoothing, MixUp and CutMix need them.
    The class lives in the package because DataLoader workers are started with `forkserver`,
    which pickles the dataset and the transform: a class defined in a notebook cell cannot
    be pickled that way.

    Args:
        images: uint8 tensor of shape (N, 3, H, W).
        labels: int64 tensor of N class labels.
        num_classes: Number of classes (not guessed from the labels, which might miss some).
        transform: Applied to each image when it is fetched.
    """

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, num_classes: int, transform: Callable):
        self.images = images
        self.labels = labels
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one image and its label.

        The transform runs here, each time the image is fetched, so a random augmentation
        gives a different result at every epoch.

        Args:
            index: Position of the image.

        Returns:
            The transformed image (the transform decides dtype and shape; with the transforms of
            this package float32 in [0, 1]) and its one-hot label as a float32 vector of
            length `num_classes`.
        """
        one_hot_label = torch.nn.functional.one_hot(self.labels[index], self.num_classes).float()
        return self.transform(self.images[index]), one_hot_label


def build_datasets(
    cifar: Cifar100,
    label_type: str,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    training_transform: Callable,
) -> dict[str, LabeledImageDataset]:
    """The train, validation and test datasets for one label set.

    Args:
        cifar: The loaded data.
        label_type: "coarse" (20 classes) or "fine" (100 classes).
        train_indices: Training-set images used for training.
        validation_indices: Training-set images held out for validation.
        training_transform: Transform of the training images (see `build_training_transform`).
            Validation and test images always get the evaluation transform.

    Returns:
        A dict with the keys "train", "validation" and "test".
    """
    if label_type == "coarse":
        train_labels, test_labels, class_names = (
            cifar.train_coarse_labels, cifar.test_coarse_labels, cifar.coarse_class_names)
    elif label_type == "fine":
        train_labels, test_labels, class_names = (
            cifar.train_fine_labels, cifar.test_fine_labels, cifar.fine_class_names)
    else:
        raise ValueError(f"label_type must be 'coarse' or 'fine', not {label_type!r}")

    evaluation_transform = build_evaluation_transform()

    def make_dataset(images: np.ndarray, labels: np.ndarray, transform: Callable) -> LabeledImageDataset:
        return LabeledImageDataset(
            torch.from_numpy(images), torch.from_numpy(labels), len(class_names), transform)

    return {
        "train": make_dataset(
            cifar.train_images[train_indices], train_labels[train_indices], training_transform),
        "validation": make_dataset(
            cifar.train_images[validation_indices], train_labels[validation_indices],
            evaluation_transform),
        "test": make_dataset(cifar.test_images, test_labels, evaluation_transform),
    }


class _CollateWithBatchTransform:
    """Default collation, then a batch transform such as MixUp or CutMix on the one-hot labels.

    A module-level class, not a closure, so `forkserver` workers can pickle it.
    """

    def __init__(self, batch_transform: Callable):
        self.batch_transform = batch_transform

    def __call__(self, batch: list) -> tuple[torch.Tensor, torch.Tensor]:
        images, labels = default_collate(batch)
        images, labels = self.batch_transform(images, labels)
        return images, labels.float()  # soft labels, float32


def build_data_loaders(
    datasets: dict[str, LabeledImageDataset], batch_size: int = 128, num_workers: int = 8,
    seed: int = 0, batch_transform: Callable | None = None,
) -> dict[str, DataLoader]:
    """Data loaders for the train, validation and test datasets.

    Build them fresh for every run: a worker takes its random seed from the generator only
    when it starts, so a loader reused across runs would carry on the augmentation
    randomness of the earlier runs.

    The same seed gives the same batches only for the same `num_workers`. Without workers
    (`num_workers=0`) the augmentation randomness comes from the global random state, which
    `set_global_seed` sets from the run seed. With workers it comes from the loader's generator,
    but each worker gets its own seed and its own share of the batches, so the augmentations
    (and the batch transform's mixing) differ between worker counts: use the same count (a
    different count is a different run, though not a better one).

    Args:
        datasets: The dict from `build_datasets`.
        batch_size: Images per batch.
        num_workers: Worker processes of the training loader. Evaluation loaders use none:
            they do no augmentation, and workers that are not persistent would restart at every validation pass.
        seed: Seed of the training loader's shuffling and augmentation.
        batch_transform: Optional function `(images, labels) -> (images, labels)` applied to every
            training batch after the default collation, e.g. `v2.MixUp(alpha=1.0, num_classes=K)` or
            `v2.CutMix(...)`. It receives the float images and the one-hot labels of shape (B, K);
            the labels it returns are float32 soft labels. Validation and test loaders never use it.

    Returns:
        A dict with the same keys as `datasets`. The training loader shuffles and drops the
        last incomplete batch (a tiny batch hurts batch norm); the others keep every image.
    """
    if len(datasets["train"]) < batch_size:
        raise ValueError(
            f"batch_size {batch_size} is larger than the {len(datasets['train'])} training images, "
            "so the training loader (which drops the last incomplete batch) would have no batches."
        )
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=None if batch_transform is None else _CollateWithBatchTransform(batch_transform),
        persistent_workers=num_workers > 0,
        multiprocessing_context="forkserver" if num_workers > 0 else None,
    )
    loaders = {"train": train_loader}
    for name in ("validation", "test"):
        loaders[name] = DataLoader(datasets[name], batch_size=batch_size, num_workers=0)
    return loaders
