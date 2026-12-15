import pickle

import numpy as np
import pytest
import torch
from torchvision.transforms import v2

from cnn_tutorial.data import (
    Cutout,
    LabeledImageDataset,
    _CollateWithBatchTransform,
    build_data_loaders,
    build_datasets,
    build_normalization_layer,
    build_training_transform,
    compute_channel_mean_and_std,
    load_cifar100,
    split_train_validation,
    standard_cifar_augmentation,
)

# Commonly quoted CIFAR-100 training statistics (all 50,000 images).
KNOWN_MEAN = (0.5071, 0.4865, 0.4409)
KNOWN_STD = (0.2673, 0.2564, 0.2762)


@pytest.fixture(scope="module")
def cifar():
    return load_cifar100()  # real data, downloaded on the first run and cached


@pytest.fixture(scope="module")
def split(cifar):
    return split_train_validation(cifar.train_fine_labels)


def test_shapes_dtypes_and_class_names(cifar):
    assert cifar.train_images.shape == (50000, 3, 32, 32)
    assert cifar.test_images.shape == (10000, 3, 32, 32)
    assert cifar.train_images.dtype == np.uint8
    assert cifar.train_fine_labels.dtype == np.int64
    assert len(cifar.fine_class_names) == 100
    assert len(cifar.coarse_class_names) == 20
    assert np.array_equal(np.bincount(cifar.train_fine_labels), np.full(100, 500))


def test_fine_to_coarse_mapping_is_consistent_on_train_and_test(cifar):
    mapping = cifar.coarse_label_of_fine_label
    assert np.array_equal(mapping[cifar.train_fine_labels], cifar.train_coarse_labels)
    assert np.array_equal(mapping[cifar.test_fine_labels], cifar.test_coarse_labels)


def test_split_is_stratified_disjoint_sorted_and_deterministic(cifar, split):
    train_indices, validation_indices = split
    assert (len(train_indices), len(validation_indices)) == (45000, 5000)
    assert len(np.intersect1d(train_indices, validation_indices)) == 0
    assert np.all(np.diff(validation_indices) > 0) and np.all(np.diff(train_indices) > 0)
    per_class = np.bincount(cifar.train_fine_labels[validation_indices], minlength=100)
    assert np.all(per_class == 50)
    again = split_train_validation(cifar.train_fine_labels)
    assert np.array_equal(again[1], validation_indices)
    assert not np.array_equal(split_train_validation(cifar.train_fine_labels, seed=1)[1], validation_indices)


def test_channel_statistics_are_close_to_the_known_values(cifar, split):
    mean, std = compute_channel_mean_and_std(cifar.train_images[split[0]])
    assert np.allclose(mean, KNOWN_MEAN, atol=0.002)
    assert np.allclose(std, KNOWN_STD, atol=0.002)


def test_normalization_layer_standardizes_a_channels_first_batch(cifar, split):
    images = cifar.train_images[split[0]][:2000]
    mean, std = compute_channel_mean_and_std(images)
    batch = torch.from_numpy(images).float() / 255
    output = np.asarray(build_normalization_layer(mean, std)(batch).cpu())
    assert output.shape == batch.shape
    assert np.allclose(output.mean(axis=(0, 2, 3)), 0, atol=1e-4)
    assert np.allclose(output.std(axis=(0, 2, 3)), 1, atol=1e-4)


@pytest.mark.parametrize("label_type, num_classes", [("coarse", 20), ("fine", 100)])
def test_dataset_items_match_the_source_data(cifar, split, label_type, num_classes):
    train_indices, validation_indices = split
    datasets = build_datasets(cifar, label_type, *split, build_training_transform([]))
    sources = {  # dataset name: (source images, source labels, index of each item in them)
        "train": (cifar.train_images, getattr(cifar, f"train_{label_type}_labels"), train_indices),
        "validation": (cifar.train_images, getattr(cifar, f"train_{label_type}_labels"), validation_indices),
        "test": (cifar.test_images, getattr(cifar, f"test_{label_type}_labels"), np.arange(10000)),
    }
    for name, (images, labels, indices) in sources.items():
        assert len(datasets[name]) == len(indices)
        for item in (0, 1, 123, len(indices) - 1):
            image, label = datasets[name][item]
            assert image.shape == (3, 32, 32) and image.dtype == torch.float32
            assert np.array_equal((image * 255).round().byte().numpy(), images[indices[item]])
            assert label.shape == (num_classes,) and label.dtype == torch.float32
            assert label.argmax() == labels[indices[item]] and label.sum() == 1


def test_only_the_training_dataset_augments(cifar, split):
    datasets = build_datasets(
        cifar, "fine", *split, build_training_transform(standard_cifar_augmentation()))
    items = range(10)
    differs = {name: any(not torch.equal(datasets[name][item][0], datasets[name][item][0]) for item in items)
               for name in datasets}
    assert differs == {"train": True, "validation": False, "test": False}


def test_unknown_label_type_is_rejected(cifar, split):
    with pytest.raises(ValueError):
        build_datasets(cifar, "medium", *split, build_training_transform([]))


def test_split_with_too_many_validation_images_per_class_is_rejected(cifar):
    with pytest.raises(ValueError, match="Class 0 has 500 images"):
        split_train_validation(cifar.train_fine_labels, validation_per_class=500)


def test_loader_with_fewer_training_images_than_the_batch_size_is_rejected(cifar, split):
    datasets = build_datasets(cifar, "fine", *split, build_training_transform([]))
    with pytest.raises(ValueError, match="batch_size"):
        build_data_loaders(datasets, batch_size=45001, num_workers=0)


def test_loaders_with_the_same_seed_give_the_same_first_augmented_batch(cifar, split):
    datasets = build_datasets(
        cifar, "fine", *split, build_training_transform(standard_cifar_augmentation()))

    def first_batch(seed):
        loaders = build_data_loaders(datasets, batch_size=64, num_workers=2, seed=seed)
        return next(iter(loaders["train"]))

    (images_a, labels_a), (images_b, labels_b) = first_batch(0), first_batch(0)
    assert images_a.shape == (64, 3, 32, 32) and labels_a.shape == (64, 100)
    assert torch.equal(images_a, images_b) and torch.equal(labels_a, labels_b)
    assert not torch.equal(images_a, first_batch(1)[0])


def test_cutout_paints_a_clipped_square_of_the_given_colour_and_has_a_repr():
    cutout = Cutout(side=8, fill=(0.2, 0.5, 0.8))
    image = torch.ones(3, 32, 32)
    sizes = set()
    for _ in range(200):
        out = cutout(image)
        painted = (out != 1).any(dim=0)
        rows, columns = painted.any(dim=1).sum().item(), painted.any(dim=0).sum().item()
        assert painted.sum() == rows * columns and rows <= 8 and columns <= 8  # one rectangle, at most 8 x 8
        assert torch.equal(out[:, painted], torch.tensor([0.2, 0.5, 0.8]).reshape(3, 1).expand(3, rows * columns))
        sizes.add((rows, columns))
    assert (8, 8) in sizes and any(rows < 8 or columns < 8 for rows, columns in sizes)  # whole squares and clipped ones
    assert image.eq(1).all()  # the input is not modified
    assert repr(cutout) == "Cutout(side=8, fill=(0.2, 0.5, 0.8))"
    assert (Cutout(32, 0.5)(image) == 0.5).sum() >= 3 * 16 * 16  # the centre is inside: at least a quarter is painted


@pytest.mark.parametrize("batch_transform", [v2.MixUp(alpha=1.0, num_classes=6), v2.CutMix(alpha=1.0, num_classes=6)])
def test_batch_transform_collate_gives_soft_labels_and_is_picklable(batch_transform):
    torch.manual_seed(0)  # CutMix can draw a box that mixes nothing
    dataset = LabeledImageDataset(
        torch.randint(0, 256, (16, 3, 8, 8), dtype=torch.uint8), torch.arange(16) % 6, 6, v2.ToDtype(torch.float32, scale=True))
    collate = pickle.loads(pickle.dumps(_CollateWithBatchTransform(batch_transform)))  # forkserver pickles it
    images, labels = collate([dataset[index] for index in range(8)])
    assert images.shape == (8, 3, 8, 8) and labels.shape == (8, 6) and labels.dtype == torch.float32
    assert torch.allclose(labels.sum(dim=1), torch.ones(8))
    assert ((labels > 0) & (labels < 1)).any()  # something was mixed
    loaders = build_data_loaders(
        {"train": dataset, "validation": dataset, "test": dataset}, batch_size=8, num_workers=0, batch_transform=batch_transform)
    assert next(iter(loaders["train"]))[1].shape == (8, 6)
    assert next(iter(loaders["validation"]))[1].eq(0).sum() == 8 * 5  # evaluation loaders: plain one-hot labels
