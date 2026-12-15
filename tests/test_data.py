import numpy as np
import pytest
import torch

from cnn_tutorial.data import (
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
def test_dataset_item_has_right_shape_range_and_one_hot_label(cifar, split, label_type, num_classes):
    datasets = build_datasets(cifar, label_type, *split, build_training_transform([]))
    assert [len(datasets[name]) for name in ("train", "validation", "test")] == [45000, 5000, 10000]
    image, label = datasets["test"][0]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert 0 <= image.min() and image.max() <= 1
    assert label.shape == (num_classes,) and label.sum() == 1 and label.dtype == torch.float32


def test_unknown_label_type_is_rejected(cifar, split):
    with pytest.raises(ValueError):
        build_datasets(cifar, "medium", *split, build_training_transform([]))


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
