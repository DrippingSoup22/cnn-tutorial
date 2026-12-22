import cnn_tutorial  # sets the Keras backend: must come before importing keras
import keras
import numpy as np
import pytest

from cnn_tutorial.transfer import ImageNetPreprocessing, build_resnet50_classifier, two_speed_optimizer

SIZE = 32  # the smallest size ResNet-50 accepts: the tests only look at structure and movement
RNG = np.random.default_rng(0)
IMAGES = RNG.random((8, 3, 32, 32), dtype=np.float32)
LABELS = np.eye(5, dtype=np.float32)[RNG.integers(0, 5, 8)]


def build(mode, precision="float32", pretrained=False):
    keras.backend.clear_session()
    return build_resnet50_classifier(5, SIZE, pretrained, mode, precision)


def backbone_of(model):
    return next(layer for layer in model.layers if isinstance(layer, keras.Model))


def batch_norm_of(model):
    return next(layer for layer in backbone_of(model).layers if isinstance(layer, keras.layers.BatchNormalization))


def test_preprocessing_matches_keras_caffe_mode():
    expected = keras.applications.resnet.preprocess_input(IMAGES * 255.0, data_format="channels_first")
    np.testing.assert_allclose(keras.ops.convert_to_numpy(ImageNetPreprocessing()(IMAGES)), expected, atol=1e-3)


def test_frozen_backbone_trains_only_the_head():
    model = build("frozen")
    assert {variable.path.split("/")[0] for variable in model.trainable_variables} == {"head"}


def test_batch_norm_statistics_move_only_in_training_mode():
    moved = {}
    for mode in ("frozen", "inference", "training"):
        model = build(mode)
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy")
        batch_norm = batch_norm_of(model)
        before = [keras.ops.convert_to_numpy(batch_norm.moving_mean).copy(), keras.ops.convert_to_numpy(batch_norm.beta).copy()]
        model.train_on_batch(IMAGES, LABELS)
        moved[mode] = (not np.allclose(before[0], keras.ops.convert_to_numpy(batch_norm.moving_mean)),
                       not np.allclose(before[1], keras.ops.convert_to_numpy(batch_norm.beta)))
    # (statistics moved, beta moved)
    assert moved == {"frozen": (False, False), "inference": (False, True), "training": (True, True)}


def test_names_tell_the_weights_source_and_the_mode():
    assert "imagenet" in build("frozen", pretrained=True).name and "random" in build("frozen").name
    assert build("frozen").to_json() != build("inference").to_json() != build("training").to_json()


def test_dtype_policy_is_set_inside_the_builder_and_restored():
    assert keras.config.dtype_policy().name == "float32"
    model = build("inference", precision="mixed_bfloat16")
    assert keras.config.dtype_policy().name == "float32"  # restored
    assert backbone_of(model).dtype_policy.name == "mixed_bfloat16"
    assert model.get_layer("head").dtype_policy.name == "float32" and model.output.dtype == "float32"


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="backbone_mode"):
        build("half")


def test_two_speed_optimizer_moves_head_and_backbone_at_different_rates():
    model = build("training")
    optimizer = two_speed_optimizer(keras.optimizers.Adam(1e-5, name="backbone"), keras.optimizers.Adam(1e-3, name="head"))
    model.compile(optimizer=optimizer, loss="categorical_crossentropy")
    backbone_variable, head_variable = model.trainable_variables[0], model.get_layer("head").kernel
    before = [keras.ops.convert_to_numpy(variable).copy() for variable in (backbone_variable, head_variable)]
    model.train_on_batch(IMAGES, LABELS)
    backbone_step, head_step = (
        np.abs(keras.ops.convert_to_numpy(variable) - old).max() for variable, old in zip((backbone_variable, head_variable), before))
    assert backbone_step > 0 and head_step / backbone_step == pytest.approx(100, rel=0.05)  # Adam's first step is about the rate
    assert [int(sub.iterations) for sub in optimizer.optimizers] == [1, 1]  # both schedules advance
