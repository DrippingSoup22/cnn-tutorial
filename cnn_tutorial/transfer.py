"""Transfer learning: a ResNet-50 classifier on CIFAR images (pretrained or not) and an optimizer with two speeds."""

import contextlib

import keras

IMAGENET_BGR_MEANS = (103.939, 116.779, 123.68)  # per-channel means of ImageNet that ResNet-50's weights expect removed
BACKBONE_MODES = ("frozen", "inference", "training")


class ImageNetPreprocessing(keras.layers.Layer):
    """Turn RGB images in [0, 1] (channels first) into what the ResNet-50 weights were trained on.

    Those weights expect BGR pixels in 0-255 with the ImageNet channel means subtracted ("caffe" mode of
    `keras.applications.resnet.preprocess_input`). The loaders of this tutorial keep images in [0, 1], so the model
    owns this step. It runs in float32 whatever the dtype policy, and has no weights.
    """

    def __init__(self, **kwargs):
        kwargs.setdefault("dtype", "float32")
        super().__init__(**kwargs)

    def call(self, images):
        assert keras.config.image_data_format() == "channels_first", "written for channels_first images"
        means = keras.ops.reshape(keras.ops.convert_to_tensor(IMAGENET_BGR_MEANS, dtype="float32"), (1, 3, 1, 1))
        return keras.ops.flip(images, axis=1) * 255.0 - means  # RGB to BGR, then to 0-255, then minus the means


@contextlib.contextmanager
def dtype_policy(name: str):
    """Use the global dtype policy `name` inside the block and put the previous one back after it.

    Layers take the policy that is global WHEN THEY ARE BUILT, and `keras.backend.clear_session()` (which the
    harness calls before every build) silently resets the global policy to float32. So a factory must set the
    policy itself, inside, with this.
    """
    previous = keras.config.dtype_policy().name
    keras.config.set_dtype_policy(name)
    try:
        yield
    finally:
        keras.config.set_dtype_policy(previous)


def build_resnet50_classifier(
    num_classes: int, image_size: int, pretrained: bool, backbone_mode: str, precision: str = "float32",
) -> keras.Model:
    """ResNet-50 with a new head, on 32 x 32 images in [0, 1] that the model itself upscales.

    Layers: bilinear resizing to `image_size` (float32), the ImageNet preprocessing, the ResNet-50 backbone without
    its top (global average pooling is ours), global average pooling and one Dense softmax layer named "head".

    Args:
        num_classes: Size of the head.
        image_size: Side in pixels of the upscaled image the backbone sees.
        pretrained: Start the backbone from the ImageNet weights, else from random ones (Keras's defaults).
        backbone_mode: "frozen": the backbone does not train and its batch normalization uses its stored statistics.
            "inference": the backbone trains, but its batch normalization still uses the stored statistics
            (`backbone(x, training=False)`: the statistics are fixed, gamma and beta still train).
            "training": the backbone trains and its batch normalization uses and updates the statistics of the batches.
        precision: The dtype policy of the backbone ("float32" or "mixed_bfloat16"); the resizing, the preprocessing
            and the head always compute in float32. The policy is set here, inside, and put back afterwards.

    Returns:
        The model. Its name holds where the weights come from, the size and the mode: the harness's fingerprint
        does not see the weights themselves, only the model's JSON.
    """
    if backbone_mode not in BACKBONE_MODES:
        raise ValueError(f"backbone_mode must be one of {BACKBONE_MODES}, not {backbone_mode!r}")
    with dtype_policy(precision):
        assert keras.config.dtype_policy().name == precision
        inputs = keras.Input((3, 32, 32))
        x = keras.layers.Resizing(image_size, image_size, interpolation="bilinear", data_format="channels_first",
                                  dtype="float32")(inputs)
        x = ImageNetPreprocessing()(x)
        backbone = keras.applications.ResNet50(
            include_top=False, weights="imagenet" if pretrained else None, input_shape=(3, image_size, image_size))
        assert backbone.dtype_policy.name == precision, "the backbone did not get the dtype policy"
        backbone.trainable = backbone_mode != "frozen"
        x = backbone(x, training=False) if backbone_mode != "training" else backbone(x)
        x = keras.layers.GlobalAveragePooling2D(dtype="float32")(x)
        outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="head")(x)
        source = "imagenet" if pretrained else "random"
        return keras.Model(inputs, outputs, name=f"resnet50_{source}_{image_size}px_{backbone_mode}_{precision}")


def two_speed_optimizer(
    backbone_optimizer: keras.optimizers.Optimizer, head_optimizer: keras.optimizers.Optimizer,
) -> keras.optimizers.MultiOptimizer:
    """One optimizer that trains the layer named "head" with `head_optimizer` and everything else with the other.

    The variables of a nested backbone carry no backbone prefix in their path (`conv1_conv/kernel`), so the backbone
    is the default and only the head is mapped, by the regular expression `"head/.*"`.
    """
    return keras.optimizers.MultiOptimizer(
        keras.optimizers.OptimizerMap(backbone_optimizer, {"head/.*": head_optimizer}))
