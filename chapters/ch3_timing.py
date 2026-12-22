"""Temporary timing check for chapter 3 (delete after the decision): which settings can the chapter afford?

For each setting it trains 2 epochs with validation on the real data and prints one line: seconds of epoch 1 (it
pays for the compilation and the worker start-up), seconds of epoch 2 (the steady speed), the compile time (the
difference), and the peak GPU memory. Settings: steps 1, 2 and 3 at 128 pixels, step 4 (two speeds) at 128, and
step 1 at 224, each eager and compiled. Run on a free GPU, about 10 minutes:

    .venv/bin/python chapters/ch3_timing.py            # all settings
    .venv/bin/python chapters/ch3_timing.py smoke      # 1 small epoch on a few images, for any machine
"""

import gc
import os
import sys
import time

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import keras

keras.config.set_image_data_format("channels_first")

import torch
from torchvision.transforms import v2

import cnn_tutorial  # noqa: F401
from cnn_tutorial.data import (
    Cutout, build_data_loaders, build_datasets, build_training_transform, compute_channel_mean_and_std, load_cifar100,
    split_train_validation, standard_cifar_augmentation,
)
from cnn_tutorial.training import set_global_seed
from cnn_tutorial.transfer import build_resnet50_classifier, two_speed_optimizer

SMOKE = "smoke" in sys.argv
PRECISION = os.environ.get("CHAPTER3_PRECISION", "mixed_bfloat16")
EPOCHS = 2
STEPS_PER_EPOCH = 351
SETTINGS = [  # (label, image size, backbone mode, two speeds)
    ("step 1 frozen head", 128, "frozen", False),
    ("step 2 unfrozen, stored BN statistics", 128, "inference", False),
    ("step 3 BN in training mode", 128, "training", False),
    ("step 4 two speeds", 128, "training", True),
    ("step 1 frozen head, 224 px", 224, "frozen", False),
]

cifar = load_cifar100()
train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, seed=0)
mean, _ = compute_channel_mean_and_std(cifar.train_images[train_indices])
transform = v2.Compose([
    build_training_transform(standard_cifar_augmentation() + [v2.TrivialAugmentWide()]),
    Cutout(16, tuple(float(value) for value in mean)),
])
datasets = build_datasets(cifar, "fine", train_indices, validation_indices, transform)
if SMOKE:
    for split in datasets.values():
        split.images, split.labels = split.images[:256], split.labels[:256]
    SETTINGS = [(label, 32, mode, speeds) for label, _, mode, speeds in SETTINGS[:4]]


def chapter_adam(peak_rate, name):
    """The chapter's optimizer: warmup of 1 epoch, cosine decay over 10, total shrink 0.05 (the schedule slows the tracing of a compiled step)."""
    total, warmup = 10 * STEPS_PER_EPOCH, STEPS_PER_EPOCH
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0, decay_steps=total - warmup, alpha=0.0, warmup_target=peak_rate, warmup_steps=warmup)
    return keras.optimizers.Adam(learning_rate=schedule, weight_decay=0.05 / (peak_rate * total / 2), name=name)


class EpochSeconds(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.seconds = []

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(time.perf_counter() - self.start)


print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} | precision {PRECISION} | epochs {EPOCHS} each")
for label, size, mode, two_speeds in SETTINGS:
    for compiled in (False, True):
        setting = f"{label:<40} {'compiled' if compiled else 'eager':<8}"
        try:
            set_global_seed(0)
            keras.backend.clear_session()
            model = build_resnet50_classifier(100, size, True, mode, PRECISION)
            optimizer = (two_speed_optimizer(chapter_adam(1e-4, "backbone"), chapter_adam(1e-3, "head"))
                         if two_speeds else chapter_adam(1e-4, "adam"))
            model.compile(optimizer=optimizer, loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                          metrics=["accuracy"], jit_compile=compiled)
            assert model.jit_compile == compiled, "Keras turned compilation off"
            loaders = build_data_loaders(datasets, batch_size=128, num_workers=0 if SMOKE else 8, seed=0)
            timer = EpochSeconds()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model.fit(loaders["train"], validation_data=loaders["validation"], epochs=EPOCHS, shuffle=False,
                      callbacks=[timer], verbose=0)
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
            print(f"{setting} epoch 1 {timer.seconds[0]:7.1f} s | epoch 2 {timer.seconds[1]:7.1f} s | "
                  f"compile ~{timer.seconds[0] - timer.seconds[1]:6.1f} s | peak GPU memory {peak:5.1f} GiB", flush=True)
            del model, loaders, optimizer
        except Exception as error:  # an out-of-memory or an unsupported layer is an answer too
            print(f"{setting} FAILED: {type(error).__name__}: {str(error)[:150]}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
