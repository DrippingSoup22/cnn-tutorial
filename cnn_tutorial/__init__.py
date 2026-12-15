"""Shared code of the CNN tutorial. Importing it sets up Keras: torch backend, channels first."""

import os

# Must run before keras is imported, or Keras falls back to another backend.
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras  # noqa: E402

if keras.backend.backend() != "torch":
    raise RuntimeError(
        f"This tutorial needs the torch backend, but Keras uses '{keras.backend.backend()}'. "
        "Set KERAS_BACKEND=torch before importing keras."
    )

keras.config.set_image_data_format("channels_first")
