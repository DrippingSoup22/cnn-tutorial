#!/bin/sh
# Build the book from the repo root: refresh the lab notebook copies, then render (the GPU stays hidden).
# Usage: book/build.sh [quarto render arguments]
cd "$(dirname "$0")/.." || exit 1
python3 book/copy_notebooks.py && CUDA_VISIBLE_DEVICES="" .venv/bin/quarto render "$@"
