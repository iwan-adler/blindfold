#!/bin/sh
# Download the MNIST test set (and training set, for tools/train.py) into data/.
set -e
cd "$(dirname "$0")"
mkdir -p data
for f in t10k-images-idx3-ubyte t10k-labels-idx1-ubyte train-images-idx3-ubyte train-labels-idx1-ubyte; do
  [ -f data/$f ] || curl -fsSL https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz | gunzip > data/$f
done
ls -la data
