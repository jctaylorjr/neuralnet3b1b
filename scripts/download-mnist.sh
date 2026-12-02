#!/usr/bin/env bash
# Downloads the MNIST handwritten digits (about 11 MB compressed) into data/,
# from a public mirror of the original IDX files on Yann LeCun's site.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data

mirror="https://ossci-datasets.s3.amazonaws.com/mnist"
for name in train-images-idx3-ubyte train-labels-idx1-ubyte \
            t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    if [ -f "data/$name" ]; then
        echo "data/$name already exists"
        continue
    fi
    echo "Downloading $name"
    curl --fail --silent --show-error --location "$mirror/$name.gz" --output "data/$name.gz"
    gunzip --force "data/$name.gz"
done
echo "MNIST is ready in data/"
