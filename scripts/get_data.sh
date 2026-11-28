#!/usr/bin/env bash
# cats_and_dogs_filtered: 2000 train + 1000 validation images, a subset of the
# Kaggle "Dogs vs. Cats" competition data (Microsoft Asirra).
set -e
mkdir -p data
cd data
if [ ! -d cats_and_dogs_filtered ]; then
  curl -L -o cdf.zip https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip
  unzip -q cdf.zip && rm cdf.zip
fi
ls cats_and_dogs_filtered/train/cats | wc -l   # expect 1000
