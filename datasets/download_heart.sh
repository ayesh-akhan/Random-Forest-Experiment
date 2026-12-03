#!/bin/sh
# Official source (UCI). Run from the project root.
mkdir -p datasets/heart
curl -L -o datasets/heart/processed.cleveland.data \
  https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
# Expected SHA-256 of the file used in this report:
echo "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8  datasets/heart/processed.cleveland.data" | sha256sum -c -
