"""Read the UCI partitions and reproduce the training and validation split."""

import numpy as np

from model import LEVELS, SIDE

SEED = 42


def load_partition(path):
    data = np.loadtxt(path, delimiter=",", dtype=np.int16, ndmin=2)
    pixel_count = SIDE * SIDE
    if data.shape[1] != pixel_count + 1 or not len(data):
        raise ValueError(f"Expected {pixel_count} pixels and one label per row in {path}.")
    pixels, labels = data[:, :-1], data[:, -1]
    if not (0 <= pixels.min() <= pixels.max() <= LEVELS and 0 <= labels.min() <= labels.max() <= 9):
        raise ValueError(f"Invalid pixel or label values in {path}.")
    return pixels.reshape(-1, SIDE, SIDE), labels.astype(np.int64)


def split_development(labels):
    rng = np.random.default_rng(SEED)
    train, validation = [], []
    for digit in range(10):
        indices = rng.permutation(np.flatnonzero(labels == digit))
        if len(indices) < 2:
            raise ValueError(f"Digit {digit} needs at least two development examples.")
        count = max(1, round(0.2 * len(indices)))
        validation.extend(indices[:count])
        train.extend(indices[count:])
    return rng.permutation(train), rng.permutation(validation)
