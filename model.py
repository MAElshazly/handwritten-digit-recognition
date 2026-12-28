"""Digit CNN and the image transform used by the Streamlit app."""

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

SIDE = 8
LEVELS = 16
INK_THRESHOLD = 45
NEIGHBOR_COUNT = 5
CLOSE_SCORE_MARGIN = 0.10


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.classifier(images)


def normalize(pixels, mean, std):
    images = torch.as_tensor(pixels, dtype=torch.float32).reshape(-1, 1, SIDE, SIDE)
    return (images / LEVELS - mean) / std


def grayscale_ink(image):
    """Make the digit strokes light against a dark background."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    background.alpha_composite(image)
    gray = background.convert("L")
    values = np.asarray(gray)
    border = np.concatenate((values[0], values[-1], values[:, 0], values[:, -1]))
    if np.median(border) > 127:
        gray = ImageOps.invert(gray)
    return gray


def fit_digit(gray, size, sampling):
    fitted = ImageOps.contain(gray, size, method=sampling)
    canvas = Image.new("L", (32, 32))
    canvas.paste(fitted, ((32 - fitted.width) // 2, (32 - fitted.height) // 2))
    return canvas.resize((SIDE, SIDE), Image.Resampling.BOX)


def scale_pixels(gray):
    pixels = np.asarray(gray, dtype=np.float32) * (LEVELS / 255)
    if np.ptp(pixels) < 1:
        raise ValueError("Draw or upload a visible digit on a plain background.")
    return pixels


def ink_to_pixels(gray):
    if gray.size != (SIDE, SIDE):
        mask = gray.point(lambda value: 255 if value >= INK_THRESHOLD else 0)
        bounds = mask.getbbox()
        if bounds is None:
            raise ValueError("Draw or upload a visible digit on a plain background.")
        gray = fit_digit(gray.crop(bounds), (28, 30), Image.Resampling.LANCZOS)
    return scale_pixels(gray)


def image_to_pixels(image):
    """Convert an isolated digit with a plain background to the UCI pixel scale."""
    return ink_to_pixels(grayscale_ink(image))


def image_to_digit_sequence(image):
    """Extract a horizontal row of separated digits in left-to-right order."""
    gray = grayscale_ink(image)
    if gray.size == (SIDE, SIDE):
        return ink_to_pixels(gray)[None, ...]

    ink = np.asarray(gray) >= INK_THRESHOLD
    occupied = ink.any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, occupied, False]))
    spans = edges.reshape(-1, 2)
    if len(spans) <= 1:
        return ink_to_pixels(gray)[None, ...]

    rows = np.flatnonzero(ink.any(axis=1))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    digits = []
    for left, right in spans:
        crop = gray.crop((int(left), top, int(right), bottom))
        digits.append(scale_pixels(fit_digit(crop, (32, 32), Image.Resampling.BOX)))
    return np.stack(digits)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DigitCNN()
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint["mean"], checkpoint["std"]


@torch.inference_mode()
def predict_sequence(predictor, pixels):
    model, mean, std = predictor
    return model(normalize(pixels, mean, std)).softmax(dim=1).numpy()


def predict(predictor, pixels):
    return predict_sequence(predictor, pixels)[0]


def close_score_positions(scores):
    ordered = np.sort(scores, axis=1)
    return np.flatnonzero(ordered[:, -1] - ordered[:, -2] < CLOSE_SCORE_MARGIN)


def check_training_neighbors(pixels, positions, predictions, reference):
    """Use a strict majority of nearby training images to resolve close CNN scores."""
    reference_pixels, reference_labels = reference
    digits = predictions.copy()
    votes = np.zeros(len(digits), dtype=int)
    for position in positions:
        distance = np.square(reference_pixels - pixels[position]).sum(axis=(1, 2))
        nearest = np.argsort(distance, kind="stable")[:NEIGHBOR_COUNT]
        counts = np.bincount(reference_labels[nearest], minlength=10)
        closest_digit = counts.argmax()
        if counts[closest_digit] > NEIGHBOR_COUNT // 2:
            digits[position] = closest_digit
            votes[position] = counts[closest_digit]
    return digits, votes
