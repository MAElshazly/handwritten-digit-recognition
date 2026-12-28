"""Recognize handwritten digits in a row, or classify a held-out example."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from dataset import load_partition, split_development
from model import (
    LEVELS, NEIGHBOR_COUNT, SIDE, check_training_neighbors, close_score_positions,
    image_to_digit_sequence, load_checkpoint, predict_sequence,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEVELOPMENT_DATA = ROOT / "data" / "optdigits.tra"

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="wide")


@st.cache_resource
def predictor():
    torch.set_num_threads(min(2, torch.get_num_threads()))
    return load_checkpoint(RESULTS / "digit_cnn.pt")


@st.cache_data
def read_results(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@st.cache_resource
def training_reference():
    images, labels = load_partition(DEVELOPMENT_DATA)
    train, _ = split_development(labels)
    return images[train].astype(np.float32), labels[train]


def preview_digits(pixels, caption):
    digit_count = len(pixels)
    strip = Image.new("L", (digit_count * (SIDE + 1) - 1, SIDE))
    for index, digit in enumerate(pixels):
        tile = Image.fromarray(np.around(digit * (255 / LEVELS)).astype(np.uint8))
        strip.paste(tile, (index * (SIDE + 1), 0))
    scale = max(1, min(28 if digit_count == 1 else 20, 480 // strip.width))
    preview = strip.resize((strip.width * scale, strip.height * scale), Image.Resampling.NEAREST)
    st.image(preview, caption=caption, width="content")


def recognize():
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Input")
        mode = st.radio("Image source", ("Use an example", "Upload an image"), horizontal=True)
        if mode == "Use an example":
            digit = st.selectbox("Held-out example", range(10), index=7)
            pixels = np.asarray([read_results("examples.json")[str(digit)]], dtype=np.float32)
            caption = f"Model input · True digit {digit}"
        else:
            upload = st.file_uploader("Upload digits in one row on a plain background",
                                      type=["png", "jpg", "jpeg", "webp"],
                                      max_upload_size=5)
            if upload is None:
                with right:
                    st.subheader("Prediction")
                    st.info("Choose a file to see the prediction.")
                return
            try:
                with Image.open(BytesIO(upload.getvalue())) as image:
                    if image.width * image.height > 12_000_000:
                        raise ValueError("Use an image no larger than 12 megapixels.")
                    pixels = image_to_digit_sequence(image)
            except ValueError as error:
                st.error(str(error))
                return
            except (OSError, Image.DecompressionBombError):
                st.error("That file could not be read as an image.")
                return
            caption = "Model input · One 8 × 8 grid per detected digit"
        preview_digits(pixels, caption)
    scores = predict_sequence(predictor(), pixels)
    best_digits = scores.argmax(axis=1)
    votes = np.zeros(len(best_digits), dtype=int)
    if mode == "Upload an image" and DEVELOPMENT_DATA.is_file():
        close_positions = close_score_positions(scores)
        if close_positions.size:
            best_digits, votes = check_training_neighbors(
                pixels, close_positions, best_digits, training_reference(),
            )
    prediction = "".join(str(digit) for digit in best_digits)
    with right:
        st.subheader("Prediction")
        if len(pixels) == 1:
            st.metric("Predicted digit", prediction, border=True)
            if votes[0]:
                st.caption(f"{votes[0]} of the {NEIGHBOR_COUNT} closest training examples were {prediction}.")
            st.markdown("#### Top three CNN scores")
            for digit in np.argsort(scores[0])[-3:][::-1]:
                score = float(scores[0, digit])
                st.progress(score, text=f"{digit} · {score:.1%}")
        else:
            st.metric("Predicted sequence", prediction, border=True)
            st.markdown("#### Scores from left to right")
            for position, digit in enumerate(best_digits):
                label = f"Position {position + 1} · {digit}"
                if votes[position]:
                    support = int(votes[position])
                    st.progress(support / NEIGHBOR_COUNT,
                                text=f"{label} · {support}/{NEIGHBOR_COUNT} closest training examples")
                else:
                    score = float(scores[position, digit])
                    st.progress(score, text=f"{label} · {score:.1%}")
        st.caption("For multiple digits, leave a visible gap between each pair.")


def evaluate():
    metrics = read_results("metrics.json")
    test_count = sum(metrics["splits"]["test"])
    st.subheader(f"Official UCI test set · {test_count:,} images")
    for col, label, key in zip(st.columns(4), ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
                               ("accuracy", "precision_macro", "recall_macro", "f1_macro")):
        col.metric(label, f"{metrics[key]:.2%}")
    left, right = st.columns(2, gap="large")
    with left:
        st.image(str(RESULTS / "confusion_matrix.png"), width="stretch")
    with right:
        st.image(str(RESULTS / "loss_curves.png"), width="stretch")
    st.caption(f"The app loads the checkpoint selected by validation loss at epoch "
               f"{metrics['checkpoint']['epoch']}. Macro metrics weight every digit equally.")


st.title("Handwritten Digit Recognition")
st.write("Try an example or upload one row of handwritten digits.")
if not all((RESULTS / file).is_file() for file in ("digit_cnn.pt", "metrics.json", "examples.json")):
    st.error("The trained model or its results are missing. Run train.py and start the app again.")
    st.stop()

recognition_tab, results_tab = st.tabs(("Recognize digits", "Model results"))
with recognition_tab:
    recognize()
with results_tab:
    evaluate()
