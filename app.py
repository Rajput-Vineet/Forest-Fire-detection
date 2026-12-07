"""The front end: a Streamlit dashboard for the forest fire model.

Run:  streamlit run app.py

This file only handles what the user sees and clicks. All model work is done by the
back end in src/inference.py.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from config import CLASSES, CONF_THRESHOLD, GRID_H, GRID_W, IMG_H, IMG_W, OUTPUT_DIR  # noqa: E402
from inference import draw_result, load_model, predict_image  # noqa: E402

SAMPLES_DIR = ROOT / "samples"
NICE_NAMES = {
    "pre_evening_forest": "Pre-evening forest (no fire)",
    "evening_forest": "Evening forest (no fire)",
    "pre_evening_fire": "Pre-evening fire",
    "evening_fire": "Evening fire",
}

st.set_page_config(page_title="Forest Fire Detection", page_icon="🔥", layout="wide")


@st.cache_resource  # load the weights once, not on every click
def get_model():
    return load_model()


@st.cache_data
def get_metrics():
    file = OUTPUT_DIR / "metrics.json"
    return json.loads(file.read_text()) if file.exists() else None


model, device = get_model()
metrics = get_metrics()
default_threshold = metrics["conf_threshold"] if metrics else CONF_THRESHOLD

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🔥 Forest Fire Detection")
    st.write("One CNN, built from scratch, that classifies a UAV image and locates the fire in it.")
    threshold = st.slider(
        "Box confidence threshold", 0.05, 0.95, round(default_threshold, 2), 0.01,
        help="A fire box is shown only if the model is at least this confident. "
             "Lower it to catch more fires, raise it to avoid false boxes.")
    st.caption(f"Default {default_threshold:.2f} was chosen on the validation set.")
    st.divider()
    st.caption(f"Running on: {'GPU' if device.type == 'cuda' else 'CPU'}")
    st.caption("Dataset: UAVs-FFDB, Mendeley Data, DOI 10.17632/5m98kvdkyt.2")

detect_tab, performance_tab, about_tab = st.tabs(["Detect", "Model performance", "How it works"])

# ------------------------------------------------------------------ detect
with detect_tab:
    source = st.radio("Image source", ["Use a sample image", "Upload an image"], horizontal=True)
    image, image_name = None, None
    if source == "Upload an image":
        uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp"])
        if uploaded is not None:
            image, image_name = Image.open(uploaded), uploaded.name
    else:
        samples = sorted(SAMPLES_DIR.glob("*.png"))
        if samples:
            chosen = st.selectbox("Sample (taken from the test set, never used in training)",
                                  samples, format_func=lambda p: p.stem.replace("_", " "))
            image, image_name = Image.open(chosen), chosen.name
        else:
            st.info("No sample images found in the samples folder.")

    if image is None:
        st.info("Choose an image to run the model.")
    else:
        result = predict_image(model, device, image, threshold)
        fire_found = result["is_fire"] or len(result["boxes"]) > 0

        picture, details = st.columns([3, 2], gap="large")
        with picture:
            st.image(draw_result(image, result), caption=image_name, width="stretch")
        with details:
            if fire_found:
                st.error("**FIRE DETECTED**", icon="🔥")
            else:
                st.success("**No fire detected**", icon="🌲")

            first, second, third = st.columns(3)
            first.metric("Class confidence", f"{result['confidence']:.1%}")
            second.metric("Fires located", len(result["boxes"]))
            third.metric("Inference time", f"{result['time_ms']:.0f} ms")
            st.write(f"**Predicted class:** {NICE_NAMES[result['class_name']]}")

            st.write("**Class probabilities**")
            for name in CLASSES:
                probability = result["probabilities"][name]
                st.progress(probability, text=f"{NICE_NAMES[name]}: {probability:.1%}")

            if result["boxes"]:
                st.write("**Fire boxes** (pixels in the original image)")
                table = pd.DataFrame(result["boxes"])
                table["confidence"] = table["confidence"].map("{:.1%}".format)
                table.index = range(1, len(table) + 1)
                st.dataframe(table, width="stretch")
            if result["is_fire"] != (len(result["boxes"]) > 0):
                st.warning("The two heads disagree: the classifier and the detector gave "
                           "different answers about fire. Try adjusting the threshold.")

# ------------------------------------------------------------------ performance
with performance_tab:
    if metrics is None:
        st.info("Run `python src/evaluate.py` to produce the test-set results.")
    else:
        st.subheader(f"Results on {metrics['test_images']} test images the model never saw")
        a, b, c, d, e = st.columns(5)
        a.metric("4-class accuracy", f"{metrics['accuracy']:.1%}")
        b.metric("Fire / no-fire accuracy", f"{metrics['fire_vs_no_fire_accuracy']:.1%}")
        c.metric("Detection AP@0.5", f"{metrics['detection_ap50']:.3f}")
        d.metric("Box precision", f"{metrics['box_precision']:.1%}")
        e.metric("Box recall", f"{metrics['box_recall']:.1%}")
        st.caption(f"Missed fires: {metrics['missed_fires']} · False alarms: {metrics['false_alarms']} · "
                   f"Box precision and recall at confidence ≥ {metrics['conf_threshold']:.2f} · "
                   f"Weights from epoch {metrics['checkpoint_epoch']}")

        st.write("**Per-class classification results**")
        rows = [{"Class": NICE_NAMES[name],
                 "Precision": f"{values['precision']:.1%}", "Recall": f"{values['recall']:.1%}",
                 "F1": f"{values['f1-score']:.1%}", "Test images": int(values["support"])}
                for name, values in metrics["per_class"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        left, right = st.columns([2, 3], gap="large")
        if (OUTPUT_DIR / "confusion_matrix.png").exists():
            left.image(str(OUTPUT_DIR / "confusion_matrix.png"), caption="Confusion matrix", width="stretch")
        if (OUTPUT_DIR / "training_curves.png").exists():
            right.image(str(OUTPUT_DIR / "training_curves.png"),
                        caption="Training history over 60 epochs", width="stretch")
        if (OUTPUT_DIR / "test_predictions.png").exists():
            st.image(str(OUTPUT_DIR / "test_predictions.png"),
                     caption="Test examples: green = true box, red = predicted box", width="stretch")

# ------------------------------------------------------------------ about
with about_tab:
    parameters = sum(p.numel() for p in model.parameters())
    st.subheader("One backbone, two heads")
    st.code(
        "image ─► backbone (10 conv layers) ─┬─► classification head ─► 1 of 4 classes\n"
        "                                    └─► detection head ──────► boxes around fire",
        language=None)
    st.markdown(f"""
1. **Input.** The image is resized to {IMG_W}×{IMG_H} and its pixels scaled to 0–1.
2. **Backbone.** Ten 3×3 convolution layers with four pooling steps shrink the image 16 times
   into a {GRID_W}×{GRID_H} feature map with 256 channels.
3. **Classification head.** Averages the feature map into 256 numbers and outputs a score for
   each of the four classes.
4. **Detection head.** For each of the {GRID_W * GRID_H} grid cells it outputs five numbers: whether a
   fire is centred there, where exactly, and how wide and tall the box is.
5. **Post-processing.** Cells above the confidence threshold become boxes, and non-max
   suppression removes duplicates of the same fire.

The whole model has **{parameters:,} parameters** and was trained from scratch, with no
pretrained weights.
""")
    st.subheader("Dataset")
    st.dataframe(pd.DataFrame([
        {"Class": "Pre-evening fire", "Images": 791, "Fire boxes annotated": "yes"},
        {"Class": "Evening fire", "Images": 354, "Fire boxes annotated": "yes"},
        {"Class": "Evening forest", "Images": 286, "Fire boxes annotated": "none"},
        {"Class": "Pre-evening forest", "Images": 212, "Fire boxes annotated": "none"},
    ]), hide_index=True, width="stretch")
    st.markdown("""
- **Raw images only.** The split into train (70%), validation (15%) and test (15%) is made first,
  and only the training images are augmented, so no copy of a test image is ever trained on.
- **Split by blocks of 10 consecutive frames**, because neighbouring files show the same scene.
- **Limitation.** All images come from one site and one camera, so these results show the model
  works on this dataset; a different forest would need to be tested separately.
""")
