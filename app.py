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

from config import GRID_H, GRID_W, IMG_H, IMG_W, OUTPUT_DIR  # noqa: E402
from inference import default_thresholds, draw_result, load_model, predict_image  # noqa: E402

SAMPLES_DIR = ROOT / "samples"
IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "webp"]
CATEGORIES = ["No fire or smoke", "Smoke only", "Fire only", "Fire and smoke"]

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
defaults = default_thresholds()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🔥 Forest Fire Detection")
    st.write("One neural network that decides whether an image contains fire or smoke "
             "and draws a box around each.")
    st.subheader("Box confidence thresholds")
    thresholds = {
        "fire": st.slider("Fire", 0.05, 0.95, round(defaults["fire"], 2), 0.01,
                          help="A fire box is shown only if the model is at least this confident."),
        "smoke": st.slider("Smoke", 0.05, 0.95, round(defaults["smoke"], 2), 0.01,
                           help="A smoke box is shown only if the model is at least this confident."),
    }
    st.caption("Lower a threshold to catch more, raise it to avoid false boxes. "
               "The defaults were chosen on the validation set.")
    st.divider()
    st.caption(f"Running on: {'GPU' if device.type == 'cuda' else 'CPU'}")
    st.caption("Training data: D-Fire (Venâncio et al.) and UAVs-FFDB "
               "(Mendeley Data, DOI 10.17632/5m98kvdkyt.2)")

detect_tab, performance_tab, about_tab = st.tabs(["Detect", "Model performance", "How it works"])

# ------------------------------------------------------------------ detect
with detect_tab:
    source = st.radio("Image source", ["Upload an image", "Use a sample image"], horizontal=True)
    image, image_name = None, None
    if source == "Upload an image":
        uploaded = st.file_uploader("Choose any photo, for example one downloaded from the internet",
                                    type=IMAGE_TYPES)
        if uploaded is not None:
            image, image_name = Image.open(uploaded), uploaded.name
    else:
        samples = sorted(p for p in SAMPLES_DIR.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES)
        if samples:
            chosen = st.selectbox("Sample (taken from the test sets, never used in training)",
                                  samples, format_func=lambda p: p.stem.replace("_", " "))
            image, image_name = Image.open(chosen), chosen.name
        else:
            st.info("No sample images found in the samples folder.")

    if image is None:
        st.info("Choose an image to run the model.")
    else:
        result = predict_image(model, device, image, thresholds)
        fire_boxes = [b for b in result["boxes"] if b["type"] == "fire"]
        smoke_boxes = [b for b in result["boxes"] if b["type"] == "smoke"]

        picture, details = st.columns([3, 2], gap="large")
        with picture:
            st.image(draw_result(image, result), caption=image_name, width="stretch")
            st.caption("Red box = fire, blue box = smoke")
        with details:
            if result["has_fire"]:
                st.error("**FIRE DETECTED**" + (" (with smoke)" if result["has_smoke"] else ""), icon="🔥")
            elif result["has_smoke"]:
                st.warning("**SMOKE DETECTED** — possible fire", icon="⚠️")
            else:
                st.success("**No fire or smoke detected**", icon="🌲")

            first, second, third = st.columns(3)
            first.metric("Fire boxes", len(fire_boxes))
            second.metric("Smoke boxes", len(smoke_boxes))
            third.metric("Inference time", f"{result['time_ms']:.0f} ms")

            st.write("**Whole-image probabilities** (classification head)")
            st.progress(result["fire_probability"], text=f"Fire: {result['fire_probability']:.1%}")
            st.progress(result["smoke_probability"], text=f"Smoke: {result['smoke_probability']:.1%}")

            if result["boxes"]:
                st.write("**Boxes** (detection head, pixels in the original image)")
                table = pd.DataFrame(result["boxes"])
                table["confidence"] = table["confidence"].map("{:.1%}".format)
                table.index = range(1, len(table) + 1)
                st.dataframe(table, width="stretch")
            classifier_says_fire = result["fire_probability"] > 0.5
            if classifier_says_fire != bool(fire_boxes):
                st.info("The two heads disagree about fire: the classifier says "
                        f"{'yes' if classifier_says_fire else 'no'} and the detector found "
                        f"{len(fire_boxes)} fire box(es). The alert is raised if either one says yes.")

# ------------------------------------------------------------------ performance
with performance_tab:
    if metrics is None:
        st.info("Run `python src/evaluate.py` to produce the test-set results.")
    else:
        dfire, uav = metrics["dfire"], metrics["uav"]
        st.subheader(f"D-Fire test set: {dfire['images']:,} varied images the model never saw")
        a, b, c, d, e = st.columns(5)
        a.metric("Fire yes/no accuracy", f"{dfire['fire']['accuracy']:.1%}")
        b.metric("Smoke yes/no accuracy", f"{dfire['smoke']['accuracy']:.1%}")
        c.metric("4-category accuracy", f"{dfire['category_accuracy']:.1%}")
        d.metric("Fire box AP@0.5", f"{dfire['fire_boxes']['ap50']:.3f}")
        e.metric("Smoke box AP@0.5", f"{dfire['smoke_boxes']['ap50']:.3f}")

        rows = []
        for name, question, boxes in (("Fire", dfire["fire"], dfire["fire_boxes"]),
                                      ("Smoke", dfire["smoke"], dfire["smoke_boxes"])):
            rows.append({"": name,
                         "Image precision": f"{question['precision']:.1%}",
                         "Image recall": f"{question['recall']:.1%}",
                         "Missed images": question["missed"],
                         "False alarms": question["false_alarms"],
                         "Box precision": f"{boxes['precision']:.1%}",
                         "Box recall": f"{boxes['recall']:.1%}",
                         "Box threshold": f"{boxes['threshold']:.2f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.subheader(f"UAVs-FFDB test set: {uav['images']} drone images of one site")
        a, b, c, d = st.columns(4)
        a.metric("Fire yes/no accuracy", f"{uav['fire']['accuracy']:.1%}")
        b.metric("Missed fires", uav["fire"]["missed"])
        c.metric("False alarms", uav["fire"]["false_alarms"])
        d.metric("Fire box AP@0.5", f"{uav['fire_boxes']['ap50']:.3f}")
        if "smoke_false_alarms" in uav:
            st.caption(f"Smoke is not annotated in this dataset. On its {uav['no_fire_images']} no-fire "
                       f"images, smoke was wrongly reported {uav['smoke_false_alarms']} times.")
        st.caption(f"Weights from epoch {metrics['checkpoint_epoch']}. A box counts as correct "
                   "when it overlaps a true box with IoU of at least 0.5.")

        left, right = st.columns([2, 3], gap="large")
        if (OUTPUT_DIR / "confusion_matrix.png").exists():
            left.image(str(OUTPUT_DIR / "confusion_matrix.png"), caption="Confusion matrix", width="stretch")
        if (OUTPUT_DIR / "training_curves.png").exists():
            right.image(str(OUTPUT_DIR / "training_curves.png"), caption="Training history", width="stretch")
        if (OUTPUT_DIR / "test_predictions.png").exists():
            st.image(str(OUTPUT_DIR / "test_predictions.png"), caption="Examples from the test sets",
                     width="stretch")

# ------------------------------------------------------------------ about
with about_tab:
    parameters = sum(p.numel() for p in model.parameters())
    st.subheader("One backbone, two heads")
    st.code(
        "image ─► ResNet-18 backbone ─┬─► classification head ─► smoke? fire?\n"
        "         (pretrained)        └─► detection head ──────► boxes around smoke and fire",
        language=None)
    st.markdown(f"""
1. **Input.** The image is resized to {IMG_W}×{IMG_H} and its pixels scaled to 0–1.
2. **Backbone (transfer learning).** ResNet-18, already trained on ImageNet's 1.2 million
   everyday photos, so it starts out knowing edges, textures and shapes. It is fine-tuned
   on fire images rather than trained from zero.
3. **Classification head.** Averages the deepest feature map into 512 numbers and answers two
   yes/no questions: is there smoke, is there fire. Together they give four categories.
4. **Detection head.** Works on a {GRID_W}×{GRID_H} grid. For every cell it outputs five numbers for
   smoke and five for fire: whether a box is centred there, where exactly, and its width and height.
5. **Post-processing.** Cells above the confidence threshold become boxes, and non-max
   suppression removes duplicates of the same object.

The model has **{parameters:,} parameters**.
""")
    st.subheader("Training data")
    st.dataframe(pd.DataFrame([
        {"Dataset": "D-Fire", "Images": "21,527", "Annotated": "fire and smoke boxes",
         "What it shows": "surveillance cameras, web photos, wildfire camera networks"},
        {"Dataset": "UAVs-FFDB", "Images": "1,643", "Annotated": "fire boxes",
         "What it shows": "one forest clearing filmed from a drone, day and evening"},
    ]), hide_index=True, width="stretch")
    st.markdown("""
- **Why two datasets.** A model trained on the drone images alone scored 100% on its own test
  set but failed on photos from the internet, because it had only ever seen one place.
  Adding a large, varied dataset is what makes it generalise.
- **Honest evaluation.** Test images are never used in training, and the confidence thresholds
  are chosen on a separate validation set.
- **Limitation.** No model is right on every photo. Things that look like fire or smoke
  (sunsets, fog, clouds, orange lights) can still cause false alarms, and very small or
  distant fires can be missed.
""")
