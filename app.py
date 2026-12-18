"""The front end: a Streamlit dashboard for the forest fire model.

Run:  streamlit run app.py

This file only handles what the user sees and clicks. All model work is done by the
back end in src/inference.py; the charts are defined in src/charts.py. The colours,
font and corner radius are set in .streamlit/config.toml.
"""
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from charts import confusion_chart, line_chart  # noqa: E402
from config import GRID_H, GRID_W, IMG_H, IMG_W, OUTPUT_DIR  # noqa: E402
from inference import default_thresholds, draw_result, load_model, predict_image  # noqa: E402

SAMPLES_DIR = ROOT / "samples"
IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "webp"]
TABS = {"detect": "Detect", "batch": "Batch scan", "performance": "Performance", "about": "How it works"}
# The only strong colours on the page. Each is always shown next to a written label.
STATUS = {
    "fire": ("#dc3c3d", "Fire detected"),
    "smoke": ("#fbb315", "Smoke detected"),
    "clear": ("#0aac23", "All clear"),
}
INK = "#1c1b18"      # main text
MUTED = "#6f6c63"    # secondary text
BORDER = "#e0dccf"   # thin lines around cards
CARD = "#ffffff"     # cards are white on the off-white page
ACCENT = "#c2410c"   # the one accent colour (also primaryColor in config.toml)
IDLE = "#b8b4a8"     # status dot when there is no result yet

st.set_page_config(page_title="Forest Fire Detection", page_icon="🔥", layout="wide")
st.markdown(f"""<style>
/* Page: a centred column of comfortable width, no sidebar. */
.block-container{{max-width:1160px;padding-top:3.2rem;padding-bottom:4rem}}
header[data-testid="stHeader"]{{background:transparent}}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{{display:none}}
h1{{letter-spacing:-.02em;padding-bottom:.2rem}}
h2,h3{{letter-spacing:-.01em}}
.lede{{color:{MUTED};font-size:1rem;margin:0 0 1.4rem}}
/* Small uppercase label above a group of things. */
p.eyebrow{{color:{MUTED};font-size:.7rem!important;font-weight:500;letter-spacing:.09em;text-transform:uppercase;
  margin:.4rem 0 .55rem}}
/* Cards (number tiles, bordered boxes, tables) are white, so they lift off the page. */
[data-testid="stMetric"],[data-testid="stExpander"] details,[data-testid="stPopover"] button,
[data-testid="stBaseButton-secondary"],[data-testid="stFileUploaderDropzone"]{{background:{CARD}}}
/* Result line: coloured dot + label + one sentence. */
.status{{display:flex;align-items:center;gap:.8rem;border:1px solid {BORDER};border-radius:.6rem;background:{CARD};
  padding:.85rem 1rem;margin-bottom:.9rem}}
.status .dot{{flex:none;width:.6rem;height:.6rem;border-radius:50%}}
.status .title{{font-weight:600;letter-spacing:-.01em}}
.status .detail{{color:{MUTED};font-size:.9rem}}
/* Two-column "name  value" rows. */
.facts{{display:grid;grid-template-columns:auto 1fr;gap:.3rem 1.2rem;font-size:.9rem;margin:0}}
.facts dt{{color:{MUTED}}} .facts dd{{margin:0;font-variant-numeric:tabular-nums}}
/* Numbers line up in columns. */
[data-testid="stMetricValue"]{{font-variant-numeric:tabular-nums;letter-spacing:-.02em}}
[data-testid="stMetricLabel"] p{{color:{MUTED}}}
/* Buttons: the main action is the accent colour with white text. */
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primary"] p{{color:#ffffff!important;font-weight:500}}
/* Tabs: plain text, thin underline. */
[data-testid="stTabs"] button p{{font-size:.93rem}}
/* The scanned image: never taller than 400px, whatever its shape, and centred. */
.st-key-scan_image [data-testid="stFullScreenFrame"]{{display:flex;justify-content:center}}
.st-key-scan_image img{{max-height:400px!important;width:auto!important;max-width:100%!important;
  object-fit:contain;border-radius:.5rem;display:block;margin:0 auto}}
.st-key-scan_image [data-testid="stCaptionContainer"]{{text-align:center}}
/* Sample gallery: the picture itself is the button. An invisible button is stretched
   over each thumbnail; the chosen one is fully bright with a ring around it. */
[class*="st-key-thumb_"]{{position:relative}}
[class*="st-key-thumb_"] img{{aspect-ratio:4/3;object-fit:cover;border-radius:.4rem;opacity:.7;
  transition:opacity .15s}}
[class*="st-key-thumb_"]:hover img{{opacity:1}}
[class*="st-key-thumb_on_"] img{{opacity:1;outline:2px solid {ACCENT};outline-offset:2px}}
[class*="st-key-thumb_"] [data-testid="stElementToolbar"]{{display:none}}
[class*="st-key-thumb_"] [data-testid="stElementContainer"]:has([data-testid="stButton"]){{position:absolute;
  inset:0;z-index:2;width:100%;height:100%}}
[class*="st-key-thumb_"] [data-testid="stButton"],[class*="st-key-thumb_"] [data-testid="stButton"] button{{
  width:100%;height:100%;min-height:0;opacity:0;cursor:pointer}}
</style>""", unsafe_allow_html=True)


def eyebrow(text):
    """A small uppercase label above a group of things."""
    st.markdown(f"<p class='eyebrow'>{text}</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached loaders
@st.cache_resource  # load the weights once, not on every click
def get_model():
    return load_model()


@st.cache_data
def get_json(name):
    file = OUTPUT_DIR / name
    return json.loads(file.read_text()) if file.exists() else None


@st.cache_data
def get_samples():
    return {p.stem: p.read_bytes() for p in sorted(SAMPLES_DIR.glob("*"))
            if p.suffix.lower().lstrip(".") in IMAGE_TYPES}


@st.cache_data(max_entries=200, show_spinner=False)
def analyse(image_bytes, fire_threshold, smoke_threshold, show_fire=True, show_smoke=True):
    """Run the back end on one image. Cached, so moving between tabs or changing an
    unrelated control does not run the model again on the same picture."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    image.thumbnail((1600, 1600))  # very large photos are shrunk for display only
    result = predict_image(model, device, image, {"fire": fire_threshold, "smoke": smoke_threshold})
    shown = [b for b in result["boxes"] if (b["type"] == "fire" and show_fire) or (b["type"] == "smoke" and show_smoke)]
    buffer = io.BytesIO()
    draw_result(image, {**result, "boxes": shown}).save(buffer, format="PNG")
    return result, buffer.getvalue()


def status_of(result):
    return "fire" if result["has_fire"] else "smoke" if result["has_smoke"] else "clear"


def banner(result):
    colour, title = STATUS[status_of(result)]
    detail = {"fire": "Flames were found in this image" + (", together with smoke." if result["has_smoke"] else "."),
              "smoke": "No flames found, but smoke is visible. Smoke usually appears before fire can be seen.",
              "clear": "No fire or smoke was found in this image."}[status_of(result)]
    st.markdown(f"<div class='status'><span class='dot' style='background:{colour}'></span><div>"
                f"<div class='title'>{title}</div><div class='detail'>{detail}</div></div></div>",
                unsafe_allow_html=True)


model, device = get_model()
metrics = get_json("metrics.json")
history = get_json("history.json")
samples = get_samples()
defaults = default_thresholds()
mode = "light" if st.get_option("theme.base") == "light" else "dark"   # chart colours follow the page theme


def reset_thresholds():
    st.session_state["fire_threshold"] = round(defaults["fire"], 2)
    st.session_state["smoke_threshold"] = round(defaults["smoke"], 2)


# ------------------------------------------------------------------ header
title, tools = st.columns([5, 1], vertical_alignment="center")
with title:
    st.title("Forest Fire Detection")
    st.markdown("<p class='lede'>One neural network that decides whether an image shows fire or smoke, "
                "and marks where.</p>", unsafe_allow_html=True)
with tools.popover("Settings", icon=":material/tune:", width="stretch"):
    eyebrow("Box confidence")
    thresholds = {
        "fire": st.slider("Fire", 0.05, 0.95, round(defaults["fire"], 2), 0.01, key="fire_threshold",
                          help="A fire box is shown only if the model is at least this confident. "
                               "Lower it to catch more fires, raise it to avoid false boxes."),
        "smoke": st.slider("Smoke", 0.05, 0.95, round(defaults["smoke"], 2), 0.01, key="smoke_threshold",
                           help="A smoke box is shown only if the model is at least this confident. "
                                "Lower it to catch more smoke, raise it to avoid false boxes."),
    }
    st.button("Reset to defaults", on_click=reset_thresholds, width="stretch",
              help="The defaults were chosen on the validation set.")
    eyebrow("Show on the image")
    show_fire = st.toggle("Fire boxes (red)", value=True)
    show_smoke = st.toggle("Smoke boxes (blue)", value=True)

requested = st.query_params.get("tab", "detect")
detect_tab, batch_tab, performance_tab, about_tab = st.tabs(
    list(TABS.values()), default=TABS.get(requested, TABS["detect"]))

# ------------------------------------------------------------------ detect
with detect_tab:
    chooser, output = st.columns([2, 3], gap="large")
    image_bytes, image_name = None, None
    scan_requested = True   # samples are scanned as soon as one is selected

    with chooser:
        source = st.segmented_control("Image source", ["Samples", "Upload", "Camera"], default="Samples",
                                      label_visibility="collapsed") or "Samples"
        if source in ("Upload", "Camera"):
            if source == "Upload":
                chosen = st.file_uploader("Upload any photo, for example one downloaded from the internet",
                                          type=IMAGE_TYPES)
            else:
                chosen = st.camera_input("Point the camera at a scene or at a photo on another screen")
            if chosen is not None:
                image_bytes = chosen.getvalue()
                image_name = chosen.name if source == "Upload" else "camera.jpg"
                # An uploaded or captured image is only analysed after the button is pressed.
                # We remember WHICH image was scanned, so a new upload needs a new press.
                image_id = hashlib.sha1(image_bytes).hexdigest()
                if st.button("Run scan", type="primary", width="stretch"):
                    st.session_state["scanned_image"] = image_id
                scan_requested = st.session_state.get("scanned_image") == image_id
                if scan_requested:
                    st.caption("Scan complete. Upload another image to scan again.")
        elif samples:
            eyebrow("Test images, never used in training")
            names = list(samples)
            selected = st.session_state.setdefault("sample", names[0])
            for start in range(0, len(names), 4):
                for column, name in zip(st.columns(4, gap="small"), names[start:start + 4]):
                    # The key decides the look: "thumb_on_..." is the chosen picture (see the CSS).
                    with column.container(key=f"thumb_on_{name}" if name == selected else f"thumb_{name}"):
                        st.image(samples[name], width="stretch")
                        if st.button(name.replace("_", " "), key=f"pick_{name}"):
                            st.session_state["sample"] = name
                            st.rerun()
            image_bytes, image_name = samples[selected], f"{selected}.jpg"
        else:
            st.info("No sample images found in the samples folder.")

    with output:
        if image_bytes is None:
            st.markdown(f"<div class='status'><span class='dot' style='background:{IDLE}'></span><div>"
                        "<div class='title'>No image yet</div><div class='detail'>Choose an image on the left.</div>"
                        "</div></div>", unsafe_allow_html=True)
        elif not scan_requested:
            st.markdown(f"<div class='status'><span class='dot' style='background:{IDLE}'></span><div>"
                        "<div class='title'>Image ready</div><div class='detail'>Press Run scan to analyse it.</div>"
                        "</div></div>", unsafe_allow_html=True)
            with st.container(key="scan_image"):
                st.image(image_bytes, width="stretch")
                st.caption(f"{image_name} · not scanned yet")
        else:
            with st.spinner("Scanning the image..."):
                result, annotated = analyse(image_bytes, thresholds["fire"], thresholds["smoke"], show_fire, show_smoke)
            fire_boxes = [b for b in result["boxes"] if b["type"] == "fire"]
            smoke_boxes = [b for b in result["boxes"] if b["type"] == "smoke"]
            banner(result)
            with st.container(key="scan_image"):
                st.image(annotated, width="stretch")
                st.caption(f"{image_name} · red box = fire, blue box = smoke")

            a, b, c, d = st.columns(4, gap="small")
            a.metric("Fire", f"{result['fire_probability']:.0%}", border=True)
            b.metric("Smoke", f"{result['smoke_probability']:.0%}", border=True)
            c.metric("Boxes", len(result["boxes"]), border=True)
            d.metric("Time", f"{result['time_ms']:.0f} ms", border=True)
            st.caption("Fire and smoke: how sure the classification head is about the whole image. "
                       f"Boxes: what the detection head marked ({len(fire_boxes)} fire, {len(smoke_boxes)} smoke).")

            if (result["fire_probability"] > 0.5) != bool(fire_boxes):
                st.caption("The two heads disagree about fire: the classifier says "
                           f"{'yes' if result['fire_probability'] > 0.5 else 'no'} and the detector found "
                           f"{len(fire_boxes)} fire box(es). The alert is raised if either one says yes.")
            actions, details = st.columns([1, 2])
            actions.download_button("Download result", annotated, file_name=f"{Path(image_name).stem}_result.png",
                                    mime="image/png", width="stretch")
            if result["boxes"]:
                with details.expander(f"Box details ({len(result['boxes'])})"):
                    table = pd.DataFrame(result["boxes"])
                    table.index = range(1, len(table) + 1)
                    st.dataframe(table, width="stretch", column_config={
                        "confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1,
                                                                      format="percent")})

# ------------------------------------------------------------------ batch scan
with batch_tab:
    st.subheader("Scan many images at once")
    st.caption("For example a folder of frames from a watchtower camera or a drone flight. "
               "Images are listed with the most likely fires first.")
    files = st.file_uploader("Upload images", type=IMAGE_TYPES, accept_multiple_files=True, key="batch",
                             label_visibility="collapsed")
    use_samples = st.toggle("No images to hand? Scan the 16 sample images", value=False)
    batch = [(f.name, f.getvalue()) for f in files] or ([(f"{n}.jpg", b) for n, b in samples.items()] if use_samples else [])
    count = f"{len(batch)} image{'s' if len(batch) != 1 else ''}"

    # Like the single-image scan, the batch only runs after the button is pressed, and
    # a different set of images needs a new press.
    batch_id = hashlib.sha1("".join(f"{name}{len(data)}" for name, data in batch).encode()).hexdigest()
    if batch and st.button(f"Run scan on {count}", type="primary"):
        st.session_state["scanned_batch"] = batch_id
    if batch and st.session_state.get("scanned_batch") != batch_id:
        st.caption(f"{count} ready. Press Run scan to analyse them.")
    elif batch:
        rows = []
        progress = st.progress(0.0, text="Scanning...")
        for i, (name, data) in enumerate(batch):
            result, annotated = analyse(data, thresholds["fire"], thresholds["smoke"])
            thumbnail = Image.open(io.BytesIO(annotated)).convert("RGB")
            thumbnail.thumbnail((160, 160))
            small = io.BytesIO()
            thumbnail.save(small, format="JPEG", quality=80)
            rows.append({"Preview": "data:image/jpeg;base64," + base64.b64encode(small.getvalue()).decode(),
                         "Image": name, "Result": STATUS[status_of(result)][1], "status": status_of(result),
                         "Fire probability": result["fire_probability"],
                         "Smoke probability": result["smoke_probability"],
                         "Fire boxes": sum(b["type"] == "fire" for b in result["boxes"]),
                         "Smoke boxes": sum(b["type"] == "smoke" for b in result["boxes"])})
            progress.progress((i + 1) / len(batch), text=f"Scanning... {i + 1} of {len(batch)}")
        progress.empty()
        table = pd.DataFrame(rows).sort_values(["Fire probability", "Smoke probability"], ascending=False)

        a, b, c, d = st.columns(4)
        a.metric("Images scanned", len(table), border=True)
        b.metric("Fire", int((table["status"] == "fire").sum()), border=True)
        c.metric("Smoke only", int((table["status"] == "smoke").sum()), border=True)
        d.metric("Clear", int((table["status"] == "clear").sum()), border=True)

        st.dataframe(table.drop(columns="status"), hide_index=True, width="stretch", row_height=72,
                     height=min(len(table) * 72 + 40, 1200), column_config={
            "Preview": st.column_config.ImageColumn("Preview", width="small"),
            "Fire probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "Smoke probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})
        st.download_button("Download results as CSV", table.drop(columns=["Preview", "status"]).to_csv(index=False),
                           file_name="fire_scan_results.csv", mime="text/csv")

# ------------------------------------------------------------------ performance
with performance_tab:
    if metrics is None:
        st.info("Run `python src/evaluate.py` to produce the test-set results.")
    else:
        dfire, uav = metrics["dfire"], metrics["uav"]
        which = st.segmented_control("Test set", ["Varied images (D-Fire)", "Drone images (UAVs-FFDB)"],
                                     default="Varied images (D-Fire)", label_visibility="collapsed")
        if which != "Drone images (UAVs-FFDB)":
            st.subheader(f"{dfire['images']:,} varied images the model never saw")
            a, b, c, d, e = st.columns(5)
            a.metric("Fire yes/no", f"{dfire['fire']['accuracy']:.1%}", border=True,
                     help="Share of images where the fire yes/no answer was right.")
            b.metric("Smoke yes/no", f"{dfire['smoke']['accuracy']:.1%}", border=True,
                     help="Share of images where the smoke yes/no answer was right.")
            c.metric("All 4 categories", f"{dfire['category_accuracy']:.1%}", border=True,
                     help="Share of images where both answers were right at once.")
            d.metric("Fire box AP@0.5", f"{dfire['fire_boxes']['ap50']:.2f}", border=True,
                     help="Quality of the fire boxes: 1.0 is perfect. A box is correct if it overlaps "
                          "a true box with IoU of at least 0.5.")
            e.metric("Smoke box AP@0.5", f"{dfire['smoke_boxes']['ap50']:.2f}", border=True)

            left, right = st.columns([3, 2], gap="large")
            with left:
                eyebrow("Confusion matrix")
                st.altair_chart(confusion_chart(dfire["confusion_matrix"], mode), width="stretch")
            with right:
                eyebrow("Whole image: is there fire / smoke?")
                st.dataframe(pd.DataFrame([
                    {"": name.title(), "Precision": f"{q['precision']:.1%}", "Recall": f"{q['recall']:.1%}",
                     "Missed": q["missed"], "False alarms": q["false_alarms"]}
                    for name, q in (("fire", dfire["fire"]), ("smoke", dfire["smoke"]))]),
                    hide_index=True, width="stretch")
                eyebrow("Boxes: is each one in the right place?")
                st.dataframe(pd.DataFrame([
                    {"": name.title(), "AP@0.5": f"{q['ap50']:.3f}", "Precision": f"{q['precision']:.1%}",
                     "Recall": f"{q['recall']:.1%}", "Threshold": f"{q['threshold']:.2f}", "True boxes": q["boxes"]}
                    for name, q in (("fire", dfire["fire_boxes"]), ("smoke", dfire["smoke_boxes"]))]),
                    hide_index=True, width="stretch")
                st.caption("Precision: of what the model reported, how much was right. "
                           "Recall: of what was really there, how much it found.")
        else:
            st.subheader(f"{uav['images']} drone images of one forest site")
            a, b, c, d = st.columns(4)
            a.metric("Fire yes/no", f"{uav['fire']['accuracy']:.1%}", border=True)
            b.metric("Missed fires", uav["fire"]["missed"], border=True)
            c.metric("False alarms", uav["fire"]["false_alarms"], border=True)
            d.metric("Fire box AP@0.5", f"{uav['fire_boxes']['ap50']:.2f}", border=True)
            st.caption(f"Box precision {uav['fire_boxes']['precision']:.1%}, recall {uav['fire_boxes']['recall']:.1%}. "
                       f"Smoke is not annotated in this dataset; on its {uav.get('no_fire_images', 0)} no-fire "
                       f"images, smoke was wrongly reported {uav.get('smoke_false_alarms', 0)} times.")

        if history:
            st.divider()
            st.subheader("Training history")
            table = pd.DataFrame(history).rename(columns={
                "val_accuracy": "Yes/no accuracy", "val_ap_fire": "Fire box AP", "val_ap_smoke": "Smoke box AP",
                "train_loss": "Training loss", "val_loss": "Validation loss"})
            marker = (30.5, "fine-tuning with aerial 'no fire' frames") if len(table) > 30 else None
            left, right = st.columns(2, gap="large")
            with left:
                eyebrow("Validation scores per epoch · higher is better")
                st.altair_chart(line_chart(table, ["Yes/no accuracy", "Fire box AP", "Smoke box AP"], mode,
                                           "Score", y_domain=[0, 1], marker=marker), width="stretch")
            with right:
                eyebrow("Loss per epoch · lower is better")
                st.altair_chart(line_chart(table, ["Training loss", "Validation loss"], mode, "Loss",
                                           value_format=".2f", marker=marker), width="stretch")
            st.caption(f"The saved weights are from epoch {metrics['checkpoint_epoch']}. Validation loss rises in the "
                       "second half while training loss keeps falling: a sign of mild overfitting, which is why only "
                       "the best-scoring epoch is kept.")
            with st.expander("Show the numbers as a table"):
                st.dataframe(table.set_index("epoch").round(3), width="stretch")
        if (OUTPUT_DIR / "test_predictions.png").exists():
            with st.expander("Example predictions on test images"):
                st.image(str(OUTPUT_DIR / "test_predictions.png"), width="stretch")

# ------------------------------------------------------------------ about
with about_tab:
    parameters = sum(p.numel() for p in model.parameters())
    st.subheader("One backbone, two heads")
    st.graphviz_chart(f"""
    digraph {{
      rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.5;
      node [shape=box, style="rounded,filled", fillcolor="{CARD}", color="#cfcabb", fontcolor="{INK}",
            fontname="Inter, Segoe UI, Helvetica, sans-serif", fontsize=12, margin="0.2,0.12"];
      edge [color="#a8a496", fontcolor="{MUTED}", fontname="Inter, Segoe UI, Helvetica, sans-serif", fontsize=10,
            arrowsize=0.7];
      image [label="Image\\nresized to {IMG_W}×{IMG_H}"];
      backbone [label="ResNet-18 backbone\\n(pretrained on ImageNet)"];
      classifier [label="Classification head"];
      detector [label="Detection head\\n{GRID_W}×{GRID_H} grid"];
      answer [label="Smoke?  Fire?", color="{ACCENT}", penwidth=1.5];
      boxes [label="Boxes around\\nsmoke and fire", color="{ACCENT}", penwidth=1.5];
      image -> backbone;
      backbone -> classifier [label="deep features"];
      backbone -> detector [label="detailed + deep features"];
      classifier -> answer;
      detector -> boxes [label="threshold + NMS"];
    }}""", width="stretch")

    steps = [
        ("01", "Input", f"The image is resized to {IMG_W}×{IMG_H} and its pixels are scaled to 0–1."),
        ("02", "Backbone", "ResNet-18, already trained on 1.2 million everyday photos (transfer learning), "
                           "is fine-tuned on fire images."),
        ("03", "Classification head", "Averages the deepest features into 512 numbers and answers two yes/no "
                                      "questions: smoke? fire?"),
        ("04", "Detection head", f"For each of the {GRID_W * GRID_H} grid cells: is a box centred here, where "
                                 "exactly, and how big. Once for smoke, once for fire."),
        ("05", "Post-processing", "Confident cells become boxes; non-max suppression removes duplicates of "
                                  "the same object."),
    ]
    for column, (number, name, text) in zip(st.columns(len(steps)), steps):
        with column.container(border=True, height=210):
            eyebrow(number)
            st.markdown(f"**{name}**")
            st.caption(text)

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Training data")
        st.dataframe(pd.DataFrame([
            {"Dataset": "D-Fire", "Images": "21,527", "Labels": "fire and smoke boxes",
             "Shows": "surveillance cameras, web photos, wildfire camera networks"},
            {"Dataset": "UAVs-FFDB", "Images": "1,643", "Labels": "fire boxes",
             "Shows": "one forest clearing filmed from a drone"},
            {"Dataset": "Aerial 'no fire' frames", "Images": "708", "Labels": "no fire, no smoke",
             "Shows": "fog, cloud, rock, waterfalls, autumn colours from 20 drone videos"},
        ]), hide_index=True, width="stretch")
        st.caption("15,267 images train the model, 3,335 choose the best epoch and the thresholds, and 4,568 "
                   "are kept for the reported results. D-Fire's split comes with the dataset; the drone images are "
                   "split 70/15/15 in blocks of consecutive frames. The aerial frames were added in one last fine-tuning "
                   "epoch, split by video so the scenes in the test set were never seen.")
    with right:
        st.subheader("From version 1 to version 2")
        st.dataframe(pd.DataFrame([
            {"": "Backbone", "Version 1": "small CNN from scratch", "Version 2": "pretrained ResNet-18"},
            {"": "Training images", "Version 1": "1,137 (one site)", "Version 2": "15,267 (many sites)"},
            {"": "Finds", "Version 1": "fire", "Version 2": "fire and smoke"},
            {"": "Drone test set", "Version 1": "100% accuracy", "Version 2": "100% accuracy"},
            {"": "Internet photos", "Version 1": "missed a wildfire", "Version 2": "detected in our checks"},
        ]), hide_index=True, width="stretch")
        st.caption("Version 1 scored 100% on its own test set and then missed a wildfire photo from the "
                   "internet, because it had only ever seen one place. Varied data and transfer learning fixed that.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Limitations")
        st.markdown("""
- No model is right on every photo. Sunsets, fog, clouds and orange lights can cause false alarms; thick fog seen from a drone is still the hardest case.
- Very small or distant flames can be missed, and nearby flames are sometimes merged into one box.
- A fire that fills the whole picture gets few boxes, although the yes/no answer is still right.
- It analyses single images. It does not track a fire over time or estimate its size.
""")
    with right:
        st.subheader("This system")
        facts = (("Running on", "GPU" if device.type == "cuda" else "CPU"), ("Model", "ResNet-18, two heads"),
                 ("Parameters", f"{parameters:,}"), ("Input size", f"{IMG_W} × {IMG_H}"),
                 ("Weights", f"epoch {metrics['checkpoint_epoch']}" if metrics else "not evaluated"),
                 ("Data", "D-Fire (Venâncio et al.), UAVs-FFDB (Mendeley Data, DOI 10.17632/5m98kvdkyt.2)"))
        st.markdown("<dl class='facts'>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in facts) + "</dl>",
                    unsafe_allow_html=True)
