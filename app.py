"""The front end: a Streamlit dashboard for the forest fire model.

Run:  streamlit run app.py

This file only handles what the user sees and clicks. All model work is done by the
back end in src/inference.py; the charts are defined in src/charts.py.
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
TABS = {"detect": ":material/search: Detect", "batch": ":material/photo_library: Batch scan",
        "performance": ":material/monitoring: Performance", "about": ":material/schema: How it works"}
# Alert colours. Each is always shown together with an icon and a label.
STATUS = {
    "fire": ("#dc3c3d", "🔥", "FIRE DETECTED"),
    "smoke": ("#fbb315", "⚠️", "SMOKE DETECTED"),
    "clear": ("#0aac23", "✅", "ALL CLEAR"),
}

st.set_page_config(page_title="Forest Fire Detection", page_icon="🔥", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.4rem;padding-bottom:2rem}
/* Sidebar: remove the empty band at the top and tighten the spacing between cards. */
[data-testid="stSidebarHeader"]{height:2.2rem;min-height:2.2rem;padding-top:.4rem;padding-bottom:0}
[data-testid="stSidebarUserContent"]{padding-top:0}
/* The scanned image: never taller than 400px, whatever its shape, and centred. */
.st-key-scan_image [data-testid="stFullScreenFrame"]{display:flex;justify-content:center}
.st-key-scan_image img{max-height:400px!important;width:auto!important;max-width:100%!important;
  object-fit:contain;border-radius:.5rem;display:block;margin:0 auto}
.st-key-scan_image [data-testid="stCaptionContainer"]{text-align:center}
</style>""", unsafe_allow_html=True)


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
def analyse(image_bytes, fire_threshold, smoke_threshold, show_fire=True, show_smoke=True, show_areas=True):
    """Run the back end on one image. Cached, so moving between tabs or changing an
    unrelated control does not run the model again on the same picture."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    image.thumbnail((1600, 1600))  # very large photos are shrunk for display only
    result = predict_image(model, device, image, {"fire": fire_threshold, "smoke": smoke_threshold})
    shown = [b for b in result["boxes"] if (b["type"] == "fire" and show_fire) or (b["type"] == "smoke" and show_smoke)]
    buffer = io.BytesIO()
    draw_result(image, {**result, "boxes": shown}, show_areas).save(buffer, format="PNG")
    return result, buffer.getvalue()


def status_of(result):
    return "fire" if result["has_fire"] else "smoke" if result["has_smoke"] else "clear"


def banner(result):
    colour, icon, title = STATUS[status_of(result)]
    detail = {"fire": "Flames were found in this image" + (", together with smoke." if result["has_smoke"] else "."),
              "smoke": "No flames found, but smoke is visible. Smoke usually appears before fire can be seen.",
              "clear": "No fire or smoke was found in this image."}[status_of(result)]
    st.markdown(
        f"<div style='border-left:6px solid {colour};background:{colour}26;padding:14px 18px;border-radius:8px;"
        f"margin-bottom:12px'><div style='font-size:1.45rem;font-weight:700;letter-spacing:.02em'>{icon} {title}</div>"
        f"<div style='opacity:.85'>{detail}</div></div>", unsafe_allow_html=True)


model, device = get_model()
metrics = get_json("metrics.json")
history = get_json("history.json")
samples = get_samples()
defaults = default_thresholds()
mode = "light" if st.get_option("theme.base") == "light" else "dark"   # chart colours follow the page theme

# ------------------------------------------------------------------ sidebar
def reset_thresholds():
    st.session_state["fire_threshold"] = round(defaults["fire"], 2)
    st.session_state["smoke_threshold"] = round(defaults["smoke"], 2)


with st.sidebar:
    st.markdown("### 🔥 Control panel")

    with st.container(border=True):
        st.markdown("**:material/tune: Confidence thresholds**")
        thresholds = {
            "fire": st.slider("Fire", 0.05, 0.95, round(defaults["fire"], 2), 0.01, key="fire_threshold",
                              help="A fire box is shown only if the model is at least this confident. "
                                   "Lower it to catch more fires, raise it to avoid false boxes."),
            "smoke": st.slider("Smoke", 0.05, 0.95, round(defaults["smoke"], 2), 0.01, key="smoke_threshold",
                               help="A smoke box is shown only if the model is at least this confident. "
                                    "Lower it to catch more smoke, raise it to avoid false boxes."),
        }
        st.button("Reset to defaults", on_click=reset_thresholds, icon=":material/restart_alt:", width="stretch",
                  help="The defaults were chosen on the validation set.")

    with st.container(border=True):
        st.markdown("**:material/visibility: Show on the image**")
        show_fire = st.toggle("Fire boxes (red)", value=True)
        show_smoke = st.toggle("Smoke boxes (blue)", value=True)
        show_areas = st.toggle("Fire and smoke areas", value=True,
                               help="Shades the part of the image where the classifier saw fire (red) or smoke "
                                    "(blue). Boxes mark fires the detector can treat as single objects; a fire "
                                    "that fills the picture gets few boxes, and the shaded area shows its extent. "
                                    "The outline is approximate.")

    with st.container(border=True):
        st.markdown("**:material/info: System**")
        for label, value in (("Device", "GPU" if device.type == "cuda" else "CPU"),
                             ("Model", "ResNet-18"),
                             ("Input size", f"{IMG_W} × {IMG_H}"),
                             ("Weights", f"epoch {metrics['checkpoint_epoch']}" if metrics else "not evaluated")):
            name, content = st.columns([2, 3])
            name.caption(label)
            content.caption(f"**{value}**")

    st.caption("Trained on D-Fire (Venâncio et al.) and UAVs-FFDB (Mendeley Data, DOI 10.17632/5m98kvdkyt.2).")

# ------------------------------------------------------------------ header
st.title("🔥 Forest Fire Detection")
st.markdown("One neural network that decides whether an image shows **fire** or **smoke** and marks where.  \n"
            ":orange-badge[Classification + detection] :blue-badge[ResNet-18 backbone] "
            ":gray-badge[Trained on 16,644 images] :gray-badge[Tested on 4,568 unseen images]")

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
                if st.button("Run scan", type="primary", icon=":material/search:", width="stretch"):
                    st.session_state["scanned_image"] = image_id
                scan_requested = st.session_state.get("scanned_image") == image_id
                if scan_requested:
                    st.caption(":material/check_circle: Scan complete. Upload another image to scan again.")
        elif samples:
            st.caption("Images from the test sets, never used in training. Pick one:")
            names = list(samples)
            selected = st.session_state.setdefault("sample", names[0])
            for start in range(0, len(names), 4):
                for column, name in zip(st.columns(4), names[start:start + 4]):
                    column.image(samples[name], width="stretch")
                    if column.button("Selected" if name == selected else "Select", key=f"pick_{name}",
                                     type="primary" if name == selected else "secondary", width="stretch",
                                     help=name.replace("_", " ")):
                        st.session_state["sample"] = name
                        st.rerun()
            image_bytes, image_name = samples[selected], f"{selected}.jpg"
        else:
            st.info("No sample images found in the samples folder.")

    with output:
        if image_bytes is None:
            st.info("Choose an image on the left to run the model.", icon=":material/image:")
        elif not scan_requested:
            st.info("Image ready. Press **Run scan** to analyse it.", icon=":material/hourglass_empty:")
            with st.container(key="scan_image"):
                st.image(image_bytes, width="stretch")
                st.caption(f"{image_name} · not scanned yet")
        else:
            with st.spinner("Scanning the image..."):
                result, annotated = analyse(image_bytes, thresholds["fire"], thresholds["smoke"], show_fire, show_smoke,
                                            show_areas)
            fire_boxes = [b for b in result["boxes"] if b["type"] == "fire"]
            smoke_boxes = [b for b in result["boxes"] if b["type"] == "smoke"]
            banner(result)
            with st.container(key="scan_image"):
                st.image(annotated, width="stretch")
                st.caption(f"{image_name} · red = fire, blue = smoke · box = detector, shaded area = classifier")
                if show_areas and result["area_share"]:
                    st.caption(" · ".join(f"{name.capitalize()} area ≈ {share:.0%} of the image"
                                          for name, share in sorted(result["area_share"].items())))

            st.markdown("**Whole-image probability** (classification head)")
            fire_meter, smoke_meter = st.columns(2, gap="medium")
            fire_meter.progress(result["fire_probability"], text=f"Fire  {result['fire_probability']:.1%}")
            smoke_meter.progress(result["smoke_probability"], text=f"Smoke  {result['smoke_probability']:.1%}")
            fire_tile, smoke_tile, time_tile = st.columns(3, gap="small")
            fire_tile.metric("Fire boxes", len(fire_boxes), border=True)
            smoke_tile.metric("Smoke boxes", len(smoke_boxes), border=True)
            time_tile.metric("Model time", f"{result['time_ms']:.0f} ms", border=True)

            if (result["fire_probability"] > 0.5) != bool(fire_boxes):
                st.info("The two heads disagree about fire: the classifier says "
                        f"{'yes' if result['fire_probability'] > 0.5 else 'no'} and the detector found "
                        f"{len(fire_boxes)} fire box(es). The alert is raised if either one says yes.")
            actions, details = st.columns([1, 2])
            actions.download_button("Download result", annotated, file_name=f"{Path(image_name).stem}_result.png",
                                    mime="image/png", icon=":material/download:", width="stretch")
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
    files = st.file_uploader("Upload images", type=IMAGE_TYPES, accept_multiple_files=True, key="batch")
    use_samples = st.toggle("No images to hand? Scan the 16 sample images", value=False)
    batch = [(f.name, f.getvalue()) for f in files] or ([(f"{n}.jpg", b) for n, b in samples.items()] if use_samples else [])

    # Like the single-image scan, the batch only runs after the button is pressed, and
    # a different set of images needs a new press.
    batch_id = hashlib.sha1("".join(f"{name}{len(data)}" for name, data in batch).encode()).hexdigest()
    if batch:
        if st.button(f"Run scan on {len(batch)} image{'s' if len(batch) != 1 else ''}", type="primary",
                     icon=":material/search:"):
            st.session_state["scanned_batch"] = batch_id
    if batch and st.session_state.get("scanned_batch") != batch_id:
        st.info(f"{len(batch)} image{'s' if len(batch) != 1 else ''} ready. Press **Run scan** to analyse them.",
                icon=":material/hourglass_empty:")
    elif batch:
        rows = []
        progress = st.progress(0.0, text="Scanning...")
        for i, (name, data) in enumerate(batch):
            result, annotated = analyse(data, thresholds["fire"], thresholds["smoke"])
            thumbnail = Image.open(io.BytesIO(annotated)).convert("RGB")
            thumbnail.thumbnail((160, 160))
            small = io.BytesIO()
            thumbnail.save(small, format="JPEG", quality=80)
            _, icon, title = STATUS[status_of(result)]
            rows.append({"Preview": "data:image/jpeg;base64," + base64.b64encode(small.getvalue()).decode(),
                         "Image": name, "Result": f"{icon} {title.title()}", "status": status_of(result),
                         "Fire probability": result["fire_probability"],
                         "Smoke probability": result["smoke_probability"],
                         "Fire boxes": sum(b["type"] == "fire" for b in result["boxes"]),
                         "Smoke boxes": sum(b["type"] == "smoke" for b in result["boxes"])})
            progress.progress((i + 1) / len(batch), text=f"Scanning... {i + 1} of {len(batch)}")
        progress.empty()
        table = pd.DataFrame(rows).sort_values(["Fire probability", "Smoke probability"], ascending=False)

        a, b, c, d = st.columns(4)
        a.metric("Images scanned", len(table), border=True)
        b.metric("🔥 Fire", int((table["status"] == "fire").sum()), border=True)
        c.metric("⚠️ Smoke only", int((table["status"] == "smoke").sum()), border=True)
        d.metric("✅ Clear", int((table["status"] == "clear").sum()), border=True)

        st.dataframe(table.drop(columns="status"), hide_index=True, width="stretch", row_height=72,
                     height=min(len(table) * 72 + 40, 1200), column_config={
            "Preview": st.column_config.ImageColumn("Preview", width="small"),
            "Fire probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "Smoke probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})
        st.download_button("Download results as CSV", table.drop(columns=["Preview", "status"]).to_csv(index=False),
                           file_name="fire_scan_results.csv", mime="text/csv", icon=":material/download:")
    else:
        st.info("Upload one or more images to scan them.", icon=":material/photo_library:")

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
            a.metric("Fire yes/no accuracy", f"{dfire['fire']['accuracy']:.1%}", border=True)
            b.metric("Smoke yes/no accuracy", f"{dfire['smoke']['accuracy']:.1%}", border=True)
            c.metric("4-category accuracy", f"{dfire['category_accuracy']:.1%}", border=True)
            d.metric("Fire box AP@0.5", f"{dfire['fire_boxes']['ap50']:.2f}", border=True,
                     help="Quality of the fire boxes: 1.0 is perfect. A box is correct if it overlaps "
                          "a true box with IoU of at least 0.5.")
            e.metric("Smoke box AP@0.5", f"{dfire['smoke_boxes']['ap50']:.2f}", border=True)

            left, right = st.columns([3, 2], gap="large")
            with left:
                st.markdown("**Confusion matrix** — where the classification goes right and wrong")
                st.altair_chart(confusion_chart(dfire["confusion_matrix"], mode), width="stretch")
            with right:
                st.markdown("**Whole image: is there fire / smoke?**")
                st.dataframe(pd.DataFrame([
                    {"": name.title(), "Precision": f"{q['precision']:.1%}", "Recall": f"{q['recall']:.1%}",
                     "Missed": q["missed"], "False alarms": q["false_alarms"]}
                    for name, q in (("fire", dfire["fire"]), ("smoke", dfire["smoke"]))]),
                    hide_index=True, width="stretch")
                st.markdown("**Boxes: is each one in the right place?**")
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
            a.metric("Fire yes/no accuracy", f"{uav['fire']['accuracy']:.1%}", border=True)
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
            marker = (30.5, "fine-tuning with corrected labels") if len(table) > 30 else None
            left, right = st.columns(2, gap="large")
            with left:
                st.markdown("**Validation scores after each epoch** (higher is better)")
                st.altair_chart(line_chart(table, ["Yes/no accuracy", "Fire box AP", "Smoke box AP"], mode,
                                           "Score", y_domain=[0, 1], marker=marker), width="stretch")
            with right:
                st.markdown("**Loss after each epoch** (lower is better)")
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
    ink, muted, fill = ("#efefef", "#9c9c9c", "#2c2c2c") if mode == "dark" else ("#191919", "#666666", "#f1f1f1")
    st.subheader("One backbone, two heads")
    st.graphviz_chart(f"""
    digraph {{
      rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.5;
      node [shape=box, style="rounded,filled", fillcolor="{fill}", color="{muted}", fontcolor="{ink}",
            fontname="Segoe UI, Helvetica, sans-serif", fontsize=12, margin="0.18,0.10"];
      edge [color="{muted}", fontcolor="{muted}", fontname="Segoe UI, Helvetica, sans-serif", fontsize=10];
      image [label="Image\\nresized to {IMG_W}×{IMG_H}"];
      backbone [label="ResNet-18 backbone\\n(pretrained on ImageNet)"];
      classifier [label="Classification head"];
      detector [label="Detection head\\n{GRID_W}×{GRID_H} grid"];
      answer [label="Smoke?  Fire?", color="#f47230", penwidth=2];
      boxes [label="Boxes around\\nsmoke and fire", color="#f47230", penwidth=2];
      image -> backbone;
      backbone -> classifier [label="deep features"];
      backbone -> detector [label="detailed + deep features"];
      classifier -> answer;
      detector -> boxes [label="threshold + NMS"];
    }}""", width="stretch")

    steps = [
        ("1 · Input", f"The image is resized to {IMG_W}×{IMG_H} and its pixels are scaled to 0–1."),
        ("2 · Backbone", "ResNet-18, already trained on 1.2 million everyday photos (transfer learning), "
                         "is fine-tuned on fire images."),
        ("3 · Classification head", "Averages the deepest features into 512 numbers and answers two yes/no "
                                    "questions: smoke? fire?"),
        ("4 · Detection head", f"For each of the {GRID_W * GRID_H} grid cells: is a box centred here, where "
                               "exactly, and how big. Once for smoke, once for fire."),
        ("5 · Post-processing", "Confident cells become boxes; non-max suppression removes duplicates of "
                                "the same object."),
    ]
    for column, (title, text) in zip(st.columns(len(steps)), steps):
        with column.container(border=True, height=200):
            st.markdown(f"**{title}**")
            st.caption(text)
    st.caption(f"The model has {parameters:,} parameters.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Training data")
        st.dataframe(pd.DataFrame([
            {"Dataset": "D-Fire", "Images": "21,527", "Labels": "fire and smoke boxes",
             "Shows": "surveillance cameras, web photos, wildfire camera networks"},
            {"Dataset": "UAVs-FFDB", "Images": "1,643", "Labels": "fire boxes",
             "Shows": "one forest clearing filmed from a drone"},
        ]), hide_index=True, width="stretch")
        st.caption("70% of the images train the model, 15% choose the best epoch and the thresholds, "
                   "and the last 15% are used once, for the reported results.")
    with right:
        st.subheader("From version 1 to version 2")
        st.dataframe(pd.DataFrame([
            {"": "Backbone", "Version 1": "small CNN from scratch", "Version 2": "pretrained ResNet-18"},
            {"": "Training images", "Version 1": "1,137 (one site)", "Version 2": "16,644 (many sites)"},
            {"": "Finds", "Version 1": "fire", "Version 2": "fire and smoke"},
            {"": "Drone test set", "Version 1": "100% accuracy", "Version 2": "100% accuracy"},
            {"": "Internet photos", "Version 1": "missed a wildfire", "Version 2": "detected in our checks"},
        ]), hide_index=True, width="stretch")
        st.caption("Version 1 scored 100% on its own test set and then missed a wildfire photo from the "
                   "internet, because it had only ever seen one place. Varied data and transfer learning fixed that.")

    st.subheader("Limitations")
    st.markdown("""
- No model is right on every photo. Sunsets, fog, clouds and orange lights can cause false alarms.
- Very small or distant flames can be missed, and nearby flames are sometimes merged into one box.
- It analyses single images. It does not track a fire over time or estimate its size.
""")
