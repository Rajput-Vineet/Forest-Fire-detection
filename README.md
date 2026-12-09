# Forest Fire Detection

One neural network, written in PyTorch, that does two jobs on an image:

1. **Classification** – does the image contain smoke, and does it contain fire (so: nothing, smoke only, fire only, or both).
2. **Detection** – where they are, as bounding boxes around each fire and each smoke cloud.

It is trained on two datasets so that it works on photos from many places, not just one:

| Dataset | Images | Labels | What it shows |
|---|---|---|---|
| [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset) (Venâncio et al.) | 21,527 | fire and smoke boxes | surveillance cameras, web photos, wildfire camera networks |
| [UAVs-FFDB](https://data.mendeley.com/datasets/5m98kvdkyt/2) (Mendeley Data, DOI 10.17632/5m98kvdkyt.2) | 1,643 | fire boxes | one forest clearing filmed from a drone |

The datasets are not stored in this repository. Download them from the links above:

- **D-Fire:** https://github.com/gaia-solutions-on-demand/DFireDataset (the download links are in its README)
- **UAVs-FFDB:** https://data.mendeley.com/datasets/5m98kvdkyt/2 (download all files: the four image zips and `raw_annotation.zip`)

## How to run

```powershell
pip install -r requirements.txt   # once, inside your Python environment

python src\prepare_data.py     # 1. combine both datasets, resize the images, build the split
python src\train.py            # 2. train (saves outputs\best_model.pt)
python src\evaluate.py         # 3. score on the test sets
python src\predict.py <image or folder>   # 4. try it on any image
```

`prepare_data.py` expects UAVs-FFDB unzipped into `dataset/raw/` (as `images/` and `annotations/`) and D-Fire extracted in `<your user folder>/datasets/dfire/extracted/`. Steps 1–3 are only needed to retrain; the trained weights are already in `outputs/`.

## Dashboard

```powershell
streamlit run app.py     # opens http://localhost:8501
```

- **Front end:** `app.py` (Streamlit). It handles the page, the upload, the sliders and the display.
- **Back end:** `src/inference.py`. It loads the trained weights, runs the model and draws the boxes. The front end calls it; the command-line tool `src/predict.py` calls the same functions.

- **Charts:** `src/charts.py` (Altair). The interactive confusion matrix and training-history charts.
- **Look:** `.streamlit/config.toml` sets the colours, the Inter font and the corner radius; a short block of CSS at the top of `app.py` does the rest. The style sits between dark and bright: a warm off-white page, white cards with thin beige borders, serif headings (Newsreader), and one burnt-orange accent. Strong colour is kept for the fire / smoke / clear status.

The dashboard has four tabs:

| Tab | What it does |
|---|---|
| **Detect** | Pick a sample, upload a photo or use the webcam. Shows an alert banner, the image with boxes, the fire and smoke probabilities, and a button to download the result. |
| **Batch scan** | Upload many images at once. Lists them with the most likely fires first and exports the results as CSV. |
| **Performance** | Test-set results for each dataset, an interactive confusion matrix and the training history. |
| **How it works** | The architecture diagram, the pipeline step by step, the data and the limitations. |

An uploaded or captured image is analysed only after **Run scan** is pressed; picking a sample scans it straight away. The **Settings** button at the top right holds the two box-confidence thresholds (with a reset button) and switches to hide fire or smoke boxes. The system details are at the bottom of the **How it works** tab.

It is hosted on Streamlit Community Cloud, which rebuilds automatically whenever a new commit is pushed to GitHub.

## Files, in the order the data flows through them

| File | What it does |
|---|---|
| `src/config.py` | All settings in one place: paths, image size, epochs, learning rates, loss weights. |
| `src/prepare_data.py` | Reads both datasets and their two label formats, resizes the images, builds the split. |
| `src/dataset.py` | Applies augmentation and converts boxes into the grid target. |
| `src/model.py` | The network: pretrained ResNet-18 backbone, classification head, detection head. |
| `src/loss.py` | The training objective: classification + objectness + box-overlap loss. |
| `src/utils.py` | Grid-to-boxes decoding, non-max suppression, IoU, average precision. |
| `src/train.py` | The training loop. |
| `src/evaluate.py` | Test-set metrics, confusion matrix, example predictions. |
| `src/inference.py` | Back end: load the model, predict one image, draw the result. |
| `src/predict.py` | Runs the trained model on new images from the terminal. |
| `src/charts.py` | The dashboard's interactive charts. |
| `app.py` | Front end: the Streamlit dashboard. |

## How it works

**Input.** Every image is resized to 384 x 288 and its pixels scaled to 0..1.

**Backbone (transfer learning).** ResNet-18, a standard 18-layer convolutional network whose weights were already trained on ImageNet (1.2 million everyday photos). It starts out knowing general visual features such as edges, textures and shapes, and is fine-tuned on fire images with a small learning rate. Its last two stages are used: an 18 x 24 map with 256 channels (fine detail) and a 9 x 12 map with 512 channels (the most abstract view).

**Classification head.** Averages the 9 x 12 map into 512 numbers, then one linear layer answers two yes/no questions: smoke? fire?

**Detection head.** Works on the 18 x 24 grid, using the detailed map combined with the abstract map enlarged to the same size. For each of the 432 cells it outputs five numbers for smoke and five for fire: is a box centred in this cell (objectness), where exactly inside the cell (x, y), and how big the box is (w, h). This is the idea behind YOLO, reduced to one box per cell per object type.

**Loss.** Binary cross-entropy for the two yes/no questions, binary cross-entropy for objectness (empty cells down-weighted because there are hundreds of them per object cell), and a box loss of 1 minus the generalised IoU between the predicted and true box.

**After the network.** Cells with objectness above a threshold become boxes; non-max suppression removes duplicates of the same object.

## Decisions worth explaining

- **Why a second dataset and a pretrained backbone.** The first version was a small CNN trained from scratch on the drone images alone. It scored 100% classification accuracy on its own test set and then failed on a wildfire photo from the internet: it had only ever seen one clearing with small campfires. Varied data and a pretrained backbone are the two standard remedies. (That first version is in the git history.)
- **Smoke is not labelled in UAVs-FFDB.** For those images the smoke part of the loss is switched off, so the model is never wrongly taught "there is no smoke here".
- **Augmentation on training images only.** Flip, zoom and brightness/contrast/saturation changes.
- **UAVs-FFDB split by blocks of 10 consecutive frames.** Neighbouring files are frames of the same scene, so a purely random split would leak near-duplicates into the test set. D-Fire is used with the split it ships with.
- **Thresholds chosen on validation, reported on test.** The test set is used once, for the final numbers.
- **Metrics.** Accuracy, precision and recall for the yes/no questions; AP@0.5 (a box is correct if it overlaps a true box with IoU of at least 0.5) for detection, separately for fire and smoke and separately for each dataset.
