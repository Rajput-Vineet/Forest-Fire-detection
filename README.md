# Forest Fire Detection

One convolutional neural network, written from scratch in PyTorch, that does two jobs on a UAV image:

1. **Classification** – which of four situations the image shows: pre-evening forest, evening forest, pre-evening fire, evening fire.
2. **Detection** – where the fire is, as bounding boxes.

Dataset: UAVs-FFDB (Mendeley Data, DOI 10.17632/5m98kvdkyt.2), raw images and raw annotations only.

## How to run

```powershell
pip install -r requirements.txt   # once, inside your Python environment

python src\prepare_data.py     # 1. build the train / validation / test split
python src\train.py            # 2. train (saves outputs\best_model.pt)
python src\evaluate.py         # 3. score on the test set
python src\predict.py <image or folder>   # 4. try it on any image
```

## Dashboard

```powershell
streamlit run app.py     # opens http://localhost:8501
```

- **Front end:** `app.py` (Streamlit). It handles the page, the upload, the slider and the display.
- **Back end:** `src/inference.py`. It loads the trained weights, runs the model and draws the boxes. The front end calls it; the command-line tool `src/predict.py` calls the same functions.

The dashboard has three tabs: **Detect** (upload an image or pick a test sample), **Model performance** (test-set metrics and figures) and **How it works**.

### Hosting it (Streamlit Community Cloud, free)

1. Put this folder in a public GitHub repository. `.gitignore` already leaves out the 1.3 GB dataset; the app only needs `app.py`, `src/`, `samples/`, `outputs/` and `requirements.txt`.
2. Go to share.streamlit.io, sign in with GitHub, choose the repository and set the main file to `app.py`.
3. It installs `requirements.txt` (the CPU build of PyTorch) and gives a public link.

## Files, in the order the data flows through them

| File | What it does |
|---|---|
| `src/config.py` | All settings in one place: paths, image size, epochs, loss weights. |
| `src/prepare_data.py` | Reads the images and XML annotations, splits them 70/15/15. |
| `src/dataset.py` | Resizes images, applies augmentation, converts boxes into the grid target. |
| `src/model.py` | The network: shared backbone, classification head, detection head. |
| `src/loss.py` | The training objective: classification + objectness + box loss. |
| `src/utils.py` | Grid-to-boxes decoding, non-max suppression, IoU, average precision. |
| `src/train.py` | The training loop. |
| `src/evaluate.py` | Test-set metrics, confusion matrix, example predictions. |
| `src/inference.py` | Back end: load the model, predict one image, draw the result. |
| `src/predict.py` | Runs the trained model on new images from the terminal. |
| `app.py` | Front end: the Streamlit dashboard. |

## How it works

**Input.** Every image is resized to 384 x 288 and its pixels scaled to 0..1.

**Backbone.** Ten 3x3 convolution layers (each followed by batch normalisation and LeakyReLU) with four max-pooling steps. The image shrinks 16 times to an 18 x 24 feature map with 256 channels.

**Classification head.** Averages the feature map into 256 numbers, then one linear layer gives a score for each of the four classes.

**Detection head.** Keeps the 18 x 24 layout. For each of the 432 cells it outputs five numbers: is a fire centred in this cell (objectness), where exactly inside the cell (x, y), and how big the box is (w, h). This is the idea behind YOLO, reduced to one box per cell and one object type.

**Loss.** Cross-entropy for the class (weighted so rare classes count more), binary cross-entropy for objectness (empty cells down-weighted because there are hundreds of them per fire cell), and squared error on the box for cells that contain a fire.

**After the network.** Cells with objectness above a threshold become boxes; non-max suppression removes duplicates of the same fire.

## Decisions worth explaining

- **Raw images, not the authors' augmented set.** The augmented set is transformed copies of the raw images. Splitting it would put versions of the same photo in both train and test. Here the raw images are split first and only the training part is augmented (flip, zoom, mild brightness/contrast).
- **Split by blocks of 10 consecutive frames.** Neighbouring files are frames of the same scene, so a purely random split would still leak near-duplicates into the test set.
- **Threshold chosen on validation, reported on test.** The test set is used once, for the final numbers.
- **Metrics.** Accuracy, per-class precision/recall/F1 and a confusion matrix for classification; AP@0.5 (a box is correct if it overlaps a true box with IoU of at least 0.5) for detection.
