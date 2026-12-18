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

- **D-Fire:** the [Kaggle version](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo), which is linked from the [D-Fire README](https://github.com/gaia-solutions-on-demand/DFireDataset) and adds a validation split. The model here was trained on it: 14,122 train, 3,099 validation and the official 4,306 test images.
- **UAVs-FFDB:** https://data.mendeley.com/datasets/5m98kvdkyt/2 (the four `*_raw_img.zip` files and `Raw image annotation.zip`; the augmented images are not needed)

## How to run

```powershell
pip install -r requirements.txt   # once, inside your Python environment

python src\prepare_data.py     # 1. combine both datasets, resize the images, build the split
python src\train.py            # 2. train (saves outputs\best_model.pt)
python src\evaluate.py         # 3. score on the test sets
python src\predict.py <image or folder>   # 4. try it on any image
```

Both datasets live in one data folder outside the project: `<your user folder>/datasets/`, or the folder named by the `FIRE_DATA_HOME` environment variable (for example `D:\datasets`, to keep them off a full C: drive). D-Fire goes in `<data folder>/dfire/extracted/`. UAVs-FFDB goes in `<data folder>/uavs_ffdb/`: the images in `images/evening_fire`, `images/evening_forest`, `images/pre_evening_fire` and `images/pre_evening_forest`, and the XML files in `annotations/` (if that folder does not exist, `dataset/raw/` inside the project is used instead). The resized copies are written to `<data folder>/fire_cache/`. Steps 1–3 are only needed to retrain; the trained weights are already in `outputs/`.

**Optional third dataset: aerial "no fire" frames.** On real drone footage the model raised false alarms on fog, low cloud, waterfall spray, pale rock and autumn colours seen from above, which its training data barely contains. `python src\collect_negatives.py` (before step 1) builds a set of such frames: it reads `<data folder>/aerial_negatives/clips.csv`, one row per aerial video with no fire or smoke in it (columns `clip, file, split, category, licence, author, page, url`), downloads any video that is missing, and saves one frame every 2 seconds to `frames/<clip>/`. Every frame of a video goes to that video's split. From training videos it keeps all the frames the current model is fooled by, plus a random share of the rest; validation and test videos are sampled evenly, so the false-alarm rate measured on them is fair. `report.csv` lists how often the current model was fooled on each video. `prepare_data.py` then adds the frames as "aerial negatives", labelled no fire and no smoke. Check the frames by eye before training: one that does show smoke would teach the model to ignore smoke. The list used here has 20 freely licensed Wikimedia Commons clips (fog, cloud, rock, water and spray, autumn colours, snow) giving 708 frames: 369 train, 125 validation, 214 test. The 30-epoch model raised a false alarm on every checked frame of the two foggy clips and on 75–78% of the waterfall-spray frames.

Training keeps the weights of the epoch with the best validation score. `python src\train.py --resume` continues an earlier run and replaces the saved weights only if a later epoch scores higher. `python src\train.py --finetune --epochs 5` instead adjusts the saved model with the aerial "no fire" frames drawn as 12% of each batch (`--negative-share`); it never touches `best_model.pt` but writes `outputs/finetuned.pt` and one file per epoch to `<data folder>/finetune_runs/`, and reports the aerial false-alarm rate on validation after every epoch. To test a candidate without replacing the saved results, run `python src\evaluate.py --weights <file> --output-dir <folder>`, and `python src\live.py --weights <file> --metrics <folder>\metrics.json` to try it on video. On Windows with 8 GB of memory, `--workers 2` avoids "Couldn't open shared file mapping" errors.

## Results

Test-set results of the weights in `outputs/`, as shown on the dashboard: 30 epochs of training, then one fine-tuning epoch with the aerial "no fire" frames (`python src\train.py --finetune`). Yes/no answers use a probability of 0.5; boxes use the confidence thresholds chosen on the validation set.

| D-Fire test set (4,306 images) | Fire | Smoke |
|---|---|---|
| Yes/no accuracy | 97.7% | 96.8% |
| Images missed | 60 | 84 |
| False alarms | 39 | 56 |
| Box AP@0.5 | 0.450 | 0.673 |

On the four categories (nothing, smoke only, fire only, both) the accuracy is 94.7%. On the 262 UAVs-FFDB test images every fire / no-fire answer is right and the fire-box AP@0.5 is 0.913.

**What the fine-tuning changed.** It was done because the 30-epoch model raised false alarms on real drone footage. The test videos below were never used in training.

| | Before (epoch 30) | After fine-tuning |
|---|---|---|
| False alarms on 214 aerial "no fire" test frames (fog, rock, spray, autumn colours) | 35.0% | **4.7%** |
| UAVs-FFDB fire-box AP@0.5 | 0.879 | **0.913** |
| D-Fire smoke images missed (of 4,306) | **59** | 84 |
| D-Fire box AP@0.5, fire / smoke | **0.473 / 0.684** | 0.450 / 0.673 |

On 8 real Wikimedia Commons videos (5 with fire or smoke, 3 without), both versions detect all 5. On the 3 without, the share of time a false alarm is on falls from 3% / 12% / 75% to 2% / 3% / 41% (autumn forest, hazy ridges, foggy forest), and false fire alarms on a smoke-only drone clip fall from 7 to 1. Thick fog is still the weakest case. The trade is a little less smoke found on D-Fire's ground-level photos for far fewer false alarms from the air, which is what matters on a drone. Later fine-tuning epochs kept D-Fire at its old level but let more false alarms back in (13.6% on the aerial test frames after 5 epochs), so the first epoch was kept. The YOLOv8n comparison below was made with the 30-epoch weights.

## Comparison with YOLOv8n

To see whether the classification head is worth having, YOLOv8n was trained on the same images, at the same size (384 px) and for the same 30 epochs, and both were scored by the same code. Every threshold below was chosen on the validation set. YOLOv8n has no yes/no output, so its most confident box is used.

| D-Fire test set | This model | YOLOv8n |
|---|---|---|
| Box mAP@0.5 (fire and smoke) | 0.578 | **0.705** |
| Fire-or-smoke images detected | **98.8%** | 95.4% |
| False alarms on images with neither | **1.5%** | 6.0% |
| Parameters | 12.5 M | **3.1 M** |

YOLOv8n draws better boxes, especially around large fires. The classification head gives more reliable alarms, mainly for smoke; for fire alone the difference is small. Using this model's own boxes instead of its classification head raises the false alarms to 3.7%, so the gain comes from the head, not from the backbone. The details, with significance tests, are in `results/`.

To repeat the comparison (after steps 1–3 above):

```powershell
pip install -r requirements-experiments.txt
python experiments\yolo_prepare.py   # write YOLO labels for the same split
python experiments\yolo_train.py     # train YOLOv8n (about 45 min on an RTX 2050)
python experiments\compare.py        # score both models -> results\comparison.json
python experiments\analysis.py       # significance tests, box sizes, similar images -> results\analysis.json
python experiments\analysis2.py      # alarm scores from the classifier, own boxes and YOLOv8n -> results\analysis2.json
python experiments\figures.py        # figures -> results\figures\
python experiments\qual.py           # example predictions -> results\figures\qual.png
```

The trained YOLOv8n weights are in `outputs/yolov8n_best.pt`.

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

## Live video (drone ground station)

`src/live.py` runs the model on live video on the laptop: the drone sends its video, the laptop checks every frame it can, draws the boxes and raises an alarm. It needs OpenCV with window support, which the dashboard does not:

```powershell
pip install -r requirements-live.txt   # once

python src\live.py                                       # the laptop's webcam
python src\live.py --source flight.mp4                   # a drone video, played in real time
python src\live.py --source flight.mp4 --every-frame     # check every frame of a recording, as fast as possible
python src\live.py --source rtsp://192.168.0.10:8554/live --record   # a live stream, also saved as video
python src\live.py --source rtsp://... --mavlink udpin:0.0.0.0:14550 --camera-pitch -60   # ...with the drone's GPS
```

The source is a webcam number, a video file or any stream address FFmpeg can open (`rtsp://`, `rtmp://`, `http://`, `udp://`). In the window: **q** or **Esc** quits, **space** pauses, **s** saves a snapshot. `--no-window` runs without a window and only prints and saves the alarms.

- **No lag.** Frames are read in a background thread and only the newest one is kept. If the model is ever slower than the camera, old frames are skipped instead of queueing up, so the picture stays in step with the drone. A dropped stream is reconnected automatically.
- **A warning when the video stops.** If no frame arrives for 2 seconds (`--signal-timeout`), for example when the drone flies out of range, the last picture is darkened under an amber **NO VIDEO SIGNAL** banner, so an old "CLEAR" is never taken for the current state. The loss and the return of the video are both written to `alerts.csv`, with the drone's position if it is known.
- **A steady alarm.** One frame can be wrong, so the alarm goes on when at least 60% of the frames from the last second show fire (or smoke) and goes off when 20% or fewer do. `--alarm-window`, `--alarm-on` and `--alarm-off` change these values.
- **A record of every alarm.** Each run writes to `outputs/live/<date-time>/`: `alerts.csv` (when each fire or smoke alarm started and ended, its highest score and its length), a picture with boxes from the moment each alarm started, the same frame without boxes in `raw/` (so false alarms can be added to the training data), and with `--record` the annotated video.
- **Where the fire is.** With `--mavlink`, the drone's position is read from a PX4 or ArduPilot drone over MAVLink (`src/telemetry.py`) and shown at the bottom of the window. Have QGroundControl or Mission Planner forward MAVLink to UDP port 14550 on the laptop and use `--mavlink udpin:0.0.0.0:14550`, or give the telemetry radio's port, e.g. `--mavlink COM5`. Each alarm row in `alerts.csv` then gets the drone's latitude, longitude, height and heading, and an estimate of where on the ground the fire or smoke is: the ray through the centre of its most confident box, followed down to the ground. For that, give the camera's tilt with `--camera-pitch` (-90 = straight down, the default) and its horizontal field of view with `--camera-fov` (default 80°). The estimate assumes flat ground at the take-off height and a gimbal that keeps the camera level, so it gets rougher on hills and for fires far from the drone. DJI drones do not send MAVLink, so with them the position columns stay empty.

Speed on the RTX 2050 laptop, playing a real 1080p, 30 fps aerial video in real time: with the window and recording on, 29.4 of the 30 frames per second are checked, 22 ms from a frame arriving to it being shown. On the CPU alone (no window), 14 frames per second with 88 ms delay; the frames the model has no time for are skipped. Checking every frame of a recording as fast as possible (`--every-frame`) runs at 35 frames per second for 1080p; 4K video is limited to about 10 by decoding it. Three things keep big frames fast: OpenCV shrinks each frame to twice the model's size before PIL does the last step as in training (on 490 frames of real aerial video this changed 1.4% of the yes/no answers, less than the 5.1% that saving the frame as a JPEG changes), the window gets a shrunken copy, and the recording is encoded in a background thread.

### Tests

```powershell
python -m pytest tests     # about 15 seconds
```

`tests/test_live.py` checks the alarm (one odd frame does not raise it, a steady fire does, it clears within a second), the lost-video warning, the frame reader on a real video file, a whole run on a simulated drone stream that stops for a second, and that a wrong `--mavlink` port stops the run cleanly. `tests/test_telemetry.py` checks the ground-position estimate against cases worked out by hand, and reading positions from a simulated drone over MAVLink.

## Files, in the order the data flows through them

| File | What it does |
|---|---|
| `src/config.py` | All settings in one place: paths, image size, epochs, learning rates, loss weights. |
| `src/collect_negatives.py` | Optional: frames with no fire or smoke from aerial videos, to cut false alarms. |
| `src/prepare_data.py` | Reads the datasets and their label formats, resizes the images, builds the split. |
| `src/dataset.py` | Applies augmentation and converts boxes into the grid target. |
| `src/model.py` | The network: pretrained ResNet-18 backbone, classification head, detection head. |
| `src/loss.py` | The training objective: classification + objectness + box-overlap loss. |
| `src/utils.py` | Grid-to-boxes decoding, non-max suppression, IoU, average precision. |
| `src/train.py` | The training loop. |
| `src/evaluate.py` | Test-set metrics, confusion matrix, example predictions. |
| `src/inference.py` | Back end: load the model, predict one image, draw the result. |
| `src/predict.py` | Runs the trained model on new images from the terminal. |
| `src/live.py` | Runs the trained model on live video (webcam, video file or drone stream) with a steady alarm. |
| `src/telemetry.py` | The drone's GPS position over MAVLink, and the ground position under a box. |
| `tests/` | Tests for the live detector and the GPS code. |
| `src/charts.py` | The dashboard's interactive charts. |
| `app.py` | Front end: the Streamlit dashboard. |
| `experiments/` | The YOLOv8n comparison and the analyses behind it. |
| `results/` | Their outputs: comparison numbers, statistics and figures. |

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
- **UAVs-FFDB split by blocks of 10 consecutive frames.** Neighbouring files are frames of the same scene, so a purely random split would leak near-duplicates into the test set. D-Fire is used with the split of its Kaggle version, whose test set is the official one.
- **Thresholds chosen on validation, reported on test.** The test set is never used for training or for choosing thresholds.
- **Metrics.** Accuracy, precision and recall for the yes/no questions; AP@0.5 (a box is correct if it overlaps a true box with IoU of at least 0.5) for detection, separately for fire and smoke and separately for each dataset.
