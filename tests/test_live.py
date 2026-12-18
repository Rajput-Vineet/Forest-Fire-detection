"""Tests for live.py: the alarm, the lost-signal watch, the frame reader, and whole runs."""
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import live
from live import Alarm, FrameReader, Recorder, SignalWatch, location_columns, predict_frame, score

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def feed(alarm, answers, fps=10, start=0.0):
    """Give the alarm one answer per frame; return the changes ("start"/"end") with their frame."""
    changes = []
    for i, seen in enumerate(answers):
        change = alarm.update(start + i / fps, seen, 0.9 if seen else 0.1)
        if change:
            changes.append((i, change))
    return changes


# ---------------------------------------------------------------- the alarm

def test_one_odd_frame_does_not_raise_the_alarm():
    assert feed(Alarm(), [False] * 10 + [True] + [False] * 10) == []


def test_steady_fire_raises_and_clears_the_alarm():
    alarm = Alarm()  # 1 s window, on at 60%, off at 20%
    changes = feed(alarm, [True] * 20 + [False] * 20)
    assert [change for _, change in changes] == ["start", "end"]
    start_frame, end_frame = changes[0][0], changes[1][0]
    assert start_frame == 2   # needs 3 frames in the window before it can go on
    assert 20 < end_frame <= 30  # goes off within a second once the fire is gone


def test_alarm_holds_between_the_two_thresholds():
    alarm = Alarm()
    feed(alarm, [True] * 10)
    assert alarm.active
    # Half of the frames see fire: below "on" but above "off", so it stays on.
    feed(alarm, [True, False] * 10, start=1.0)
    assert alarm.active


def test_alarm_remembers_its_peak_score():
    alarm = Alarm()
    for i, value in enumerate([0.7, 0.8, 0.95, 0.6]):
        alarm.update(i / 10, True, value)
    assert alarm.peak == pytest.approx(0.95)


def test_score_is_the_higher_of_classifier_and_boxes():
    result = {"fire_probability": 0.3, "smoke_probability": 0.9,
              "boxes": [{"type": "fire", "confidence": 0.8}, {"type": "smoke", "confidence": 0.5}]}
    assert score(result, "fire") == pytest.approx(0.8)
    assert score(result, "smoke") == pytest.approx(0.9)


# ---------------------------------------------------------------- lost video

def test_signal_watch():
    watch = SignalWatch(timeout=2.0, now=0.0)
    assert watch.frame(0.5) is None       # normal frame
    assert not watch.check(2.0)           # 1.5 s without a frame: still fine
    assert watch.check(2.6)               # 2.1 s: lost, reported once...
    assert not watch.check(3.0)           # ...not again
    assert watch.lost
    assert watch.frame(4.0) == pytest.approx(3.5)  # back, after 3.5 s
    assert not watch.lost


def test_signal_watch_restart_after_pause():
    watch = SignalWatch(timeout=2.0, now=0.0)
    watch.restart(10.0)                   # e.g. unpaused at 10 s
    assert not watch.check(11.0)


def test_location_columns_are_empty_without_gps():
    assert location_columns(None, None) == [""] * 7
    drone = {"lat": 30.0, "lon": 78.0, "alt": 80.0, "heading": None}
    assert location_columns(drone, None)[:4] == ["30.0000000", "78.0000000", "80.0", ""]


# ---------------------------------------------------------------- reading video

@pytest.fixture
def video_file(tmp_path):
    """A short video: 20 frames, each with its number written in as the pixel value."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(20):
        writer.write(np.full((48, 64, 3), i * 10, np.uint8))
    writer.release()
    return path


def test_reader_every_frame_reads_the_whole_file_in_order(video_file):
    reader = FrameReader(str(video_file), every_frame=True)
    numbers, brightness = [], []
    while not reader.ended:
        item = reader.read(timeout=1.0)
        if item is not None:
            numbers.append(item[0])
            brightness.append(int(item[2].mean()))
    reader.close()
    assert numbers == list(range(1, 21))
    assert brightness == sorted(brightness)  # the frames came in order
    assert reader.fps == pytest.approx(30)


def test_reader_rejects_a_missing_file(tmp_path):
    with pytest.raises(SystemExit):
        FrameReader(str(tmp_path / "missing.mp4"))


def test_recorder_writes_every_frame_and_repeat(tmp_path):
    path = tmp_path / "out.mp4"
    recorder = Recorder(path, 30, (64, 48))
    repeats = [1, 2, 1, 3, 1]
    for i, n in enumerate(repeats):
        recorder.write(np.full((48, 64, 3), i * 40, np.uint8), n)
    recorder.write(np.zeros((96, 128, 3), np.uint8))  # a different size is scaled to fit
    recorder.close()
    capture = cv2.VideoCapture(str(path))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == sum(repeats) + 1


# ---------------------------------------------------------------- the model on big frames

@pytest.fixture(scope="module")
def model_and_device():
    return live.load_model()


def test_predict_frame_matches_predict_image_on_a_big_frame(model_and_device):
    """The fast path (OpenCV shrinks first) gives the same verdict and the boxes in the same
    places, in full-frame pixels, as running predict_image on the whole 1080p frame."""
    model, device = model_and_device
    thresholds = live.default_thresholds()
    frame = cv2.resize(cv2.imread(str(SAMPLES / "drone_fire_1.jpg")), (1920, 1080))
    fast = predict_frame(model, device, frame, thresholds)
    slow = live.predict_image(model, device, live.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                              thresholds)
    assert fast["has_fire"] and slow["has_fire"]
    assert fast["fire_probability"] == pytest.approx(slow["fire_probability"], abs=0.05)
    best_fast = next(b for b in fast["boxes"] if b["type"] == "fire")
    best_slow = next(b for b in slow["boxes"] if b["type"] == "fire")
    for key in ("x1", "y1", "x2", "y2"):  # within 1% of the frame width
        assert best_fast[key] == pytest.approx(best_slow[key], abs=20)


# ---------------------------------------------------------------- whole runs

class StallingStream:
    """Stands in for FrameReader: a 30 fps live stream that stops for 1.2 s halfway."""

    def __init__(self, source, every_frame=False):
        self.fps, self.is_file, self.paused, self.ended, self.frames_read = 30.0, False, False, False, 0
        self.due = [i / 30 for i in range(10)] + [1.5 + i / 30 for i in range(10)]
        self.start = time.perf_counter()

    def read(self, timeout=0.05):
        if self.frames_read == len(self.due):
            self.ended = True
            return None
        wait = self.start + self.due[self.frames_read] - time.perf_counter()
        if wait > timeout:
            time.sleep(timeout)
            return None
        time.sleep(max(0.0, wait))
        self.frames_read += 1
        return self.frames_read, time.perf_counter(), np.full((288, 384, 3), 90, np.uint8)

    def close(self):
        pass


def test_run_logs_lost_and_returning_video(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "FrameReader", StallingStream)
    live.main(["--source", "drone", "--no-window", "--signal-timeout", "0.5",
               "--output-dir", str(tmp_path)])
    run_dir = next(tmp_path.iterdir())
    with open(run_dir / "alerts.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    events = [row["event"] for row in rows]
    assert events == ["signal_lost", "signal_back"]
    gap = float(rows[1]["duration_s"])
    assert 1.0 < gap < 2.0  # the stream stopped for about 1.2 s


def test_bad_mavlink_port_stops_before_anything_is_opened(tmp_path):
    with pytest.raises(SystemExit, match="Could not open the MAVLink connection"):
        live.main(["--source", "0", "--no-window", "--mavlink", "COM250",
                   "--output-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []  # no run folder was made
