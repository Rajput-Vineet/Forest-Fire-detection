"""Step 8: real-time fire and smoke detection on live video, for a ground station.

The drone (or any camera) sends its video to this laptop. This script reads the video,
runs the trained model on each frame, draws the boxes and raises a steady alarm.

Run:  python src/live.py                                     # the laptop's webcam
      python src/live.py --source flight.mp4                 # a drone video, played in real time
      python src/live.py --source flight.mp4 --every-frame   # check every frame, as fast as possible
      python src/live.py --source rtsp://192.168.0.10:8554/live --record   # a live stream, also saved
      python src/live.py --source rtsp://... --mavlink udpin:0.0.0.0:14550 # ...with the drone's GPS

The source is a webcam number, a video file, or a stream address that FFmpeg can open
(rtsp://, rtmp://, http://, udp://). Keys in the window: q or Esc quit, space pause,
s save a snapshot.

Each run writes to outputs/live/<date-time>/: alerts.csv (when each alarm started and
ended), a picture of the scene when each alarm started (with boxes, plus the plain frame
in raw/ for adding to the training data) and, with --record, the annotated video.
With --mavlink, alerts.csv also gets the drone's position and an estimate of where on
the ground the fire or smoke is (see telemetry.py).
"""
import argparse
import csv
import os
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image

from config import CHECKPOINT, IMG_H, IMG_W, OBJECTS, OUTPUT_DIR
from inference import default_thresholds, load_model, predict_image
from telemetry import MavlinkTelemetry, ground_position

WINDOW = "Forest fire detection - live"
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
# OpenCV colours are blue, green, red. Same colours as the dashboard: red fire, blue smoke.
BOX_COLOURS = {"fire": (30, 30, 230), "smoke": (255, 130, 30)}
STATUS_COLOURS = {"fire": (20, 20, 200), "smoke": (200, 110, 20), "clear": (60, 140, 40)}
MAX_DISPLAY_WIDTH = 1280  # larger video is shown smaller (but recorded at full size)


def open_capture(source):
    """Open a webcam (a number), a video file or a network stream."""
    if source.isdigit():
        # DirectShow opens webcams quickly on Windows; elsewhere let OpenCV choose.
        return cv2.VideoCapture(int(source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if "://" in source:
        # Ask FFmpeg not to buffer: even a one-second buffer makes the view lag behind the
        # drone. RTSP over TCP, because lost UDP packets show up as smeared frames.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
    return cv2.VideoCapture(source, cv2.CAP_FFMPEG)


class FrameReader:
    """Reads frames in a background thread.

    Live video: only the newest frame is kept. If the model is ever slower than the
    camera, old frames are dropped instead of queueing up, so the picture never falls
    behind the drone. Video files are played at their own frame rate in the same way,
    which makes a recording behave like a live stream. With every_frame=True a file is
    instead handed over frame by frame, none skipped, as fast as the model can go.
    """

    def __init__(self, source, every_frame=False):
        self.source = source
        self.is_file = not source.isdigit() and "://" not in source
        self.every_frame = every_frame and self.is_file
        self.capture = open_capture(source)
        if not self.capture.isOpened():
            raise SystemExit(f"Could not open the video source: {source}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0  # some cameras and streams report 0
        self.frames_read = 0
        self.paused = False
        self.ended = False
        self._queue = queue.Queue(maxsize=8 if self.every_frame else 1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        next_due = time.perf_counter()
        while not self._stop.is_set():
            if self.paused:
                time.sleep(0.05)
                next_due = time.perf_counter()
                continue
            ok, frame = self.capture.read()
            if not ok:
                if self.is_file:
                    break  # end of the video
                # A drone's video link drops out now and then: wait and reconnect.
                print("No video signal, reconnecting...")
                self.capture.release()
                time.sleep(2)
                self.capture = open_capture(self.source)
                continue
            self.frames_read += 1
            item = (self.frames_read, time.perf_counter(), frame)
            if self.every_frame:
                self._put_waiting(item)
                continue
            try:
                self._queue.get_nowait()  # throw away the frame nobody has taken yet
            except queue.Empty:
                pass
            self._queue.put(item)
            if self.is_file:  # play the file at its own speed, as a camera would
                next_due += 1 / self.fps
                time.sleep(max(0.0, next_due - time.perf_counter()))
        self._put_waiting(None)  # tells read() that the video has ended

    def _put_waiting(self, item):
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def read(self, timeout=0.05):
        """The next frame as (number, time it was captured, image), or None if no new frame
        came within the timeout. After the end of a video, self.ended is True."""
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if item is None:
            self.ended = True
        return item

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        if not self._thread.is_alive():  # never release while the thread is still reading
            self.capture.release()


class Alarm:
    """Turns the model's frame-by-frame answers into a steady alarm.

    Single frames are noisy: a sunlit roof can look like fire in one frame, and real
    smoke can be missed in another. So the alarm goes on only when at least on_ratio of
    the frames from the last `window` seconds saw fire (or smoke), and goes off only
    when no more than off_ratio of them did.
    """

    def __init__(self, window=1.0, on_ratio=0.6, off_ratio=0.2, min_frames=3):
        self.window, self.on_ratio, self.off_ratio = window, on_ratio, off_ratio
        self.min_frames = min_frames
        self.recent = deque()  # (time, seen) for the frames inside the window
        self.active = False
        self.started_at = None
        self.peak = 0.0  # highest score while the alarm is on

    def update(self, t, seen, score):
        """Add one frame. Returns "start" or "end" when the alarm changes, otherwise None."""
        self.recent.append((t, seen))
        while self.recent[0][0] < t - self.window:
            self.recent.popleft()
        ratio = sum(s for _, s in self.recent) / len(self.recent)
        if self.active:
            self.peak = max(self.peak, score)
            if ratio <= self.off_ratio:
                self.active = False
                return "end"
        elif len(self.recent) >= self.min_frames and ratio >= self.on_ratio:
            self.active, self.started_at, self.peak = True, t, score
            return "start"
        return None


class SignalWatch:
    """Notices when the video stops arriving, for example when the drone flies out of
    range. Without it the window would keep showing the last picture and its old status,
    and an old "CLEAR" could be taken for the current state."""

    def __init__(self, timeout=2.0, now=None):
        self.timeout = timeout
        self.last_frame = time.perf_counter() if now is None else now
        self.lost = False

    def frame(self, now):
        """A frame arrived. Returns how long the video was gone if it had been lost, else None."""
        gap = now - self.last_frame if self.lost else None
        self.last_frame, self.lost = now, False
        return gap

    def check(self, now):
        """No frame this time. Returns True once, at the moment the video counts as lost."""
        if not self.lost and now - self.last_frame > self.timeout:
            self.lost = True
            return True
        return False

    def restart(self, now):
        """Start counting again, e.g. after a pause, when no frames are expected."""
        self.last_frame, self.lost = now, False


class Recorder:
    """Writes the annotated video in a background thread, so that encoding (about 15 ms a
    frame at 1080p) does not hold up the detection."""

    def __init__(self, path, fps, size):
        self.size = size
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self._queue = queue.Queue(maxsize=60)  # if encoding falls this far behind, wait for it
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while (item := self._queue.get()) is not None:
            frame, repeats = item
            for _ in range(repeats):
                self.writer.write(frame)

    def write(self, frame, repeats=1):
        """Add a frame (shown `repeats` times). The frame must not be changed afterwards."""
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)  # the stream changed size after a reconnect
        self._queue.put((frame, repeats))

    def close(self):
        self._queue.put(None)
        self._thread.join()
        self.writer.release()


def predict_frame(model, device, frame, thresholds):
    """predict_image for an OpenCV frame, made fast for big frames, with the boxes scaled
    back to the full frame.

    The training images were shrunk with PIL, which takes about 30 ms on a 1080p frame.
    So OpenCV first shrinks the frame to twice the model's size (quick, 1-2 ms), and PIL
    does the last step as in training. Compared with PIL on the whole frame, on 490 frames
    of real aerial video, this changed 1.4% of the yes/no answers; saving the frame as a
    JPEG, as every training image was, changes 5.1%.
    """
    height, width = frame.shape[:2]
    if width > 2 * IMG_W:
        frame = cv2.resize(frame, (2 * IMG_W, 2 * IMG_H), interpolation=cv2.INTER_AREA)
    result = predict_image(model, device, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                           thresholds)
    # predict_image gives the boxes in pixels of the image it was handed; scale to the full frame.
    small_height, small_width = frame.shape[:2]
    scale_x, scale_y = width / small_width, height / small_height
    for box in result["boxes"]:
        box["x1"], box["x2"] = round(box["x1"] * scale_x), round(box["x2"] * scale_x)
        box["y1"], box["y2"] = round(box["y1"] * scale_y), round(box["y2"] * scale_y)
    return result


def show(frame):
    """Show a frame in the window, shrunk first: OpenCV scales big frames slowly itself."""
    if frame.shape[1] > MAX_DISPLAY_WIDTH:
        height = round(frame.shape[0] * MAX_DISPLAY_WIDTH / frame.shape[1])
        frame = cv2.resize(frame, (MAX_DISPLAY_WIDTH, height), interpolation=cv2.INTER_AREA)
    cv2.imshow(WINDOW, frame)


def score(result, name):
    """How sure the model is that the frame shows fire (or smoke): the classifier's
    probability or its most confident box, whichever is higher."""
    return max([result[f"{name}_probability"]] +
               [box["confidence"] for box in result["boxes"] if box["type"] == name])


def locate(result, name, drone, frame, args):
    """Where on the ground the fire (or smoke) is: under the centre of its most confident
    box, or under the centre of the picture if the model saw it but drew no box.
    Returns (lat, lon, distance from the drone in metres), or None."""
    if drone is None:
        return None
    height, width = frame.shape[:2]
    boxes = [box for box in result["boxes"] if box["type"] == name]  # most confident first
    x, y = 0.5, 0.5
    if boxes:
        x = (boxes[0]["x1"] + boxes[0]["x2"]) / 2 / width
        y = (boxes[0]["y1"] + boxes[0]["y2"]) / 2 / height
    return ground_position(drone, x, y, args.camera_pitch, args.camera_fov, width / height)


def latest_position(telemetry):
    """The drone's newest position, or None without a MAVLink connection or a recent fix."""
    return telemetry.latest() if telemetry is not None else None


def location_columns(drone, target):
    """The position columns of alerts.csv (empty when unknown)."""
    columns = ["", "", "", ""]
    if drone is not None:
        heading = "" if drone["heading"] is None else f"{drone['heading']:.0f}"
        columns = [f"{drone['lat']:.7f}", f"{drone['lon']:.7f}", f"{drone['alt']:.1f}", heading]
    if target is not None:
        return columns + [f"{target[0]:.7f}", f"{target[1]:.7f}", f"{target[2]:.0f}"]
    return columns + ["", "", ""]


def gps_text(telemetry, drone):
    if telemetry is None:
        return None
    if drone is None:
        return "GPS: waiting for the drone's position"
    heading = "?" if drone["heading"] is None else f"{drone['heading']:.0f}"
    return f"GPS {drone['lat']:.6f}, {drone['lon']:.6f}   alt {drone['alt']:.0f} m   heading {heading}"


def draw_overlay(frame, result, alarms, fps, delay_ms, device, footer=None):
    """Draw the boxes, a status bar and (if given) a footer line onto the frame."""
    height, width = frame.shape[:2]
    scale = max(0.45, width / 1600)
    thick = max(1, round(scale * 2))
    line = max(2, width // 400)
    fire, smoke = alarms["fire"].active, alarms["smoke"].active
    status = ("FIRE + SMOKE ALERT" if fire and smoke else "FIRE ALERT" if fire else
              "SMOKE ALERT" if smoke else "CLEAR")
    (_, status_h), status_base = cv2.getTextSize(status, FONT, scale * 1.2, thick + 1)
    bar_h = status_h + status_base + 16  # height of the status bar across the top

    for box in sorted(result["boxes"], key=lambda b: b["type"] == "fire"):  # fire drawn on top
        colour = BOX_COLOURS[box["type"]]
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, line)
        label = f"{box['type']} {box['confidence']:.0%}"
        (text_w, text_h), base = cv2.getTextSize(label, FONT, scale, thick)
        label_h = text_h + base + 4
        # Label above the box; if the status bar is in the way, just inside its top edge.
        top = y1 - label_h if y1 - label_h >= bar_h else max(y1, bar_h)
        cv2.rectangle(frame, (x1, top), (x1 + text_w + 6, top + label_h), colour, -1)
        cv2.putText(frame, label, (x1 + 3, top + text_h + 2), FONT, scale, WHITE, thick, cv2.LINE_AA)

    colour = STATUS_COLOURS["fire" if fire else "smoke" if smoke else "clear"]
    cv2.rectangle(frame, (0, 0), (width, bar_h), colour, -1)
    cv2.putText(frame, status, (10, 8 + status_h), FONT, scale * 1.2, WHITE, thick + 1, cv2.LINE_AA)
    info = (f"fire {result['fire_probability']:.0%}  smoke {result['smoke_probability']:.0%}   "
            f"{fps:.0f} fps  {delay_ms:.0f} ms  {device.type.upper()}")
    (info_w, _), _ = cv2.getTextSize(info, FONT, scale, thick)
    cv2.putText(frame, info, (width - info_w - 10, 8 + status_h), FONT, scale, WHITE, thick, cv2.LINE_AA)
    if footer:
        (foot_w, foot_h), base = cv2.getTextSize(footer, FONT, scale, thick)
        cv2.rectangle(frame, (0, height - foot_h - base - 12), (foot_w + 20, height), (40, 40, 40), -1)
        cv2.putText(frame, footer, (10, height - base - 6), FONT, scale, WHITE, thick, cv2.LINE_AA)


def draw_no_signal(frame, seconds):
    """The last picture, darkened, under a banner saying how long the video has been gone."""
    frame = cv2.convertScaleAbs(frame, alpha=0.35)
    width = frame.shape[1]
    scale = max(0.45, width / 1600)
    thick = max(1, round(scale * 2))
    text = f"NO VIDEO SIGNAL for {seconds:.0f} s - last picture shown, status unknown"
    (_, text_h), base = cv2.getTextSize(text, FONT, scale * 1.2, thick + 1)
    cv2.rectangle(frame, (0, 0), (width, text_h + base + 16), (0, 170, 255), -1)  # amber
    cv2.putText(frame, text, (10, 8 + text_h), FONT, scale * 1.2, (0, 0, 0), thick + 1, cv2.LINE_AA)
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description="Real-time fire and smoke detection on live video.")
    parser.add_argument("--source", default="0",
                        help="webcam number, video file or stream address (default: 0, the first webcam)")
    parser.add_argument("--every-frame", action="store_true",
                        help="video files: check every frame as fast as possible instead of playing in real time")
    parser.add_argument("--record", action="store_true", help="also save the annotated video")
    parser.add_argument("--no-window", action="store_true",
                        help="do not show the video; alarms are still printed and saved")
    parser.add_argument("--conf", type=float, default=None,
                        help="minimum box confidence (default: the values chosen by evaluate.py)")
    parser.add_argument("--alarm-window", type=float, default=1.0,
                        help="seconds of video the alarm looks back over (default 1.0)")
    parser.add_argument("--alarm-on", type=float, default=0.6,
                        help="share of those frames that must see fire or smoke to raise the alarm (default 0.6)")
    parser.add_argument("--alarm-off", type=float, default=0.2,
                        help="the alarm ends when the share falls to this (default 0.2)")
    parser.add_argument("--mavlink", default=None,
                        help="read the drone's GPS over MAVLink, e.g. udpin:0.0.0.0:14550 or COM5")
    parser.add_argument("--camera-pitch", type=float, default=-90.0,
                        help="camera tilt in degrees: -90 straight down (default), 0 at the horizon")
    parser.add_argument("--camera-fov", type=float, default=80.0,
                        help="the camera's horizontal field of view in degrees (default 80)")
    parser.add_argument("--signal-timeout", type=float, default=2.0,
                        help="seconds without a frame before the video counts as lost (default 2)")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR / "live"),
                        help="where each run's folder is made (default outputs/live)")
    parser.add_argument("--weights", default=str(CHECKPOINT),
                        help="model file to use (default outputs/best_model.pt)")
    parser.add_argument("--metrics", default=str(OUTPUT_DIR / "metrics.json"),
                        help="metrics.json from evaluate.py holding that model's box thresholds")
    args = parser.parse_args(argv)
    thresholds = ({name: args.conf for name in OBJECTS} if args.conf is not None
                  else default_thresholds(Path(args.metrics)))

    # Connect to the drone first: a wrong port should stop the run before anything is opened.
    telemetry = None
    if args.mavlink:
        try:
            telemetry = MavlinkTelemetry(args.mavlink)
        except Exception as error:  # pymavlink raises different errors for serial and network ports
            raise SystemExit(f"Could not open the MAVLink connection {args.mavlink}: {error}")

    model, device = load_model(args.weights)
    # The first run on the GPU is slow while it sets itself up, so do it before the video starts.
    predict_image(model, device, Image.new("RGB", (IMG_W, IMG_H)), thresholds)

    reader = FrameReader(args.source, args.every_frame)
    run_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d-%H%M%S")
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    log_file = (run_dir / "alerts.csv").open("w", newline="")
    log = csv.writer(log_file)
    log.writerow(["clock_time", "video_time_s", "event", "score", "boxes", "duration_s", "snapshot",
                  "drone_lat", "drone_lon", "drone_alt_m", "heading_deg",
                  "target_lat", "target_lon", "target_distance_m"])
    signal = SignalWatch(args.signal_timeout)
    alarms = {name: Alarm(args.alarm_window, args.alarm_on, args.alarm_off) for name in ("fire", "smoke")}
    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    print(f"Reading {args.source} ({reader.fps:.0f} fps) on {device.type.upper()}. Saving to {run_dir}")
    if not args.no_window:
        print("Keys: q or Esc quit, space pause, s snapshot")
    writer, shown = None, None
    processed, last_index, fps, delay_total, t = 0, 0, 0.0, 0.0, 0.0
    last_done = None
    started = time.perf_counter()
    try:
        while not reader.ended:
            item = reader.read()
            if item is None:
                now = time.perf_counter()
                if not reader.paused and signal.check(now):
                    print(f"[{t:7.1f} s] NO VIDEO SIGNAL for {args.signal_timeout:.0f} s")
                    log.writerow([datetime.now().isoformat(timespec="seconds"), f"{t:.2f}", "signal_lost",
                                  "", "", "", ""] + location_columns(latest_position(telemetry), None))
                    log_file.flush()
                if signal.lost and shown is not None and not args.no_window:
                    show(draw_no_signal(shown, now - signal.last_frame))
            else:
                index, captured, frame = item
                gap = signal.frame(captured)
                result = predict_frame(model, device, frame, thresholds)
                # Time in the video: for a file its position (so --every-frame, which runs
                # faster than real time, still counts seconds of video), else the clock.
                t = index / reader.fps if reader.is_file else captured - started
                if gap is not None:
                    print(f"[{t:7.1f} s] Video back after {gap:.1f} s")
                    log.writerow([datetime.now().isoformat(timespec="seconds"), f"{t:.2f}", "signal_back",
                                  "", "", f"{gap:.1f}", ""] + location_columns(latest_position(telemetry), None))
                    log_file.flush()
                events = []
                for name, alarm in alarms.items():
                    change = alarm.update(t, result[f"has_{name}"], score(result, name))
                    if change:
                        events.append((name, change, alarm))
                # Alarms that start on this frame share one picture, named after all of them.
                starting = [name for name, change, _ in events if change == "start"]
                snapshot = f"{index:06d}_{'_'.join(starting)}.jpg" if starting else ""
                raw = frame.copy() if starting else None

                now = time.perf_counter()
                if last_done is not None:  # smoothed frames per second
                    rate = 1 / max(now - last_done, 1e-6)
                    fps = rate if fps == 0 else 0.9 * fps + 0.1 * rate
                last_done = now
                delay_ms = (now - captured) * 1000  # from the frame arriving to it being shown
                drone = latest_position(telemetry)
                draw_overlay(frame, result, alarms, fps, delay_ms, device, gps_text(telemetry, drone))
                if snapshot:
                    cv2.imwrite(str(run_dir / snapshot), frame)
                    cv2.imwrite(str(run_dir / "raw" / snapshot), raw)

                for name, change, alarm in events:
                    boxes = sum(box["type"] == name for box in result["boxes"])
                    target = locate(result, name, drone, frame, args) if change == "start" else None
                    if change == "start":
                        duration = ""
                        where = (f", at {target[0]:.6f}, {target[1]:.6f}, {target[2]:.0f} m from the drone"
                                 if target else "")
                        print(f"[{t:7.1f} s] {name.upper()} ALARM ON  (score {alarm.peak:.0%}, "
                              f"{boxes} boxes{where})")
                    else:
                        duration = f"{t - alarm.started_at:.1f}"
                        print(f"[{t:7.1f} s] {name} alarm off after {duration} s (peak {alarm.peak:.0%})")
                    log.writerow([datetime.now().isoformat(timespec="seconds"), f"{t:.2f}", f"{name}_{change}",
                                  f"{alarm.peak:.2f}", boxes, duration, snapshot if change == "start" else ""]
                                 + location_columns(drone, target))
                if events:
                    log_file.flush()

                if args.record:
                    if writer is None:
                        writer = Recorder(run_dir / "annotated.mp4", reader.fps, (frame.shape[1], frame.shape[0]))
                    # Write the frame once for every camera frame since the last one, so the
                    # frames that were skipped don't make the recording play too fast.
                    writer.write(frame, max(1, min(index - last_index, int(reader.fps * 2))))
                last_index = index

                if not args.no_window:
                    if shown is None:  # first frame: size the window to fit the screen
                        width = min(frame.shape[1], MAX_DISPLAY_WIDTH)
                        cv2.resizeWindow(WINDOW, width, round(frame.shape[0] * width / frame.shape[1]))
                    show(frame)
                shown = frame
                processed += 1
                delay_total += delay_ms

            if not args.no_window:
                key = cv2.waitKey(1) & 0xFF
                closed = shown is not None and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                if key in (ord("q"), 27) or closed:
                    break
                if key == ord(" "):
                    reader.paused = not reader.paused
                    signal.restart(time.perf_counter())  # no frames come while paused
                if key == ord("s") and shown is not None:
                    name = f"{last_index:06d}_snapshot.jpg"
                    cv2.imwrite(str(run_dir / name), shown)
                    print("Saved", run_dir / name)
    except KeyboardInterrupt:
        pass
    finally:
        for name, alarm in alarms.items():  # close any alarm still on, so the log is complete
            if alarm.active:
                log.writerow([datetime.now().isoformat(timespec="seconds"), f"{t:.2f}", f"{name}_end",
                              f"{alarm.peak:.2f}", "", f"{t - alarm.started_at:.1f}", ""]
                             + location_columns(latest_position(telemetry), None))
        log_file.close()
        reader.close()
        if telemetry is not None:
            telemetry.close()
        if writer is not None:
            writer.close()  # waits for the frames still being encoded
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    print(f"Checked {processed} of {reader.frames_read} frames in {elapsed:.1f} s "
          f"({processed / max(elapsed, 1e-6):.1f} per second, average delay "
          f"{delay_total / max(processed, 1):.0f} ms). Saved in {run_dir}")


if __name__ == "__main__":
    main()
