"""Where is the fire? The drone's position, and the spot on the ground under a box.

Drones running PX4 or ArduPilot report their position over MAVLink: as UDP packets
forwarded by the ground-control program (QGroundControl or Mission Planner), or from
the telemetry radio on a serial port. MavlinkTelemetry keeps the newest position in a
background thread; ground_position turns a point in the picture into a latitude and
longitude on the ground.
"""
import math
import threading
import time

EARTH_RADIUS = 6_371_000  # metres
NO_HEADING = 65535        # what GLOBAL_POSITION_INT sends when the heading is unknown


class MavlinkTelemetry:
    """The drone's newest position from a MAVLink connection such as "udpin:0.0.0.0:14550"
    (UDP packets sent to this laptop) or "COM5" (a telemetry radio)."""

    def __init__(self, connection):
        from pymavlink import mavutil  # imported here: only needed when a drone is connected
        self.link = mavutil.mavlink_connection(connection)
        self._position = None
        self._attitude_heading = None  # used when the position message carries no heading
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            message = self.link.recv_match(type=["GLOBAL_POSITION_INT", "ATTITUDE"],
                                           blocking=True, timeout=0.5)
            if message is None:
                continue
            if message.get_type() == "ATTITUDE":
                self._attitude_heading = math.degrees(message.yaw) % 360
                continue
            if message.lat == 0 and message.lon == 0:
                continue  # no GPS fix yet
            heading = message.hdg / 100 if message.hdg != NO_HEADING else self._attitude_heading
            with self._lock:
                self._position = {"lat": message.lat / 1e7, "lon": message.lon / 1e7,
                                  "alt": message.relative_alt / 1000,  # metres above take-off
                                  "heading": heading, "time": time.monotonic()}

    def latest(self, max_age=3.0):
        """The newest position, or None if none arrived in the last max_age seconds."""
        with self._lock:
            position = self._position
        if position is None or time.monotonic() - position["time"] > max_age:
            return None
        return position

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)
        self.link.close()


def ground_position(drone, x, y, camera_pitch=-90.0, camera_fov=80.0, aspect=16 / 9):
    """Latitude, longitude and distance in metres from the drone of the ground seen at
    point (x, y) of the picture, where x and y run from 0 to 1 (left to right, top to
    bottom). drone is a position from MavlinkTelemetry.latest().

    It assumes flat ground at the height of the take-off point, and a camera held level by
    a gimbal, facing the way the drone faces, tilted camera_pitch degrees (-90 = straight
    down, 0 = at the horizon) with a horizontal field of view of camera_fov degrees.
    Returns None if the point is at or above the horizon or the heading is unknown.
    On hilly ground, and for points far from the drone, the estimate gets rougher.
    """
    if drone["heading"] is None or drone["alt"] <= 0:
        return None
    # Direction of the point relative to the centre of the picture.
    tan_half_width = math.tan(math.radians(camera_fov) / 2)
    across = (2 * x - 1) * tan_half_width             # to the right of the centre
    below = (2 * y - 1) * tan_half_width / aspect      # below the centre
    # The ray from the camera through that point, in (forward, right, down) of the drone.
    pitch = math.radians(camera_pitch)
    forward = math.cos(pitch) + below * math.sin(pitch)
    right = across
    down = -math.sin(pitch) + below * math.cos(pitch)
    if down <= 1e-6:
        return None  # the ray never reaches the ground
    # Follow the ray down to the ground, then turn (forward, right) into (north, east).
    scale = drone["alt"] / down
    forward, right = forward * scale, right * scale
    heading = math.radians(drone["heading"])
    north = forward * math.cos(heading) - right * math.sin(heading)
    east = forward * math.sin(heading) + right * math.cos(heading)
    lat = drone["lat"] + math.degrees(north / EARTH_RADIUS)
    lon = drone["lon"] + math.degrees(east / (EARTH_RADIUS * math.cos(math.radians(drone["lat"]))))
    return lat, lon, math.hypot(north, east)
