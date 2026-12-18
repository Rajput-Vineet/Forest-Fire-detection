"""Tests for telemetry.py: the ground-position geometry, and reading MAVLink over UDP."""
import math
import socket
import time

import pytest

from telemetry import EARTH_RADIUS, MavlinkTelemetry, ground_position

DRONE = {"lat": 12.0, "lon": 77.0, "alt": 100.0, "heading": 0.0}
METRES_PER_DEGREE_LAT = math.pi * EARTH_RADIUS / 180
METRES_PER_DEGREE_LON = METRES_PER_DEGREE_LAT * math.cos(math.radians(DRONE["lat"]))


def metres_from_drone(result):
    """(north, east, distance) in metres from the drone's position."""
    lat, lon, distance = result
    return ((lat - DRONE["lat"]) * METRES_PER_DEGREE_LAT,
            (lon - DRONE["lon"]) * METRES_PER_DEGREE_LON, distance)


# Each case is worked out by hand. The drone is 100 m up; field of view 90 degrees, so the
# picture's half-width covers as many metres on the ground as the drone is high.
@pytest.mark.parametrize("label, heading, x, y, pitch, north, east", [
    ("straight down, centre: right under the drone", 0, 0.5, 0.5, -90, 0, 0),
    ("straight down, right edge, facing north: east", 0, 1.0, 0.5, -90, 0, 100),
    ("straight down, right edge, facing east: south", 90, 1.0, 0.5, -90, -100, 0),
    ("straight down, top edge (16:9), facing north", 0, 0.5, 0.0, -90, 100 * 9 / 16, 0),
    ("tilted 45 deg, centre, facing north: as far ahead as high", 0, 0.5, 0.5, -45, 100, 0),
    ("tilted 45 deg, centre, facing west", 270, 0.5, 0.5, -45, 0, -100),
    ("tilted 30 deg, centre, facing north", 0, 0.5, 0.5, -30, 100 / math.tan(math.radians(30)), 0),
])
def test_ground_position(label, heading, x, y, pitch, north, east):
    result = ground_position({**DRONE, "heading": heading}, x, y, pitch, 90)
    got_north, got_east, distance = metres_from_drone(result)
    assert got_north == pytest.approx(north, abs=0.5), label
    assert got_east == pytest.approx(east, abs=0.5), label
    assert distance == pytest.approx(math.hypot(north, east), abs=0.5), label


def test_no_ground_position_above_the_horizon():
    assert ground_position(DRONE, 0.5, 0.0, 0, 90) is None


def test_no_ground_position_without_heading_or_height():
    assert ground_position({**DRONE, "heading": None}, 0.5, 0.5) is None
    assert ground_position({**DRONE, "alt": 0.0}, 0.5, 0.5) is None


# ---------------------------------------------------------------- MAVLink over UDP

def free_udp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def send_until(telemetry, port, condition, lat, lon, heading_cdeg, yaw_deg=0.0, seconds=3.0):
    """Act as a drone sending its position until condition(telemetry.latest()) holds."""
    from pymavlink import mavutil
    drone = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=1)
    try:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            drone.mav.attitude_send(0, 0, 0, math.radians(yaw_deg), 0, 0, 0)
            drone.mav.global_position_int_send(0, int(lat * 1e7), int(lon * 1e7), 600_000, 80_000,
                                               0, 0, 0, heading_cdeg)
            if condition(telemetry.latest()):
                return telemetry.latest()
            time.sleep(0.05)
        return telemetry.latest()
    finally:
        drone.close()


@pytest.fixture
def telemetry_and_port():
    port = free_udp_port()
    telemetry = MavlinkTelemetry(f"udpin:127.0.0.1:{port}")
    yield telemetry, port
    telemetry.close()


def test_mavlink_position(telemetry_and_port):
    telemetry, port = telemetry_and_port
    assert telemetry.latest() is None  # nothing received yet
    position = send_until(telemetry, port, lambda p: p is not None, 30.5, 78.25, 4500)
    assert position["lat"] == pytest.approx(30.5)
    assert position["lon"] == pytest.approx(78.25)
    assert position["alt"] == pytest.approx(80.0)  # relative altitude, mm -> m
    assert position["heading"] == pytest.approx(45.0)


def test_mavlink_without_gps_fix_gives_no_position(telemetry_and_port):
    telemetry, port = telemetry_and_port
    position = send_until(telemetry, port, lambda p: p is not None, 0.0, 0.0, 4500, seconds=1.0)
    assert position is None


def test_mavlink_unknown_heading_uses_attitude(telemetry_and_port):
    telemetry, port = telemetry_and_port
    position = send_until(telemetry, port, lambda p: p is not None and p["heading"] is not None,
                          30.5, 78.25, 65535, yaw_deg=120.0)
    assert position["heading"] == pytest.approx(120.0, abs=0.01)
