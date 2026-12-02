"""Tests for bagdata.py: reading the bag overview."""

from pathlib import Path

import numpy as np
import pytest
from conftest import (
    CMD_VEL_COUNT_PER_PUBLISHER,
    NS,
    ODOM_COUNT,
    ODOM_PATTERN,
    START_NS,
)

from bagman.bagdata import (
    BagError,
    is_sim_time,
    read_bag_info,
    read_odometry,
    read_topic_times,
    short_msgtype,
)

# --- small helper functions -------------------------------------------------


def test_short_msgtype_removes_msg_part():
    assert short_msgtype("nav_msgs/msg/Odometry") == "nav_msgs/Odometry"


def test_is_sim_time():
    assert is_sim_time(88.53)  # Gazebo: seconds since the simulator started
    assert not is_sim_time(1_700_000_000.0)  # a real date (Nov 2023)


# --- reading the synthetic bag -----------------------------------------------


def test_start_end_and_duration(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    assert info.start == START_NS / NS
    # Last /odom message is at 9.9 s. pytest.approx allows tiny float rounding.
    assert info.duration == pytest.approx(9.9)
    assert info.end == pytest.approx(info.start + 9.9, abs=1e-6)


def test_topics_sorted_with_short_types(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    names = [topic.name for topic in info.topics]
    types = [topic.msgtype for topic in info.topics]
    assert names == ["/cmd_vel", "/odom"]
    assert types == ["geometry_msgs/Twist", "nav_msgs/Odometry"]


def test_odom_count(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    odom = info.topics[1]
    assert odom.count == ODOM_COUNT


def test_two_publishers_are_merged_into_one_topic(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    cmd_vel = info.topics[0]
    assert cmd_vel.count == 2 * CMD_VEL_COUNT_PER_PUBLISHER


def test_not_a_bag_raises_bag_error(tmp_path: Path):
    not_a_bag = tmp_path / "notes.txt"
    not_a_bag.write_text("hello")
    with pytest.raises(BagError):
        read_bag_info(not_a_bag)


# --- message timestamps from the index ------------------------------------------


def test_topic_times_has_every_topic(synthetic_bag):
    times = read_topic_times(synthetic_bag)
    assert sorted(times) == ["/cmd_vel", "/odom"]


def test_odom_times_are_exact(synthetic_bag):
    times = read_topic_times(synthetic_bag)
    start = START_NS / NS
    # np.arange(100) is [0, 1, ..., 99]; times 0.0, 0.1, ... 9.9 s after start.
    expected = start + np.arange(ODOM_COUNT) * 0.1
    # abs=1e-6: allow 1 µs of rounding. The default tolerance is *relative* (one
    # millionth), which for times around 1.7e9 s would allow ±1700 s.
    assert times["/odom"] == pytest.approx(expected, abs=1e-6)


def test_two_publishers_times_are_merged_and_sorted(synthetic_bag):
    times = read_topic_times(synthetic_bag)
    start = START_NS / NS
    # /teleop at 0, 2, 4, 6, 8 s and /planner at 1, 3, 5, 7, 9 s → 0, 1, ..., 9 s.
    expected = start + np.arange(2 * CMD_VEL_COUNT_PER_PUBLISHER)
    assert times["/cmd_vel"] == pytest.approx(expected, abs=1e-6)


def test_topic_times_not_a_bag_raises_bag_error(tmp_path: Path):
    not_a_bag = tmp_path / "notes.txt"
    not_a_bag.write_text("hello")
    with pytest.raises(BagError):
        read_topic_times(not_a_bag)


# --- odometry values (decoded messages) -------------------------------------------


def test_odometry_times_follow_the_pattern(odometry_bag):
    odom = read_odometry(odometry_bag, "/odom")
    start = START_NS / NS
    expected = [start + t for t, x, y, vx, vy in ODOM_PATTERN]
    # 9 messages; none at 7 and 8 s (the gap).
    assert odom.times == pytest.approx(expected, abs=1e-6)


def test_odometry_positions(odometry_bag):
    odom = read_odometry(odometry_bag, "/odom")
    assert odom.x == pytest.approx([x for t, x, y, vx, vy in ODOM_PATTERN])
    assert odom.y == pytest.approx([y for t, x, y, vx, vy in ODOM_PATTERN])


def test_odometry_speed_is_hypot_of_vx_and_vy(odometry_bag):
    odom = read_odometry(odometry_bag, "/odom")
    # The spike (2.0) and the diagonal drive: hypot(0.3, 0.4) = 0.5.
    expected = [0.5, 0.5, 2.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5]
    assert odom.speed == pytest.approx(expected)


def test_odometry_missing_topic_raises_bag_error(odometry_bag):
    with pytest.raises(BagError, match="no topic /pose"):
        read_odometry(odometry_bag, "/pose")


def test_odometry_wrong_type_raises_bag_error(synthetic_bag):
    # /cmd_vel carries geometry_msgs/Twist, which has no position.
    with pytest.raises(BagError, match="not nav_msgs/Odometry"):
        read_odometry(synthetic_bag, "/cmd_vel")


def test_odometry_not_a_bag_raises_bag_error(tmp_path: Path):
    not_a_bag = tmp_path / "notes.txt"
    not_a_bag.write_text("hello")
    with pytest.raises(BagError):
        read_odometry(not_a_bag, "/odom")
