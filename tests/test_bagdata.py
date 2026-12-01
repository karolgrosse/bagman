"""Tests for bagdata.py: reading the bag overview."""

from pathlib import Path

import numpy as np
import pytest
from conftest import CMD_VEL_COUNT_PER_PUBLISHER, NS, ODOM_COUNT, START_NS

from bagman.bagdata import (
    BagError,
    approximate_rate,
    is_sim_time,
    read_bag_info,
    read_topic_times,
    short_msgtype,
)

# --- small helper functions -------------------------------------------------


def test_short_msgtype_removes_msg_part():
    assert short_msgtype("nav_msgs/msg/Odometry") == "nav_msgs/Odometry"


def test_approximate_rate():
    assert approximate_rate(count=100, duration=10.0) == 10.0


def test_approximate_rate_zero_duration_is_zero():
    # A bag with a single message has duration 0; that must not crash.
    assert approximate_rate(count=1, duration=0.0) == 0.0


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


def test_odom_count_and_rate(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    odom = info.topics[1]
    assert odom.count == ODOM_COUNT
    # Approximate rate = 100 messages / 9.9 s, slightly above the true 10 Hz.
    assert odom.rate == pytest.approx(ODOM_COUNT / 9.9)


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
