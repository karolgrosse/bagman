"""Tests for bagdata.py: reading the bag overview."""

from pathlib import Path

import numpy as np
import pytest
from conftest import (
    CMD_VEL_COUNT_PER_PUBLISHER,
    CUSTOM_MSGTYPE,
    NS,
    ODOM_COUNT,
    ODOM_PATTERN,
    START_NS,
)

from bagman import bagdata
from bagman.bagdata import (
    TYPESTORE,
    BagError,
    is_sim_time,
    numeric_fields,
    read_all_fields,
    read_bag_info,
    read_odometry,
    read_topic_fields,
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
    assert info.topics[1].count == ODOM_COUNT


def test_two_publishers_are_merged_into_one_topic(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    cmd_vel = info.topics[0]
    assert cmd_vel.count == 2 * CMD_VEL_COUNT_PER_PUBLISHER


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


# --- odometry values (decoded messages) -------------------------------------------


def test_odometry_values_follow_the_pattern(odometry_bag):
    odom = read_odometry(odometry_bag, "/odom")
    start = START_NS / NS
    # 9 messages; none at 7 and 8 s (the gap).
    assert odom.times == pytest.approx(
        [start + t for t, x, y, vx, vy in ODOM_PATTERN], abs=1e-6
    )
    assert odom.x == pytest.approx([x for t, x, y, vx, vy in ODOM_PATTERN])
    assert odom.y == pytest.approx([y for t, x, y, vx, vy in ODOM_PATTERN])
    # Speed is hypot(vx, vy): the spike (2.0) and the diagonal drive (0.3, 0.4) → 0.5.
    assert odom.speed == pytest.approx([0.5, 0.5, 2.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5])


def test_odometry_missing_topic_raises_bag_error(odometry_bag):
    with pytest.raises(BagError, match="no topic /pose"):
        read_odometry(odometry_bag, "/pose")


def test_odometry_wrong_type_raises_bag_error(synthetic_bag):
    # /cmd_vel carries geometry_msgs/Twist, which has no position.
    with pytest.raises(BagError, match="not nav_msgs/Odometry"):
        read_odometry(synthetic_bag, "/cmd_vel")


# --- numeric fields ------------------------------------------------------------------


def test_numeric_fields_of_odometry(odometry_bag):
    # 16 numeric fields minus the 3 in the header; the covariance arrays are left out.
    assert numeric_fields(odometry_bag, "/odom") == [
        "pose.pose.position.x",
        "pose.pose.position.y",
        "pose.pose.position.z",
        "pose.pose.orientation.x",
        "pose.pose.orientation.y",
        "pose.pose.orientation.z",
        "pose.pose.orientation.w",
        "twist.twist.linear.x",
        "twist.twist.linear.y",
        "twist.twist.linear.z",
        "twist.twist.angular.x",
        "twist.twist.angular.y",
        "twist.twist.angular.z",
    ]


def test_custom_type_comes_from_the_bag(custom_message_bag):
    # The custom type is unknown before reading: it can only come from the bag.
    # (One test for fields and values: once registered, the type stays known.)
    assert CUSTOM_MSGTYPE not in TYPESTORE.fielddefs
    # No header, no text (state_name), no arrays (fixed_values[4], readings[]);
    # bool and uint8 count as numbers.
    assert numeric_fields(custom_message_bag, "/target_status") == [
        "battery_voltage",
        "target_locked",
        "state",
        "target.x",
        "target.y",
        "target.z",
    ]
    data = read_topic_fields(custom_message_bag, "/target_status")
    assert data.values["battery_voltage"] == pytest.approx([24.1])
    assert data.values["target_locked"] == pytest.approx([1.0])  # True → 1.0
    assert data.values["target.y"] == pytest.approx([2.0])


def test_numeric_fields_missing_topic_raises_bag_error(odometry_bag):
    with pytest.raises(BagError, match="no topic /pose"):
        numeric_fields(odometry_bag, "/pose")


# --- all fields of a topic (cached) -------------------------------------------------


def test_topic_fields_follow_the_pattern(odometry_bag):
    data = read_topic_fields(odometry_bag, "/odom")
    assert data.msgtype == "nav_msgs/msg/Odometry"
    assert len(data.values) == 13  # every numeric field, see numeric_fields
    assert data.times == pytest.approx(
        [START_NS / NS + t for t, x, y, vx, vy in ODOM_PATTERN], abs=1e-6
    )
    vx = [vx for t, x, y, vx, vy in ODOM_PATTERN]
    assert data.values["twist.twist.linear.x"] == pytest.approx(vx)


def test_read_all_fields_reports_progress(synthetic_bag):
    fractions = []

    def progress(fraction: float) -> bool:
        fractions.append(fraction)
        return True  # keep going

    assert read_all_fields(synthetic_bag, progress) is True
    assert fractions == sorted(fractions)  # only goes up
    assert fractions[-1] == pytest.approx(1.0)
    # Both topics are cached now.
    assert read_topic_fields(synthetic_bag, "/cmd_vel").msgtype.endswith("Twist")


def test_read_all_fields_stops_when_asked(synthetic_bag):
    # Returning False (the app does this when the user quits) stops the read.
    assert read_all_fields(synthetic_bag, lambda fraction: False) is False
    # Nothing was cached (looking into the module's private cache, test only).
    assert (synthetic_bag, "/odom") not in bagdata._topic_cache


def test_topic_fields_are_read_only_once(odometry_bag):
    first = read_topic_fields(odometry_bag, "/odom")
    # `is`: the very same object, so the second call came from the cache.
    assert read_topic_fields(odometry_bag, "/odom") is first


# --- errors ----------------------------------------------------------------------


def test_not_a_bag_raises_bag_error(tmp_path: Path):
    """Every read function turns rosbags' error into our own BagError."""
    not_a_bag = tmp_path / "notes.txt"
    not_a_bag.write_text("hello")
    with pytest.raises(BagError):
        read_bag_info(not_a_bag)
    with pytest.raises(BagError):
        read_topic_times(not_a_bag)
    with pytest.raises(BagError):
        read_odometry(not_a_bag, "/odom")
    with pytest.raises(BagError):
        numeric_fields(not_a_bag, "/odom")
    with pytest.raises(BagError):
        read_topic_fields(not_a_bag, "/odom")
