"""Reading ROS 1 bags.

All bag access lives in this module, so the rest of bagman never imports rosbags
and other bag formats could be added here later.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rosbags.interfaces import Connection
from rosbags.rosbag1 import Reader, ReaderError

NANOSECONDS_PER_SECOND = 1_000_000_000

# 2000-01-01 00:00 UTC as Unix time. Real recordings are later than this; Gazebo
# recordings count seconds from simulator start, so they are far below it.
SIM_TIME_LIMIT = 946_684_800.0


class BagError(Exception):
    """The file could not be read as a ROS 1 bag.

    Raised instead of rosbags' own error, so other modules don't need rosbags.
    """


@dataclass
class TopicInfo:
    """One topic in a bag, as shown in the topics table."""

    name: str  # e.g. "/odom"
    msgtype: str  # short ROS 1 form, e.g. "nav_msgs/Odometry"
    count: int  # number of messages
    rate: float  # approximate rate in Hz: count / bag duration


@dataclass
class BagInfo:
    """Overview of a whole bag. Built from the bag's index, so it is fast to get."""

    path: Path
    start: float  # time of the first message, in seconds (Unix time or sim time)
    end: float  # time of the last message, in seconds
    duration: float  # end - start, in seconds
    topics: list[TopicInfo]  # sorted by topic name


def short_msgtype(msgtype: str) -> str:
    """Turn rosbags' type name into the ROS 1 form people know.

    rosbags uses the ROS 2 style "geometry_msgs/msg/Twist"; ROS 1 tools show
    "geometry_msgs/Twist".
    """
    return msgtype.replace("/msg/", "/")


def approximate_rate(count: int, duration: float) -> float:
    """Messages per second over the whole bag.

    Only approximate: a topic that starts late looks slower than it really is.
    """
    if duration <= 0:
        return 0.0
    return count / duration


def merge_topics(connections: list[Connection], duration: float) -> list[TopicInfo]:
    """Turn the bag's connections into one TopicInfo per topic, sorted by name.

    A topic can have several connections (one per publisher, e.g. two nodes both
    publishing /tf). They are merged by topic name and their message counts added up.
    """
    counts: dict[str, int] = {}
    types: dict[str, str] = {}
    for connection in connections:
        name = connection.topic
        counts[name] = counts.get(name, 0) + connection.msgcount
        if name not in types:  # if publishers disagree on the type, keep the first
            types[name] = short_msgtype(connection.msgtype)

    topics = []
    for name in sorted(counts):
        count = counts[name]
        rate = approximate_rate(count, duration)
        topics.append(TopicInfo(name, types[name], count, rate))
    return topics


def is_sim_time(seconds: float) -> bool:
    """True if a timestamp looks like simulator time rather than a real date."""
    return seconds < SIM_TIME_LIMIT


def read_bag_info(path: Path) -> BagInfo:
    """Read the duration and the topic list of a bag, without reading any messages."""
    try:
        with Reader(path) as reader:
            start = reader.start_time / NANOSECONDS_PER_SECOND
            end = reader.end_time / NANOSECONDS_PER_SECOND
            duration = end - start
            # Must happen inside the `with`: closing the reader empties connections.
            topics = merge_topics(reader.connections, duration)
    except ReaderError as error:
        raise BagError(f"{path} is not a readable ROS 1 bag: {error}") from error

    return BagInfo(path, start, end, duration, topics)


def read_topic_times(path: Path) -> dict[str, np.ndarray]:
    """The receive time of every message, per topic, in seconds, sorted.

    Comes from the bag's index (a list of "message at time T is stored at position P"
    entries), not from the messages themselves, so it is fast even for big bags.
    Uses rosbags' `reader.indexes`, which is not documented API; if a rosbags update
    renames it, test_bagdata.py fails right away.
    """
    times_ns: dict[str, list[int]] = {}
    try:
        with Reader(path) as reader:
            for connection in reader.connections:
                topic = connection.topic
                if topic not in times_ns:
                    times_ns[topic] = []
                # One index entry per message of this connection (= publisher).
                for entry in reader.indexes[connection.id]:
                    times_ns[topic].append(entry.time)
    except ReaderError as error:
        raise BagError(f"{path} is not a readable ROS 1 bag: {error}") from error

    times: dict[str, np.ndarray] = {}
    for topic, stamps in times_ns.items():
        # Several publishers on one topic are interleaved in time, so sort.
        # Dividing an int array by an int gives a float array (in seconds).
        times[topic] = np.sort(np.array(stamps)) / NANOSECONDS_PER_SECOND
    return times
