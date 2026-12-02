"""Reading ROS 1 bags.

All bag access lives in this module, so the rest of bagman never imports rosbags
and other bag formats could be added here later.
"""

from collections.abc import Callable
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path

import numpy as np
from rosbags.interfaces import Connection, Nodetype
from rosbags.rosbag1 import Reader, ReaderError
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

NANOSECONDS_PER_SECOND = 1_000_000_000

# 2000-01-01 00:00 UTC as Unix time. Real recordings are later than this; Gazebo
# recordings count seconds from simulator start, so they are far below it.
SIM_TIME_LIMIT = 946_684_800.0

# Knows how to decode the standard ROS 1 message types (nav_msgs/Odometry etc.).
# Noetic's definitions are the same as Melodic's for these types.
TYPESTORE = get_typestore(Stores.ROS1_NOETIC)

# The message type odometry topics must have, in rosbags' naming.
ODOMETRY_MSGTYPE = "nav_msgs/msg/Odometry"

# Field types that can be plotted as numbers (bool as 0/1).
NUMERIC_TYPES = {
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float32",
    "float64",
}

# Every topic already read, by (bag path, topic name). Reading is slow on big bags (it
# means decompressing the whole file), so read_all_fields reads all topics in one pass
# and stores them here; nothing else should touch it.
_topic_cache: dict[tuple[Path, str], "TopicFields"] = {}

# Nested messages of this type are left out of the field list: sequence number and
# stamp are bookkeeping, and bagman's time axis is the bag's record time anyway.
HEADER_MSGTYPE = "std_msgs/msg/Header"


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


@dataclass
class BagInfo:
    """Overview of a whole bag. Built from the bag's index, so it is fast to get."""

    path: Path
    start: float  # time of the first message, in seconds (Unix time or sim time)
    end: float  # time of the last message, in seconds
    duration: float  # end - start, in seconds
    topics: list[TopicInfo]  # sorted by topic name


@dataclass
class TopicFields:
    """Every numeric field of one topic: one entry per message, in time order."""

    msgtype: str  # rosbags' name, e.g. "nav_msgs/msg/Odometry"
    times: np.ndarray  # bag record time of each message, in seconds
    values: dict[str, np.ndarray]  # field path → one value per message, as floats


@dataclass
class OdometryData:
    """Odometry of one topic: one entry per message, in time order."""

    times: np.ndarray  # bag record time of each message, in seconds
    x: np.ndarray  # position x (pose.pose.position.x), in m
    y: np.ndarray  # position y, in m
    speed: np.ndarray  # hypot(twist linear x, twist linear y), in m/s


def short_msgtype(msgtype: str) -> str:
    """Turn rosbags' type name into the ROS 1 form people know.

    rosbags uses the ROS 2 style "geometry_msgs/msg/Twist"; ROS 1 tools show
    "geometry_msgs/Twist".
    """
    return msgtype.replace("/msg/", "/")


def merge_topics(connections: list[Connection]) -> list[TopicInfo]:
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
        topics.append(TopicInfo(name, types[name], counts[name]))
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
            topics = merge_topics(reader.connections)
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


def register_bag_types(connections: list[Connection]) -> None:
    """Teach TYPESTORE any message types it doesn't know, from the bag itself.

    A ROS 1 bag stores the full definition of every message type it contains (the
    type plus all types it uses), so custom messages can be decoded without their
    ROS package. Types TYPESTORE already knows are kept as they are.
    """
    for connection in connections:
        if connection.msgtype in TYPESTORE.fielddefs:
            continue
        # Parses the definition text into {type name: definition} for the type and
        # every type it uses.
        types = get_types_from_msg(connection.msgdef.data, connection.msgtype)
        new_types = {}
        for name, definition in types.items():
            if name not in TYPESTORE.fielddefs:
                new_types[name] = definition
        TYPESTORE.register(new_types)


def numeric_field_paths(msgtype: str, prefix: str = "") -> list[str]:
    """Dotted paths of all numeric fields of a message type, e.g. "twist.linear.x".

    Walks the type's definition: plain numbers are kept, nested messages are walked
    into (this function calls itself with the nested type and a longer prefix).
    Left out: text, headers, and arrays (fixed-size ones like covariance[36], and
    variable-length ones like ranges[], which can't be one value per message).
    """
    paths = []
    # fielddefs[msgtype] is (constants, fields); each field is
    # (name, (kind, detail)), where `kind` says what sort of field it is.
    for name, (kind, detail) in TYPESTORE.fielddefs[msgtype][1]:
        # A plain value: detail is (type name, string length), e.g. ("float64", 0).
        is_number = kind == Nodetype.BASE and detail[0] in NUMERIC_TYPES
        # A nested message: detail is its type name.
        is_nested = kind == Nodetype.NAME and detail != HEADER_MSGTYPE
        if is_number:
            paths.append(prefix + name)
        elif is_nested:
            paths.extend(numeric_field_paths(detail, prefix + name + "."))
        # Everything else is skipped: text, headers, Nodetype.ARRAY and
        # Nodetype.SEQUENCE (arrays).
    return paths


def numeric_fields(path: Path, topic: str) -> list[str]:
    """The numeric fields of a topic's messages, e.g. ["twist.linear.x", ...].

    Uses only the message definitions stored in the bag, no messages, so it is fast.
    """
    try:
        with Reader(path) as reader:
            connections = [c for c in reader.connections if c.topic == topic]
            if not connections:
                raise BagError(f"{path} has no topic {topic}")
            register_bag_types(connections)
            # If several publishers disagree on the type, use the first (as in
            # merge_topics).
            msgtype = connections[0].msgtype
    except ReaderError as error:
        raise BagError(f"{path} is not a readable ROS 1 bag: {error}") from error

    return numeric_field_paths(msgtype)


def read_all_fields(
    path: Path, progress: Callable[[float], bool] | None = None
) -> bool:
    """Read every numeric field of every topic in one pass, and cache them all.

    One pass costs about as much as reading a single topic (measured on TUM: 79 s
    for the whole bag, 60 s for /imu alone): the time goes into decompressing the
    file, and all topics share the same compressed chunks.

    `progress(fraction)` is called about every 1 % of the messages (fraction 0..1,
    approximate: by message count). If it returns False, reading stops early and
    nothing is cached. That's how the app stops a read when the user quits.
    Returns True if the whole bag was read.
    """
    try:
        with Reader(path) as reader:
            register_bag_types(reader.connections)
            # Per topic: its type, field names, value getters, and the lists that
            # collect times and values. The first publisher's type counts.
            msgtypes: dict[str, str] = {}
            fields: dict[str, list[str]] = {}
            getters: dict[str, list[attrgetter]] = {}
            times: dict[str, list[float]] = {}
            columns: dict[str, list[list[float]]] = {}
            for connection in reader.connections:
                topic = connection.topic
                if topic in msgtypes:
                    continue
                msgtypes[topic] = connection.msgtype
                fields[topic] = numeric_field_paths(connection.msgtype)
                # attrgetter("twist.linear.x") makes a function that, given a
                # message, returns msg.twist.linear.x: one per field.
                getters[topic] = [attrgetter(field) for field in fields[topic]]
                times[topic] = []
                columns[topic] = [[] for _ in fields[topic]]  # one list per field

            total = sum(connection.msgcount for connection in reader.connections)
            report_every = max(1, total // 100)  # about every 1 %
            # reader.messages() gives (connection, time in ns, raw bytes) for every
            # message of the bag, in time order.
            messages = reader.messages()
            for count, (connection, time_ns, raw) in enumerate(messages, start=1):
                time_to_report = progress is not None and count % report_every == 0
                if time_to_report and not progress(count / total):
                    return False  # asked to stop: cache nothing
                topic = connection.topic
                times[topic].append(time_ns / NANOSECONDS_PER_SECOND)
                if not getters[topic]:
                    continue  # nothing numeric (e.g. /tf): no need to decode
                msg = TYPESTORE.deserialize_ros1(raw, connection.msgtype)
                for column, get_value in zip(columns[topic], getters[topic]):
                    column.append(get_value(msg))
    except ReaderError as error:
        raise BagError(f"{path} is not a readable ROS 1 bag: {error}") from error

    for topic, msgtype in msgtypes.items():
        values = {}
        for field, column in zip(fields[topic], columns[topic]):
            values[field] = np.array(column, dtype=float)  # bool → 0.0 / 1.0
        topic_times = np.array(times[topic])
        _topic_cache[(path, topic)] = TopicFields(msgtype, topic_times, values)
    return True


def read_topic_fields(path: Path, topic: str) -> TopicFields:
    """Every numeric field of `topic`, from the cache.

    If the bag hasn't been read yet, reads all of it first (read_all_fields), so
    every later call for any topic of this bag is instant.
    """
    if (path, topic) not in _topic_cache:
        read_all_fields(path)
    if (path, topic) not in _topic_cache:
        raise BagError(f"{path} has no topic {topic}")
    return _topic_cache[(path, topic)]


def read_odometry(path: Path, topic: str) -> OdometryData:
    """Time, position and speed from a nav_msgs/Odometry topic.

    Built on read_topic_fields, so odometry and the field plot share one (cached)
    read of the topic.
    """
    data = read_topic_fields(path, topic)
    if data.msgtype != ODOMETRY_MSGTYPE:
        found = short_msgtype(data.msgtype)
        raise BagError(f"{topic} is {found}, not nav_msgs/Odometry")
    speed = np.hypot(
        data.values["twist.twist.linear.x"], data.values["twist.twist.linear.y"]
    )
    return OdometryData(
        data.times,
        data.values["pose.pose.position.x"],
        data.values["pose.pose.position.y"],
        speed,
    )
