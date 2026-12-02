"""Shared test fixtures: small synthetic bags with known content.

pytest loads this file automatically; any test can ask for a fixture by naming it as
a function argument (e.g. `def test_x(synthetic_bag): ...`).
"""

from pathlib import Path

import numpy as np
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

# Message classes for ROS 1 (Noetic) types; Melodic's are the same for these.
TYPESTORE = get_typestore(Stores.ROS1_NOETIC)
Header = TYPESTORE.types["std_msgs/msg/Header"]
Time = TYPESTORE.types["builtin_interfaces/msg/Time"]
Odometry = TYPESTORE.types["nav_msgs/msg/Odometry"]
PoseWithCovariance = TYPESTORE.types["geometry_msgs/msg/PoseWithCovariance"]
TwistWithCovariance = TYPESTORE.types["geometry_msgs/msg/TwistWithCovariance"]
Pose = TYPESTORE.types["geometry_msgs/msg/Pose"]
Point = TYPESTORE.types["geometry_msgs/msg/Point"]
Quaternion = TYPESTORE.types["geometry_msgs/msg/Quaternion"]
Twist = TYPESTORE.types["geometry_msgs/msg/Twist"]
Vector3 = TYPESTORE.types["geometry_msgs/msg/Vector3"]

NS = 1_000_000_000  # nanoseconds per second

# The synthetic bag starts at a real date (14 Nov 2023), so it is not sim time.
START_NS = 1_700_000_000 * NS

# Known content, used by the tests to check exact answers.
ODOM_COUNT = 100  # 10 Hz for 10 s: messages at 0.0, 0.1, ... 9.9 s
ODOM_PERIOD_NS = NS // 10
CMD_VEL_COUNT_PER_PUBLISHER = 5  # two publishers on /cmd_vel, 5 messages each

# The odometry_bag fixture: one /odom message per second, chosen so distance, idle
# time and max speed can be worked out by hand. Each row: (t in s, x, y, vx, vy).
ODOM_PATTERN = [
    (0, 0.0, 0.0, 0.5, 0.0),  # drive forward at 0.5 m/s
    (1, 0.5, 0.0, 0.5, 0.0),
    (2, 1.0, 0.0, 2.0, 0.0),  # speed spike: twist says 2 m/s, position is normal
    (3, 1.5, 0.0, 0.5, 0.0),
    (4, 2.0, 0.0, 0.5, 0.0),
    (5, 2.0, 0.0, 0.0, 0.0),  # standing still
    (6, 2.0, 0.0, 0.0, 0.0),
    # no messages at 7 and 8 s: odometry is silent
    (9, 2.0, 0.0, 0.3, 0.4),  # drive diagonally: speed hypot(0.3, 0.4) = 0.5
    (10, 2.3, 0.4, 0.3, 0.4),  # one 0.5 m step → total distance 2.0 + 0.5 = 2.5 m
]


def make_odometry(
    seq: int, stamp_ns: int, vx: float, vy: float = 0.0, x: float = 0.0, y: float = 0.0
) -> Odometry:
    """An Odometry message at position (x, y), with velocity (vx, vy) in m/s."""
    stamp = Time(sec=stamp_ns // NS, nanosec=stamp_ns % NS)
    zero = Vector3(x=0.0, y=0.0, z=0.0)
    pose = Pose(
        position=Point(x=x, y=y, z=0.0),
        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    twist = Twist(linear=Vector3(x=vx, y=vy, z=0.0), angular=zero)
    return Odometry(
        header=Header(seq=seq, stamp=stamp, frame_id="odom"),
        child_frame_id="base_link",
        pose=PoseWithCovariance(pose=pose, covariance=np.zeros(36)),
        twist=TwistWithCovariance(twist=twist, covariance=np.zeros(36)),
    )


def make_twist(speed: float) -> Twist:
    """A velocity command: drive forward at `speed` m/s."""
    zero = Vector3(x=0.0, y=0.0, z=0.0)
    return Twist(linear=Vector3(x=speed, y=0.0, z=0.0), angular=zero)


@pytest.fixture
def synthetic_bag(tmp_path: Path) -> Path:
    """A small bag: /odom at 10 Hz for 10 s, and /cmd_vel from two publishers.

    `tmp_path` is a built-in pytest fixture: a fresh empty folder for each test,
    deleted automatically later.
    """
    path = tmp_path / "synthetic.bag"
    with Writer(path) as writer:
        odom = writer.add_connection(
            "/odom", Odometry.__msgtype__, typestore=TYPESTORE, callerid="/robot"
        )
        # Two connections with the same topic name = two publishers on /cmd_vel.
        cmd_teleop = writer.add_connection(
            "/cmd_vel", Twist.__msgtype__, typestore=TYPESTORE, callerid="/teleop"
        )
        cmd_planner = writer.add_connection(
            "/cmd_vel", Twist.__msgtype__, typestore=TYPESTORE, callerid="/planner"
        )

        for i in range(ODOM_COUNT):
            t = START_NS + i * ODOM_PERIOD_NS
            msg = make_odometry(seq=i, stamp_ns=t, vx=0.3)
            writer.write(odom, t, TYPESTORE.serialize_ros1(msg, Odometry.__msgtype__))

        for i in range(CMD_VEL_COUNT_PER_PUBLISHER):
            t = START_NS + i * 2 * NS  # at 0, 2, 4, 6, 8 s
            data = TYPESTORE.serialize_ros1(make_twist(0.3), Twist.__msgtype__)
            writer.write(cmd_teleop, t, data)
            writer.write(cmd_planner, t + NS, data)  # at 1, 3, 5, 7, 9 s
    return path


def write_odometry(writer: Writer, topic: str, scale: float = 1.0) -> None:
    """Write ODOM_PATTERN on `topic`; positions and speeds are multiplied by `scale`."""
    connection = writer.add_connection(
        topic, Odometry.__msgtype__, typestore=TYPESTORE, callerid="/robot"
    )
    for seq, (t, x, y, vx, vy) in enumerate(ODOM_PATTERN):
        stamp_ns = START_NS + t * NS
        msg = make_odometry(
            seq, stamp_ns, vx=vx * scale, vy=vy * scale, x=x * scale, y=y * scale
        )
        data = TYPESTORE.serialize_ros1(msg, Odometry.__msgtype__)
        writer.write(connection, stamp_ns, data)


@pytest.fixture
def odometry_bag(tmp_path: Path) -> Path:
    """A bag with only /odom, following ODOM_PATTERN (drive, spike, stop, gap)."""
    path = tmp_path / "odometry.bag"
    with Writer(path) as writer:
        write_odometry(writer, "/odom")
    return path


@pytest.fixture
def two_odometry_bag(tmp_path: Path) -> Path:
    """Two odometry topics: /odom (ODOM_PATTERN, 2.5 m) and /pose (twice as far, 5 m)."""
    path = tmp_path / "two_odometry.bag"
    with Writer(path) as writer:
        write_odometry(writer, "/odom")
        write_odometry(writer, "/pose", scale=2.0)
    return path


# A custom message type, like the thesis robot might publish. It is NOT one of
# rosbags' standard types: bagman can only know it from the definition in the bag.
CUSTOM_MSGTYPE = "thesis_msgs/msg/TargetStatus"
CUSTOM_MSGDEF = """
std_msgs/Header header
float64 battery_voltage
bool target_locked
uint8 state
string state_name
geometry_msgs/Point target
float64[4] fixed_values
float32[] readings
"""


@pytest.fixture
def custom_message_bag(tmp_path: Path) -> Path:
    """A bag with one /target_status message of the custom type above."""
    # A typestore of its own, so the custom type doesn't leak into bagman's.
    typestore = get_typestore(Stores.ROS1_NOETIC)
    typestore.register(get_types_from_msg(CUSTOM_MSGDEF, CUSTOM_MSGTYPE))
    TargetStatus = typestore.types[CUSTOM_MSGTYPE]
    msg = TargetStatus(
        header=Header(seq=0, stamp=Time(sec=0, nanosec=0), frame_id="base_link"),
        battery_voltage=24.1,
        target_locked=True,
        state=2,
        state_name="LOCK",
        target=Point(x=1.0, y=2.0, z=0.0),
        fixed_values=np.zeros(4),
        readings=np.zeros(3, dtype=np.float32),
    )
    path = tmp_path / "custom.bag"
    with Writer(path) as writer:
        # The writer stores the type's full definition in the bag, as ROS does.
        connection = writer.add_connection(
            "/target_status", CUSTOM_MSGTYPE, typestore=typestore
        )
        writer.write(
            connection, START_NS, typestore.serialize_ros1(msg, CUSTOM_MSGTYPE)
        )
    return path


@pytest.fixture
def text_bag(tmp_path: Path) -> Path:
    """A bag with one std_msgs/String topic (/note): text only, nothing to plot."""
    String = TYPESTORE.types["std_msgs/msg/String"]
    path = tmp_path / "text.bag"
    with Writer(path) as writer:
        connection = writer.add_connection(
            "/note", String.__msgtype__, typestore=TYPESTORE
        )
        data = TYPESTORE.serialize_ros1(String(data="hello"), String.__msgtype__)
        writer.write(connection, START_NS, data)
    return path
