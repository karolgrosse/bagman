"""Run summary maths: pure functions on numpy arrays, no bag reading and no UI.

Everything here takes plain arrays (times in seconds, positions in m, speeds in m/s),
so it can be tested with hand-made numbers. Only the OdometryData record is imported
from bagdata; nothing here reads a bag.
"""

import math
from dataclasses import dataclass

import numpy as np

from bagman.bagdata import OdometryData

# Below this speed (m/s) the robot counts as standing still.
IDLE_SPEED = 0.05


def precise_rate(times: np.ndarray) -> float | None:
    """Average messages per second between a topic's first and last message.

    n messages have n - 1 gaps between them, so the rate is (n - 1) / time span:
    10 messages 0.1 s apart span 0.9 s → 9 / 0.9 = 10 Hz.
    Returns None when the rate can't be known (fewer than 2 messages, or all
    messages at the same instant).
    """
    if len(times) < 2:
        return None
    span = times[-1] - times[0]
    if span <= 0:
        return None
    return (len(times) - 1) / span


def rate_over_time(
    times: np.ndarray, start: float, end: float, bucket: float = 1.0
) -> np.ndarray:
    """Message rate in Hz for each `bucket`-second slice of [start, end].

    All topics use the same start and end (the bag's), so their results line up and
    a gap shows up as a 0 at the same place for every topic.
    Example: times [0.0, 0.5, 2.5], start 0, end 3, bucket 1 → [2.0, 0.0, 1.0].
    """
    # Enough buckets to cover the whole range; at least one for a very short bag.
    bucket_count = max(1, math.ceil((end - start) / bucket))
    # Bucket edges: start, start + bucket, start + 2*bucket, ...
    edges = start + np.arange(bucket_count + 1) * bucket
    # np.histogram counts how many times fall between each pair of edges.
    counts, _ = np.histogram(times, bins=edges)
    return counts / bucket


def downsample_minmax(
    times: np.ndarray, values: np.ndarray, buckets: int
) -> tuple[np.ndarray, np.ndarray]:
    """Shrink a long series to at most 2 points per bucket, keeping spikes.

    The series is cut into `buckets` groups of (nearly) equal size; from each group
    the lowest and the highest point are kept, in time order. With one bucket per
    plot column, every spike and dip still shows: a plot can't draw more detail
    than its width anyway. Series already short enough are returned unchanged.
    Example: values [0, 9, 1, 2, -4, 3] in 2 buckets → [0, 9] and [-4, 3].
    """
    if len(values) <= 2 * buckets:
        return times, values

    keep = []  # indexes of the points to keep
    # np.array_split cuts the indexes 0..n-1 into `buckets` nearly equal groups.
    for group in np.array_split(np.arange(len(values)), buckets):
        lowest = group[np.argmin(values[group])]  # argmin: position of the minimum
        highest = group[np.argmax(values[group])]
        # Keep both, the earlier one first, so the line is drawn in time order.
        keep.append(min(lowest, highest))
        if highest != lowest:
            keep.append(max(lowest, highest))
    return times[keep], values[keep]


def path_length(x: np.ndarray, y: np.ndarray) -> float:
    """Distance driven: the sum of straight steps between consecutive positions.

    Example: (0, 0) → (3, 0) → (3, 4) is 3 + 4 = 7 m.
    """
    # np.diff gives the step between neighbours: [x1 - x0, x2 - x1, ...].
    steps = np.hypot(np.diff(x), np.diff(y))
    return float(steps.sum())


def idle_time(times: np.ndarray, speed: np.ndarray) -> float:
    """Seconds spent below IDLE_SPEED.

    Each message's speed is taken to hold until the next message, so the time from
    an idle message to the next one counts as idle. A silent stretch after an idle
    message therefore counts as idle too.
    Example: times [0, 1, 4], speeds [0.5, 0.0, 0.0] → 1→4 is idle → 3.0 s.
    """
    intervals = np.diff(times)  # n messages → n - 1 intervals
    idle = speed[:-1] < IDLE_SPEED  # the speed at the start of each interval
    return float(intervals[idle].sum())


@dataclass
class OdometrySummary:
    """The run summary numbers from odometry. None = could not be worked out."""

    distance: float | None  # m
    duration: float | None  # s, first to last odometry message
    average_speed: float | None  # m/s, distance / duration
    moving_average_speed: float | None  # m/s, distance / (duration - idle time)
    max_speed: float | None  # m/s
    idle_time: float | None  # s


def odometry_summary(odom: OdometryData) -> OdometrySummary:
    """All odometry numbers for one run.

    Durations use the odometry's own first and last message, not the whole bag, so
    time before odometry starts doesn't count as standing still.
    """
    if len(odom.times) < 2 or odom.times[-1] <= odom.times[0]:
        return OdometrySummary(None, None, None, None, None, None)

    distance = path_length(odom.x, odom.y)
    duration = float(odom.times[-1] - odom.times[0])
    idle = idle_time(odom.times, odom.speed)
    moving_time = duration - idle
    if moving_time > 0:
        moving_average_speed = distance / moving_time
    else:
        moving_average_speed = None  # never moved: no moving average

    return OdometrySummary(
        distance=distance,
        duration=duration,
        average_speed=distance / duration,
        moving_average_speed=moving_average_speed,
        max_speed=float(odom.speed.max()),
        idle_time=idle,
    )
