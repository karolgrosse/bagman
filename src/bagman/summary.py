"""Run summary maths: pure functions on numpy arrays, no bag reading and no UI.

Everything here takes plain arrays of times (in seconds), so it can be tested with
hand-made numbers.
"""

import math

import numpy as np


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


def downsample_max(values: np.ndarray, width: int) -> np.ndarray:
    """Shrink `values` to at most `width` numbers, keeping the maximum of each group.

    Used to fit a long series into a few screen characters. Taking the maximum (not
    the average) means a short burst still shows up; a gap shows only if the whole
    group is empty.
    Example: [1, 5, 2, 0, 0, 3] to width 3 → groups [1, 5], [2, 0], [0, 3] → [5, 2, 3].
    """
    if len(values) <= width:
        return values
    # np.array_split cuts the array into `width` groups of (nearly) equal size.
    groups = np.array_split(values, width)
    return np.array([group.max() for group in groups])
