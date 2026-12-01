"""Tests for summary.py: rate maths on hand-made arrays and on the synthetic bag."""

import numpy as np
import pytest
from conftest import NS, START_NS

from bagman.bagdata import read_bag_info, read_topic_times
from bagman.summary import downsample_max, precise_rate, rate_over_time

# --- precise_rate ----------------------------------------------------------------


def test_precise_rate_counts_gaps_not_messages():
    # 10 messages, 0.1 s apart: 9 gaps over 0.9 s = 10 Hz.
    times = np.arange(10) * 0.1
    assert precise_rate(times) == pytest.approx(10.0)


def test_precise_rate_ignores_when_the_topic_starts():
    # Same 10 Hz topic, starting 50 s into the bag: still 10 Hz.
    times = 50.0 + np.arange(10) * 0.1
    assert precise_rate(times) == pytest.approx(10.0)


def test_precise_rate_unknown_for_fewer_than_two_messages():
    assert precise_rate(np.array([])) is None
    assert precise_rate(np.array([5.0])) is None


def test_precise_rate_unknown_when_all_at_same_time():
    assert precise_rate(np.array([5.0, 5.0, 5.0])) is None


# --- rate_over_time --------------------------------------------------------------


def test_rate_over_time_counts_per_bucket():
    times = np.array([0.0, 0.5, 1.2, 2.9])
    rates = rate_over_time(times, start=0.0, end=3.0)
    assert list(rates) == [2.0, 1.0, 1.0]


def test_rate_over_time_shows_a_gap_as_zero():
    times = np.array([0.0, 0.5, 2.5])
    rates = rate_over_time(times, start=0.0, end=3.0)
    assert list(rates) == [2.0, 0.0, 1.0]


def test_rate_over_time_with_half_second_buckets():
    # 2 messages in a 0.5 s bucket = 4 Hz.
    times = np.array([0.0, 0.1, 0.6])
    rates = rate_over_time(times, start=0.0, end=1.0, bucket=0.5)
    assert list(rates) == [4.0, 2.0]


def test_rate_over_time_includes_a_message_exactly_at_the_end():
    times = np.array([0.0, 3.0])
    rates = rate_over_time(times, start=0.0, end=3.0)
    assert rates.sum() == 2.0  # neither message is lost


def test_rate_over_time_empty_topic_is_all_zeros():
    rates = rate_over_time(np.array([]), start=0.0, end=3.0)
    assert list(rates) == [0.0, 0.0, 0.0]


# --- downsample_max ----------------------------------------------------------------


def test_downsample_keeps_the_max_of_each_group():
    values = np.array([1.0, 5.0, 2.0, 0.0, 0.0, 3.0])
    assert list(downsample_max(values, width=3)) == [5.0, 2.0, 3.0]


def test_downsample_short_series_is_unchanged():
    values = np.array([1.0, 2.0])
    assert list(downsample_max(values, width=5)) == [1.0, 2.0]


def test_downsample_uneven_groups():
    # 5 values into 2 groups: sizes 3 and 2.
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert list(downsample_max(values, width=2)) == [3.0, 5.0]


# --- on the synthetic bag --------------------------------------------------------


def test_synthetic_bag_rates(synthetic_bag):
    times = read_topic_times(synthetic_bag)
    assert precise_rate(times["/odom"]) == pytest.approx(10.0)  # 99 gaps / 9.9 s
    assert precise_rate(times["/cmd_vel"]) == pytest.approx(1.0)  # 9 gaps / 9 s


def test_synthetic_bag_odom_rate_over_time(synthetic_bag):
    info = read_bag_info(synthetic_bag)
    times = read_topic_times(synthetic_bag)
    assert info.start == START_NS / NS
    rates = rate_over_time(times["/odom"], info.start, info.end)
    # 9.9 s → 10 one-second buckets, each holding 10 messages = 10 Hz.
    assert rates == pytest.approx(np.full(10, 10.0))
