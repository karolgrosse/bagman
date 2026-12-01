"""Tests for the Textual app (app.py).

Textual apps are asynchronous, so the UI tests are `async def`; the pytest-asyncio
plugin runs them (see `asyncio_mode` in pyproject.toml). `app.run_test()` starts the
app headless: no real terminal, but widgets, layout and key presses all work.
"""

from pathlib import Path

import numpy as np

from bagman.app import BagApp, format_rate, format_time_range, text_sparkline
from bagman.bagdata import read_bag_info, read_topic_times


def make_app(bag: Path) -> BagApp:
    """Build the app the same way __main__.py does."""
    return BagApp(read_bag_info(bag), read_topic_times(bag))


# --- time range text -----------------------------------------------------------


def test_sim_time_range():
    assert format_time_range(88.53, 222.37) == "sim time 88.5 s → 222.4 s"


def test_real_time_range_shows_a_date():
    text = format_time_range(1_700_000_000.0, 1_700_000_009.9)
    assert "sim time" not in text
    assert text.startswith("2023-11-")  # exact day/hour depend on the time zone


def test_format_rate():
    assert format_rate(10.0) == "10.0 Hz"
    assert format_rate(None) == "–"


def test_text_sparkline_scales_to_the_topic_peak():
    # 5 is half of the peak 10 → level 4 of 8 ("▄"); the peak is a full block.
    assert text_sparkline(np.array([5.0, 10.0])) == "▄█"


def test_text_sparkline_shows_a_gap_as_a_space():
    assert text_sparkline(np.array([10.0, 0.0, 10.0])) == "█ █"


def test_text_sparkline_lowest_nonzero_value_is_visible():
    # 0.1 of a peak of 10 still gets the lowest bar, not a space.
    assert text_sparkline(np.array([0.1, 10.0])) == "▁█"


def test_text_sparkline_empty_and_all_zero():
    assert text_sparkline(np.array([])) == ""
    assert text_sparkline(np.array([0.0, 0.0])) == "  "


# --- the app -------------------------------------------------------------------


async def test_shows_file_name_and_duration(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        filename = app.query_one("#filename").render()
        times = app.query_one("#times").render()
        assert str(filename) == "synthetic.bag"
        assert str(times).startswith("Duration 9.9 s · 2023-11-")


async def test_topics_table_has_one_row_per_topic(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        table = app.query_one("#topics")
        assert table.row_count == 2
        first_row = table.get_row_at(0)
        assert first_row[0] == "/cmd_vel"
        assert first_row[1] == "geometry_msgs/Twist"
        assert str(first_row[2]) == "10"  # two publishers × 5, merged


async def test_rate_column_shows_precise_rates(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        table = app.query_one("#topics")
        assert str(table.get_row_at(0)[3]) == "1.0 Hz"  # /cmd_vel: 9 gaps / 9 s
        assert str(table.get_row_at(1)[3]) == "10.0 Hz"  # /odom: 99 gaps / 9.9 s


async def test_uses_terminal_colours(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        assert app.theme == "ansi-dark"


async def test_q_quits(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test() as pilot:
        await pilot.press("q")  # the Pilot simulates a user pressing keys
        assert app.return_code == 0  # set once the app has exited


async def test_boxes_have_titles(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        assert app.query_one("#summary").border_title == "Summary"
        assert app.query_one("#topics").border_title == "Topics"


async def test_table_has_a_sparkline_column(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        table = app.query_one("#topics")
        # /odom: 10 Hz in every one of the 10 one-second buckets → all full blocks.
        assert table.get_row_at(1)[4] == "█" * 10


async def test_rate_graph_starts_on_the_first_topic(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        graph = app.query_one("#rate-graph")
        assert graph.border_title == "Rate over time · /cmd_vel"
        assert graph.data == [1.0] * 10  # 1 message in each of the 10 seconds


async def test_moving_the_cursor_changes_the_rate_graph(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test() as pilot:
        await pilot.press("down")  # cursor from /cmd_vel to /odom
        graph = app.query_one("#rate-graph")
        assert graph.border_title == "Rate over time · /odom"
        assert graph.border_subtitle == "peak 10.0 Hz"
