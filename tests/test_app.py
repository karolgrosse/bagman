"""Tests for the Textual app (app.py).

Textual apps are asynchronous, so the UI tests are `async def`; the pytest-asyncio
plugin runs them (see `asyncio_mode` in pyproject.toml). `app.run_test()` starts the
app headless: no real terminal, but widgets, layout and key presses all work.
"""

from pathlib import Path

from bagman.app import BagApp, format_rate, format_time_range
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
