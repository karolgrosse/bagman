"""Tests for the Textual app (app.py).

Textual apps are asynchronous (see docs/repo-reference.md), so each UI test defines
an `async def` and runs it with `asyncio.run(...)`. `app.run_test()` starts the app
headless: no real terminal, but widgets, layout and key presses all work.
"""

import asyncio

from bagman.app import BagApp, format_time_range
from bagman.bagdata import read_bag_info

# --- time range text -----------------------------------------------------------


def test_sim_time_range():
    assert format_time_range(88.53, 222.37) == "sim time 88.5 s → 222.4 s"


def test_real_time_range_shows_a_date():
    text = format_time_range(1_700_000_000.0, 1_700_000_009.9)
    assert "sim time" not in text
    assert text.startswith("2023-11-")  # exact day/hour depend on the time zone


# --- the app -------------------------------------------------------------------


def test_shows_file_name_and_duration(synthetic_bag):
    async def run() -> None:
        app = BagApp(read_bag_info(synthetic_bag))
        async with app.run_test():
            filename = app.query_one("#filename").render()
            times = app.query_one("#times").render()
            assert str(filename) == "synthetic.bag"
            assert str(times).startswith("Duration 9.9 s · 2023-11-")

    asyncio.run(run())


def test_topics_table_has_one_row_per_topic(synthetic_bag):
    async def run() -> None:
        app = BagApp(read_bag_info(synthetic_bag))
        async with app.run_test():
            table = app.query_one("#topics")
            assert table.row_count == 2
            first_row = table.get_row_at(0)
            assert first_row[0] == "/cmd_vel"
            assert first_row[1] == "geometry_msgs/Twist"
            assert str(first_row[2]) == "10"  # two publishers × 5, merged

    asyncio.run(run())


def test_q_quits(synthetic_bag):
    async def run() -> None:
        app = BagApp(read_bag_info(synthetic_bag))
        async with app.run_test() as pilot:
            await pilot.press("q")  # the Pilot simulates a user pressing keys
            assert app.return_code == 0  # set once the app has exited

    asyncio.run(run())
