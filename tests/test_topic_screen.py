"""Tests for the topic screen (topic_screen.py), opened with Enter on a topic."""

import numpy as np
from test_app import make_app, wait_for_bag_read

from bagman.topic_screen import TopicScreen, format_number, format_stats


def test_format_number_fits_any_size():
    assert format_number(-14.5678) == "-14.57"
    assert format_number(0.0023456) == "0.002346"
    assert format_number(640.0) == "640"
    assert format_number(1_700_000_000.0) == "1.7e+09"


def test_format_stats_without_messages():
    assert format_stats(np.array([])) == ("–", "–", "–")


async def open_topic_screen(app, pilot) -> TopicScreen:
    """Wait for the bag read, then press Enter on the selected topic."""
    await wait_for_bag_read(app, pilot)  # Enter only works after the read
    await pilot.press("enter")
    assert isinstance(app.screen, TopicScreen)
    return app.screen


async def test_enter_shows_fields_with_stats_and_plot(odometry_bag):
    app = make_app(odometry_bag)
    async with app.run_test() as pilot:
        screen = await open_topic_screen(app, pilot)  # the only topic: /odom
        table = screen.query_one("#fields")
        assert table.row_count == 13
        # First field: x from ODOM_PATTERN, 0 … 2.3 m, mean 13.3 / 9 = 1.478.
        row = table.get_row_at(0)
        assert row[0] == "pose.pose.position.x"
        assert [str(cell) for cell in row[1:]] == ["0", "2.3", "1.478"]
        plot = screen.query_one("#field-plot")
        assert plot.border_title == "pose.pose.position.x over time (s) · /odom"
        assert plot.border_subtitle == "9 points"

        await pilot.press("down")  # the plot follows the cursor
        assert plot.border_title.startswith("pose.pose.position.y")


async def test_escape_goes_back_and_main_keys_are_off_meanwhile(odometry_bag):
    app = make_app(odometry_bag)
    async with app.run_test() as pilot:
        screen = await open_topic_screen(app, pilot)
        # Enter and `o` belong to the main screen; on the topic screen they must do
        # nothing (and not crash looking for the topics table).
        await pilot.press("enter", "o")
        assert app.screen is screen
        await pilot.press("escape")
        assert not isinstance(app.screen, TopicScreen)
        assert app.screen.query_one("#topics")  # back on the main screen


async def test_topic_without_numeric_fields_warns(text_bag, monkeypatch):
    app = make_app(text_bag)  # /note: std_msgs/String, nothing to plot
    shown = []
    monkeypatch.setattr(app, "notify", lambda message, **options: shown.append(message))
    async with app.run_test() as pilot:
        await wait_for_bag_read(app, pilot)
        await pilot.press("enter")
        assert shown == ["/note has no numeric fields"]
        assert not isinstance(app.screen, TopicScreen)
