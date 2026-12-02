"""Tests for the Textual app (app.py).

Textual apps are asynchronous, so the UI tests are `async def`; the pytest-asyncio
plugin runs them (see `asyncio_mode` in pyproject.toml). `app.run_test()` starts the
app headless: no real terminal, but widgets, layout and key presses all work.
"""

from pathlib import Path

import numpy as np

from bagman.app import (
    BagApp,
    format_odometry,
    format_rate,
    format_time_range,
    format_value,
    odometry_topics,
)
from bagman.bagdata import BagInfo, TopicInfo, read_bag_info, read_topic_times
from bagman.summary import OdometrySummary


def make_app(bag: Path) -> BagApp:
    """Build the app the same way __main__.py does."""
    return BagApp(read_bag_info(bag), read_topic_times(bag))


def make_fake_app(path: Path, topics: list[TopicInfo]) -> BagApp:
    """An app for a made-up bag overview (one message per topic at 0 s)."""
    info = BagInfo(path, start=0.0, end=1.0, duration=1.0, topics=topics)
    topic_times = {topic.name: np.array([0.0]) for topic in topics}
    return BagApp(info, topic_times)


async def wait_for_bag_read(app: BagApp, pilot) -> str:
    """Wait until the background bag read is done; return the odometry line's text."""
    await app.workers.wait_for_complete()
    await pilot.pause()  # let the app process what the worker sent
    return str(app.query_one("#odometry").render())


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


def test_format_value():
    assert format_value(16.3035, 1, "m") == "16.3 m"
    assert format_value(0.225, 2, "m/s") == "0.23 m/s"
    assert format_value(None, 1, "m") == "–"


def test_format_odometry_unknown_values():
    summary = OdometrySummary(None, None, None, None, None, None)
    text = format_odometry("/odom", summary)
    assert "– driven" in text
    assert "max –" in text


def test_odometry_topics_finds_only_odometry():
    topics = [
        TopicInfo("/cmd_vel", "geometry_msgs/Twist", 5),
        TopicInfo("/odom", "nav_msgs/Odometry", 5),
        TopicInfo("/pose", "nav_msgs/Odometry", 5),
    ]
    assert odometry_topics(topics) == ["/odom", "/pose"]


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
        assert str(first_row[1]) == "geometry_msgs/Twist"
        assert str(first_row[2]) == "10"  # two publishers × 5, merged


async def test_rate_column_shows_precise_rates(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        table = app.query_one("#topics")
        assert str(table.get_row_at(0)[3]) == "1.0 Hz"  # /cmd_vel: 9 gaps / 9 s
        assert str(table.get_row_at(1)[3]) == "10.0 Hz"  # /odom: 99 gaps / 9.9 s


async def test_q_quits(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test() as pilot:
        await pilot.press("q")  # the Pilot simulates a user pressing keys
        assert app.return_code == 0  # set once the app has exited


async def test_rate_graph_starts_on_the_first_topic(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test():
        graph = app.query_one("#rate-graph")
        assert graph.border_title == "Rate (Hz) over time (s) · /cmd_vel"
        assert graph.border_subtitle == "peak 1.0 Hz"  # 1 message in each second


async def test_moving_the_cursor_changes_the_rate_graph(synthetic_bag):
    app = make_app(synthetic_bag)
    async with app.run_test() as pilot:
        await pilot.press("down")  # cursor from /cmd_vel to /odom
        graph = app.query_one("#rate-graph")
        assert graph.border_title == "Rate (Hz) over time (s) · /odom"
        assert graph.border_subtitle == "peak 10.0 Hz"


# --- odometry line ---------------------------------------------------------------


async def test_odometry_numbers_appear_after_the_bag_read(odometry_bag):
    app = make_app(odometry_bag)
    async with app.run_test() as pilot:
        text = await wait_for_bag_read(app, pilot)
        assert text == (
            "Odometry /odom · 2.5 m driven · idle 4.0 s of 10.0 s\n"
            "Speed avg 0.25 m/s · moving 0.42 m/s · max 2.00 m/s"
        )
        assert not app.query_one("#reading").display  # the progress bar is gone
        assert app.query_one("#odometry").has_class("done")  # green


async def test_no_odometry_topic(text_bag):
    app = make_app(text_bag)  # only /note (std_msgs/String)
    async with app.run_test() as pilot:
        assert await wait_for_bag_read(app, pilot) == "No odometry topic"
        assert app.query_one("#odometry").has_class("note")  # yellow


async def test_several_odometry_topics(two_odometry_bag):
    app = make_app(two_odometry_bag)
    async with app.run_test() as pilot:
        text = await wait_for_bag_read(app, pilot)
        assert text == "Several odometry topics: select one and press o"


async def test_read_error_is_shown_in_red(tmp_path: Path):
    # The overview claims there is an /odom topic, but the file is not a bag, so
    # the background read fails.
    not_a_bag = tmp_path / "notes.txt"
    not_a_bag.write_text("hello")
    app = make_fake_app(not_a_bag, [TopicInfo("/odom", "nav_msgs/Odometry", 1)])
    async with app.run_test() as pilot:
        text = await wait_for_bag_read(app, pilot)
        assert text.startswith("Could not read the bag: ")
        assert app.query_one("#odometry").has_class("error")
        assert not app.bag_read  # Enter and `o` stay off


async def test_enter_and_o_before_the_read_show_a_toast(odometry_bag, monkeypatch):
    app = make_app(odometry_bag)
    shown = []
    monkeypatch.setattr(app, "notify", lambda message, **options: shown.append(message))
    async with app.run_test() as pilot:
        await wait_for_bag_read(app, pilot)
        # The tiny test bag is read almost at once; pretend it's still being read.
        app.bag_read = False
        await pilot.press("enter", "o")
        assert shown == ["Still reading the bag: wait for the progress bar"] * 2
        assert app.screen.query_one("#topics")  # still on the main screen


# --- choosing the odometry topic (o key, --odom) ---------------------------------


async def test_o_key_switches_between_topics(two_odometry_bag):
    app = make_app(two_odometry_bag)
    async with app.run_test() as pilot:
        await wait_for_bag_read(app, pilot)
        await pilot.press("o")  # cursor starts on /odom
        assert (await wait_for_bag_read(app, pilot)).startswith("Odometry /odom")
        await pilot.press("down", "o")
        assert (await wait_for_bag_read(app, pilot)).startswith("Odometry /pose")


async def test_o_key_on_other_topic_warns(synthetic_bag, monkeypatch):
    app = make_app(synthetic_bag)
    # monkeypatch.setattr swaps app.notify for our own function during this test,
    # so we can see what the app tried to show (pytest undoes it afterwards).
    shown = []
    monkeypatch.setattr(app, "notify", lambda message, **options: shown.append(message))
    async with app.run_test() as pilot:
        before = await wait_for_bag_read(app, pilot)
        await pilot.press("o")  # cursor is on /cmd_vel (geometry_msgs/Twist)
        assert shown == ["/cmd_vel is not nav_msgs/Odometry"]
        assert await wait_for_bag_read(app, pilot) == before  # odometry unchanged


async def test_odom_topic_given_at_start(two_odometry_bag):
    info = read_bag_info(two_odometry_bag)
    app = BagApp(info, read_topic_times(two_odometry_bag), odom_topic="/pose")
    async with app.run_test() as pilot:
        assert (await wait_for_bag_read(app, pilot)).startswith("Odometry /pose")


async def test_late_results_after_closing_are_ignored(odometry_bag):
    """Calls from the worker that arrive while the app closes must not crash it.

    When run_test() ends, Textual removes the widgets before it cancels workers, so a
    call can arrive when the widgets are already gone (this failed once in CI).
    """
    app = make_app(odometry_bag)
    async with app.run_test() as pilot:
        await wait_for_bag_read(app, pilot)
    # The app has closed now. These calls must quietly do nothing.
    app.show_progress(0.5)
    app.bag_read_done()
    app.show_read_error("late error")
