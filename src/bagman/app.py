"""The Textual app: one bag's overview in boxes (summary, topics, rate graph).

This module only displays data: it gets ready-made data from bagdata.py and asks
summary.py for the numbers. The one exception is odometry, which is slow to read, so
the app asks bagdata for it in the background once the screen is up.
"""

from datetime import datetime

import numpy as np
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.timer import Timer
from textual.widgets import DataTable, Footer, Header, Static
from textual.worker import get_current_worker
from textual_plotext import PlotextPlot

from bagman.bagdata import BagError, BagInfo, TopicInfo, is_sim_time, read_odometry
from bagman.summary import (
    OdometrySummary,
    odometry_summary,
    precise_rate,
    rate_over_time,
)

LOADING_TEXT = "Loading odometry data"


def format_rate(rate: float | None) -> str:
    """'10.0 Hz', or '–' when the rate is unknown (fewer than 2 messages)."""
    if rate is None:
        return "–"
    return f"{rate:.1f} Hz"


def format_time_range(start: float, end: float) -> str:
    """'sim time 88.5 s → 222.4 s' for Gazebo bags, local date and time otherwise."""
    if is_sim_time(start):
        return f"sim time {start:.1f} s → {end:.1f} s"
    start_text = datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S")
    end_text = datetime.fromtimestamp(end).strftime("%H:%M:%S")
    return f"{start_text} → {end_text}"


def format_value(value: float | None, decimals: int, unit: str) -> str:
    """'16.3 m' (with `decimals` digits), or '–' when the value is unknown."""
    if value is None:
        return "–"
    return f"{value:.{decimals}f} {unit}"


def format_odometry(topic: str, summary: OdometrySummary) -> str:
    """The two odometry lines of the Summary box."""
    distance = format_value(summary.distance, 1, "m")
    idle = format_value(summary.idle_time, 1, "s")
    duration = format_value(summary.duration, 1, "s")
    average = format_value(summary.average_speed, 2, "m/s")
    moving = format_value(summary.moving_average_speed, 2, "m/s")
    top = format_value(summary.max_speed, 2, "m/s")
    return (
        f"Odometry {topic} · {distance} driven · idle {idle} of {duration}\n"
        f"Speed avg {average} · moving {moving} · max {top}"
    )


def odometry_topics(topics: list[TopicInfo]) -> list[str]:
    """Names of the topics that carry nav_msgs/Odometry."""
    return [topic.name for topic in topics if topic.msgtype == "nav_msgs/Odometry"]


class BagApp(App):
    """Overview of a single bag."""

    TITLE = "bagman"

    # No command palette (Ctrl+P): not needed yet, and Ctrl+P clashes with VS Code.
    ENABLE_COMMAND_PALETTE = False

    # Key bindings: (key, action, label shown in the footer).
    # "quit" is an action every Textual App already has.
    # "pick_odometry" calls our own action_pick_odometry method.
    BINDINGS = [("q", "quit", "Quit"), ("o", "pick_odometry", "Odometry topic")]

    # Styling lives in app.tcss, next to this file (Textual finds it relative to
    # this module). A separate file lets Textual reload styles live while you edit
    # them: run with TEXTUAL_DEBUG=1.
    CSS_PATH = "app.tcss"

    def __init__(
        self,
        info: BagInfo,
        topic_times: dict[str, np.ndarray],
        odom_topic: str | None = None,
    ) -> None:
        """`odom_topic`: the odometry topic to use (from --odom); None = pick it."""
        super().__init__()
        self.info = info
        self.odom_topic = odom_topic
        self.topic_times = topic_times  # message times per topic, from the index
        # Rate in each 1 s bucket of the bag, per topic: the data for the rate graph.
        self.topic_rates: dict[str, np.ndarray] = {}
        for name, times in topic_times.items():
            self.topic_rates[name] = rate_over_time(times, info.start, info.end)
        # The timer that animates "Loading odometry data..." (None when not loading).
        self.loading_timer: Timer | None = None
        self.loading_dots = 0

    def compose(self) -> ComposeResult:
        """Create the widgets, top to bottom, in the order they appear on screen."""
        duration_line = (
            f"Duration {self.info.duration:.1f} s · "
            f"{format_time_range(self.info.start, self.info.end)}"
        )
        yield Header()
        # `with` puts the widgets yielded inside it into the container.
        with Vertical(id="summary", classes="box"):
            yield Static(self.info.path.name, id="filename")
            yield Static(duration_line, id="times")
            yield Static("", id="odometry")  # filled in on_mount / by the worker
        yield DataTable(id="topics", classes="box", cursor_type="row")
        yield PlotextPlot(id="rate-graph", classes="box")
        yield Footer()

    def on_mount(self) -> None:
        """Set the theme, box titles, and fill the table. Runs once widgets exist."""
        # "ansi-dark" uses the terminal's own 16 colours instead of Textual's palette,
        # so bagman looks like the rest of the user's terminal (like htop does).
        self.theme = "ansi-dark"

        self.query_one("#summary").border_title = "Summary"
        self.query_one("#topics").border_title = "Topics"

        graph = self.query_one("#rate-graph", PlotextPlot)
        # Plotext's "clear" theme uses the terminal's default colours (no RGB), so
        # the plot fits the ansi-dark theme. The line colour is set in show_rate_graph.
        # No axis labels: the units are in the box title, which saves a row.
        graph.theme = "clear"

        table = self.query_one("#topics", DataTable)
        # Text(..., justify="right") right-aligns a cell; used for number columns
        # so the digits line up, and for their headers so they sit above the numbers.
        table.add_columns(
            "Topic",
            "Type",
            Text("Messages", justify="right"),
            Text("Rate", justify="right"),
        )
        for topic in self.info.topics:
            rate = precise_rate(self.topic_times[topic.name])
            table.add_row(
                topic.name,
                topic.msgtype,
                Text(str(topic.count), justify="right"),
                Text(format_rate(rate), justify="right"),
                key=topic.name,  # lets us find out which topic a row belongs to
            )

        if self.info.topics:
            self.show_rate_graph(self.info.topics[0].name)

        self.start_odometry()

    def start_odometry(self) -> None:
        """Pick the odometry topic at start-up and start reading it."""
        candidates = odometry_topics(self.info.topics)
        if self.odom_topic is not None:  # chosen with --odom (checked in __main__)
            self.read_odometry_in_background(self.odom_topic)
        elif len(candidates) == 1:
            self.read_odometry_in_background(candidates[0])
        elif len(candidates) == 0:
            self.query_one("#odometry", Static).update("No odometry topic")
        else:
            line = self.query_one("#odometry", Static)
            line.update("Several odometry topics: select one and press o")

    def action_pick_odometry(self) -> None:
        """The `o` key: use the topic of the selected table row as odometry."""
        table = self.query_one("#topics", DataTable)
        if table.row_count == 0:
            return
        # The cursor is a (row, column) coordinate; turn it into the row's key,
        # which is the topic name (set in add_row).
        row_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key
        topic = row_key.value
        if topic not in odometry_topics(self.info.topics):
            # A pop-up message in the bottom right corner that disappears by itself.
            self.notify(f"{topic} is not nav_msgs/Odometry", severity="warning")
            return
        self.read_odometry_in_background(topic)

    def read_odometry_in_background(self, topic: str) -> None:
        """Show the loading text and start the worker for `topic`."""
        line = self.query_one("#odometry", Static)
        line.remove_class("error")  # in case the previous topic failed
        line.update(LOADING_TEXT)
        self.stop_loading()  # in case a previous topic is still loading
        self.loading_dots = 0
        # set_interval calls animate_loading every 0.4 s until the timer is
        # stopped, so the dots count up while the worker reads the bag.
        self.loading_timer = self.set_interval(0.4, self.animate_loading)
        self.load_odometry(topic)

    def animate_loading(self) -> None:
        """Show 0, 1, 2, 3 dots after the loading text, then start over."""
        if not self.is_running:
            return  # the app is closing: its widgets may already be gone
        self.loading_dots = (self.loading_dots + 1) % 4
        line = self.query_one("#odometry", Static)
        line.update(LOADING_TEXT + "." * self.loading_dots)

    def stop_loading(self) -> None:
        """Stop the dots animation (the numbers or an error replace the text)."""
        if self.loading_timer is not None:
            self.loading_timer.stop()
            self.loading_timer = None

    # @work(thread=True) turns this method into a *worker*: calling it starts it in a
    # separate thread and returns at once, so the app keeps responding while the bag
    # is read. exclusive=True cancels a previous run if one is still going.
    @work(thread=True, exclusive=True)
    def load_odometry(self, topic: str) -> None:
        """Read odometry and work out its summary (slow: runs in a thread)."""
        # The Worker object for this run. A thread can't be stopped from outside, so
        # when another topic is picked, this run keeps reading but is marked as
        # cancelled; we check that before showing a result, so an old topic's
        # numbers never overwrite the new one's.
        worker = get_current_worker()
        try:
            summary = odometry_summary(read_odometry(self.info.path, topic))
        except BagError as error:
            if not worker.is_cancelled:
                # Widgets may only be changed from the app's own thread:
                # call_from_thread runs the given method there and waits for it.
                self.call_from_thread(self.show_odometry_error, str(error))
            return
        if not worker.is_cancelled:
            self.call_from_thread(self.show_odometry, topic, summary)

    def show_odometry(self, topic: str, summary: OdometrySummary) -> None:
        """Put the odometry numbers into the Summary box."""
        # A result can still arrive while the app is closing (Textual may remove the
        # widgets before it cancels the worker). is_running is False by then.
        if not self.is_running:
            return
        self.stop_loading()
        line = self.query_one("#odometry", Static)
        line.update(format_odometry(topic, summary))

    def show_odometry_error(self, message: str) -> None:
        """Show why odometry could not be read, in the error colour."""
        if not self.is_running:
            return  # the app is closing (see show_odometry)
        self.stop_loading()
        line = self.query_one("#odometry", Static)
        line.add_class("error")
        line.update(f"Odometry error: {message}")

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """When the table's cursor moves to a row, graph that row's topic.

        Textual calls `on_<widget>_<message>` methods automatically: here, the
        DataTable's RowHighlighted message.
        """
        self.show_rate_graph(event.row_key.value)

    def show_rate_graph(self, topic: str) -> None:
        """Plot one topic's rate over time (one point per 1 s bucket) as a line."""
        rates = self.topic_rates[topic]
        # Seconds since the bag's start: 0, 1, 2, ... (the start of each bucket).
        seconds = np.arange(len(rates))
        peak = rates.max() if len(rates) > 0 else 0.0

        graph = self.query_one("#rate-graph", PlotextPlot)
        plt = graph.plt  # plotext's plotting functions, drawing into this widget
        plt.clear_data()  # remove the previous topic's line, keep labels and theme
        plt.plot(seconds, rates, color="blue")
        # Always start the Hz axis at 0, so the line's height means something.
        plt.ylim(0, max(peak, 1.0) * 1.1)
        graph.refresh()  # plotext doesn't know the widget; ask Textual to redraw

        graph.border_title = f"Rate (Hz) over time (s) · {topic}"
        graph.border_subtitle = f"peak {peak:.1f} Hz"
