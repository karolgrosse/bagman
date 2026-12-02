"""The Textual app: one bag's overview in boxes (summary, topics, rate graph).

This module only displays data: it gets ready-made data from bagdata.py and asks
summary.py for the numbers. The topics table and rate graph come from the bag's index
(instant); everything that needs message values (odometry, the topic screen) waits
for one background read of the whole bag, shown as a progress bar.
"""

from datetime import datetime

import numpy as np
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Header, ProgressBar, Static
from textual.worker import get_current_worker
from textual_plotext import PlotextPlot

from bagman.bagdata import (
    BagError,
    BagInfo,
    TopicInfo,
    is_sim_time,
    read_all_fields,
    read_odometry,
    read_topic_fields,
)
from bagman.summary import (
    OdometrySummary,
    odometry_summary,
    precise_rate,
    rate_over_time,
)
from bagman.topic_screen import TopicScreen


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
    BINDINGS = [
        ("q", "quit", "Quit"),
        # priority=True: the app sees Enter before the focused table does (a
        # DataTable uses Enter itself), so it can open the topic.
        Binding("enter", "open_topic", "Fields", priority=True),
        ("o", "pick_odometry", "Odometry topic"),
    ]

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
        # True once the whole bag has been read: Enter and `o` need message values.
        self.bag_read = False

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
            # While the bag is read: "Reading bag" and a progress bar. Afterwards
            # this row is hidden and the odometry lines appear in its place.
            with Horizontal(id="reading"):
                yield Static("Reading bag ", id="reading-label")
                yield ProgressBar(total=100, id="read-progress")
            yield Static("", id="odometry")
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
                # Cyan (the theme's "secondary" colour) sets types apart from names.
                Text(topic.msgtype, style="cyan"),
                Text(str(topic.count), justify="right"),
                Text(format_rate(rate), justify="right"),
                key=topic.name,  # lets us find out which topic a row belongs to
            )

        if self.info.topics:
            self.show_rate_graph(self.info.topics[0].name)

        self.query_one("#odometry").display = False  # shown once the bag is read
        self.read_bag()

    # @work(thread=True) turns this method into a *worker*: calling it starts it in a
    # separate thread and returns at once, so the app keeps responding while the bag
    # is read.
    @work(thread=True, exclusive=True)
    def read_bag(self) -> None:
        """Read the whole bag (slow on big bags: runs in a thread)."""
        # The Worker object for this run. Textual marks it cancelled when the app
        # closes; a thread can't be stopped from outside, so report() checks that and
        # tells bagdata to stop reading (otherwise quitting would wait for the read).
        worker = get_current_worker()

        def report(fraction: float) -> bool:
            """Called by bagdata about every 1 %: move the bar; False = stop."""
            if worker.is_cancelled:
                return False
            # Widgets may only be changed from the app's own thread:
            # call_from_thread runs the given method there and waits for it.
            self.call_from_thread(self.show_progress, fraction)
            return True

        try:
            finished = read_all_fields(self.info.path, report)
        except BagError as error:
            if not worker.is_cancelled:
                self.call_from_thread(self.show_read_error, str(error))
            return
        if finished and not worker.is_cancelled:
            self.call_from_thread(self.bag_read_done)

    def show_progress(self, fraction: float) -> None:
        """Move the progress bar (fraction 0..1 of the messages read)."""
        # A call can still arrive while the app is closing (Textual may remove the
        # widgets before it cancels the worker). is_running is False by then.
        if not self.is_running:
            return
        self.query_one("#read-progress", ProgressBar).update(progress=fraction * 100)

    def bag_read_done(self) -> None:
        """The whole bag is cached: show odometry and switch on Enter and `o`."""
        if not self.is_running:
            return
        self.bag_read = True
        self.query_one("#reading").display = False
        self.query_one("#odometry").display = True
        self.start_odometry()

    def show_read_error(self, message: str) -> None:
        """Show why the bag could not be read, in the error colour."""
        if not self.is_running:
            return
        self.query_one("#reading").display = False
        line = self.query_one("#odometry", Static)
        line.display = True
        line.set_classes("error")
        line.update(f"Could not read the bag: {message}")

    def start_odometry(self) -> None:
        """Pick the odometry topic once the bag is read, and show its numbers."""
        candidates = odometry_topics(self.info.topics)
        if self.odom_topic is not None:  # chosen with --odom (checked in __main__)
            self.show_odometry(self.odom_topic)
        elif len(candidates) == 1:
            self.show_odometry(candidates[0])
        elif len(candidates) == 0:
            self.show_odometry_note("No odometry topic")
        else:
            self.show_odometry_note("Several odometry topics: select one and press o")

    def show_odometry_note(self, text: str) -> None:
        """A message instead of odometry numbers, in the 'needs attention' colour."""
        line = self.query_one("#odometry", Static)
        line.set_classes("note")  # replaces any classes it had (done, error)
        line.update(text)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Which actions are available right now (Textual asks before running one).

        Enter and `o` act on the topics table, which only the main screen has (the
        app's bindings work on every screen). Returning False switches them off and
        hides them from the footer while the topic screen is shown.
        """
        if action in ("open_topic", "pick_odometry"):
            return not isinstance(self.screen, TopicScreen)
        return True

    def bag_still_reading(self) -> bool:
        """True (and a toast saying so) if the bag hasn't been read completely yet.

        Enter and `o` need message values, which only exist after the read.
        """
        if self.bag_read:
            return False
        self.notify(
            "Still reading the bag: wait for the progress bar", severity="warning"
        )
        return True

    def selected_topic(self) -> str | None:
        """The topic of the topics table's selected row (None if the table is empty)."""
        table = self.query_one("#topics", DataTable)
        if table.row_count == 0:
            return None
        # The cursor is a (row, column) coordinate; turn it into the row's key,
        # which is the topic name (set in add_row).
        return table.coordinate_to_cell_key(table.cursor_coordinate).row_key.value

    def action_open_topic(self) -> None:
        """Enter: open the topic screen for the selected topic (k9s style)."""
        topic = self.selected_topic()
        if topic is None or self.bag_still_reading():
            return
        data = read_topic_fields(self.info.path, topic)  # cached: instant
        if not data.values:
            self.notify(f"{topic} has no numeric fields", severity="warning")
            return
        # push_screen puts the new screen on top; Esc (pop_screen) goes back.
        self.push_screen(TopicScreen(topic, data, self.info.start))

    def action_pick_odometry(self) -> None:
        """The `o` key: use the topic of the selected table row as odometry."""
        topic = self.selected_topic()
        if topic is None or self.bag_still_reading():
            return
        if topic not in odometry_topics(self.info.topics):
            # A pop-up message in the bottom right corner that disappears by itself.
            self.notify(f"{topic} is not nav_msgs/Odometry", severity="warning")
            return
        self.show_odometry(topic)

    def show_odometry(self, topic: str) -> None:
        """Put `topic`'s odometry numbers into the Summary box (instant: cached)."""
        line = self.query_one("#odometry", Static)
        try:
            summary = odometry_summary(read_odometry(self.info.path, topic))
        except BagError as error:
            line.set_classes("error")
            line.update(f"Odometry error: {error}")
            return
        line.set_classes("done")  # green: the numbers are ready
        line.update(format_odometry(topic, summary))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """When the table's cursor moves to a row, graph that row's topic.

        Textual calls `on_<widget>_<message>` methods automatically: here, the
        DataTable's RowHighlighted message. Messages *bubble* up from the widget to
        its screen and then to the app, so this also hears the topic screen's
        fields table; only the topics table is meant here.
        """
        if event.data_table.id == "topics":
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
        plt.plot(seconds, rates, color="green")
        # Always start the Hz axis at 0, so the line's height means something.
        plt.ylim(0, max(peak, 1.0) * 1.1)
        graph.refresh()  # plotext doesn't know the widget; ask Textual to redraw

        graph.border_title = f"Rate (Hz) over time (s) · {topic}"
        graph.border_subtitle = f"peak {peak:.1f} Hz"
