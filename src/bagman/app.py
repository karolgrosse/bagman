"""The Textual app: one bag's overview in boxes (summary, topics, rate graph).

This module only displays data: it gets ready-made data from bagdata.py, asks
summary.py for the numbers, and never reads bags itself.
"""

import math
from datetime import datetime

import numpy as np
from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import DataTable, Footer, Header, Sparkline, Static

from bagman.bagdata import BagInfo, is_sim_time
from bagman.summary import downsample_max, precise_rate, rate_over_time

# Characters for the text sparkline, from lowest to highest bar.
SPARK_CHARS = "▁▂▃▄▅▆▇█"
# How many characters wide the sparkline column in the topics table is.
SPARK_WIDTH = 24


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


def text_sparkline(values: np.ndarray) -> str:
    """One character per value: '▁' (low) … '█' (the topic's own maximum).

    Zero is a space, so a gap (no messages at all) stands out as a hole.
    Each topic is scaled to its own maximum: the shape matters, not the height.
    """
    peak = values.max() if len(values) > 0 else 0.0
    chars = []
    for value in values:
        if value <= 0 or peak <= 0:
            chars.append(" ")
        else:
            # value / peak is in (0, 1]; times 8 and rounded up gives 1..8.
            level = math.ceil(value / peak * len(SPARK_CHARS))
            chars.append(SPARK_CHARS[level - 1])
    return "".join(chars)


class BagApp(App):
    """Overview of a single bag."""

    TITLE = "bagman"

    # No command palette (Ctrl+P): not needed yet, and Ctrl+P clashes with VS Code.
    ENABLE_COMMAND_PALETTE = False

    # Key bindings: (key, action, label shown in the footer).
    # "quit" is an action every Textual App already has.
    BINDINGS = [("q", "quit", "Quit")]

    # Styling, written in Textual's CSS (see docs/textual-styling.md).
    # `#name` targets the widget with id="name"; `.name` targets class="name".
    CSS = """
    /* Every box: rounded border, a gap around it, a little room inside. */
    HeaderIcon { display: none; }
    .box {
        border: round $primary;
        margin: 1 1 0 1;  /* top right bottom left: gaps between boxes */
        padding: 0 1;
    }
    #summary {
        height: auto;  /* as tall as its content */
    }
    #filename {
        text-style: bold;
    }
    #topics {
        height: 1fr;  /* take the remaining space; the table scrolls, not the screen */
    }
    #rate-graph {
        height: 8;  /* 6 rows of bars + 2 for the border */
        /* All four sides: in Textual, `margin-bottom: 1` here would reset the
           other sides from .box to 0. */
        margin: 1 1 1 1;
    }
    """

    def __init__(self, info: BagInfo, topic_times: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.info = info
        self.topic_times = topic_times  # message times per topic, from the index
        # Rate in each 1 s bucket of the bag, per topic: the data for the sparklines.
        self.topic_rates: dict[str, np.ndarray] = {}
        for name, times in topic_times.items():
            self.topic_rates[name] = rate_over_time(times, info.start, info.end)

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
        yield DataTable(id="topics", classes="box", cursor_type="row")
        yield Sparkline([], id="rate-graph", classes="box", summary_function=max)
        yield Footer()

    def on_mount(self) -> None:
        """Set the theme, box titles, and fill the table. Runs once widgets exist."""
        # "ansi-dark" uses the terminal's own 16 colours instead of Textual's palette,
        # so bagman looks like the rest of the user's terminal (like htop does).
        self.theme = "ansi-dark"

        self.query_one("#summary").border_title = "Summary"
        self.query_one("#topics").border_title = "Topics"

        table = self.query_one("#topics", DataTable)
        # Text(..., justify="right") right-aligns a cell; used for number columns
        # so the digits line up, and for their headers so they sit above the numbers.
        table.add_columns(
            "Topic",
            "Type",
            Text("Messages", justify="right"),
            Text("Rate", justify="right"),
            "Rate over time",
        )
        for topic in self.info.topics:
            rate = precise_rate(self.topic_times[topic.name])
            small_rates = downsample_max(self.topic_rates[topic.name], SPARK_WIDTH)
            table.add_row(
                topic.name,
                topic.msgtype,
                Text(str(topic.count), justify="right"),
                Text(format_rate(rate), justify="right"),
                text_sparkline(small_rates),
                key=topic.name,  # lets us find out which topic a row belongs to
            )

        if self.info.topics:
            self.show_rate_graph(self.info.topics[0].name)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """When the table's cursor moves to a row, graph that row's topic.

        Textual calls `on_<widget>_<message>` methods automatically: here, the
        DataTable's RowHighlighted message.
        """
        self.show_rate_graph(event.row_key.value)

    def show_rate_graph(self, topic: str) -> None:
        """Show one topic's rate over time in the big sparkline box."""
        rates = self.topic_rates[topic]
        graph = self.query_one("#rate-graph", Sparkline)
        graph.data = list(rates)
        graph.border_title = f"Rate over time · {topic}"
        graph.border_subtitle = f"peak {rates.max():.1f} Hz" if len(rates) else ""
