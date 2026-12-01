"""The Textual app: shows one bag's overview (file, duration, topics table).

This module only displays data: it gets ready-made data from bagdata.py, asks
summary.py for the numbers, and never reads bags itself.
"""

from datetime import datetime

import numpy as np
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import DataTable, Footer, Header, Static

from bagman.bagdata import BagInfo, is_sim_time
from bagman.summary import precise_rate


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


class BagApp(App):
    """Overview of a single bag."""

    TITLE = "bagman"

    # No command palette (Ctrl+P): not needed yet, and Ctrl+P clashes with VS Code.
    ENABLE_COMMAND_PALETTE = False

    # Key bindings: (key, action, label shown in the footer).
    # "quit" is an action every Textual App already has.
    BINDINGS = [("q", "quit", "Quit")]

    # Styling, written in Textual's CSS. `#name` targets the widget with id="name".
    CSS = """
    #filename {
        text-style: bold;
        padding: 0 1;
    }
    #times {
        padding: 0 1 1 1;
    }
    #topics {
        height: 1fr;  /* take the remaining space; the table scrolls, not the screen */
    }
    """

    def __init__(self, info: BagInfo, topic_times: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.info = info
        self.topic_times = topic_times  # message times per topic, from the index

    def compose(self) -> ComposeResult:
        """Create the widgets, top to bottom, in the order they appear on screen."""
        duration_line = (
            f"Duration {self.info.duration:.1f} s · "
            f"{format_time_range(self.info.start, self.info.end)}"
        )
        yield Header()
        yield Static(self.info.path.name, id="filename")
        yield Static(duration_line, id="times")
        yield DataTable(id="topics", cursor_type="row")
        yield Footer()

    def on_mount(self) -> None:
        """Set the theme and fill the topics table. Called once the widgets exist."""
        # "ansi-dark" uses the terminal's own 16 colours instead of Textual's palette,
        # so bagman looks like the rest of the user's terminal (like htop does).
        self.theme = "ansi-dark"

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
            count_cell = Text(str(topic.count), justify="right")
            rate_cell = Text(format_rate(rate), justify="right")
            table.add_row(topic.name, topic.msgtype, count_cell, rate_cell)
