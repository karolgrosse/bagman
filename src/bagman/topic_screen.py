"""The topic screen: every numeric field of one topic, and a plot of the selected one.

Opened from the main screen with Enter on a topic, closed with Esc (k9s style: Enter
drills in, Esc goes back). It gets the topic's values ready-made (the app only allows
Enter once the whole bag has been read), so it shows them at once.
"""

import numpy as np
from rich.text import Text
from textual.app import ComposeResult
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header
from textual_plotext import PlotextPlot

from bagman.bagdata import TopicFields
from bagman.summary import downsample_minmax


def format_number(value: float) -> str:
    """Up to 4 significant digits: '-14.57', '0.002345', '640', '1.7e+09'.

    Fields range from tiny angles to image widths to timestamps, so a fixed number
    of decimals wouldn't fit them all.
    """
    return f"{value:.4g}"


def format_stats(values: np.ndarray) -> tuple[str, str, str]:
    """Min, max and mean of one field as text; '–' if the topic has no messages."""
    if len(values) == 0:
        return "–", "–", "–"
    return (
        format_number(values.min()),
        format_number(values.max()),
        format_number(values.mean()),
    )


class TopicScreen(Screen):
    """Fields table (name, min, max, mean) and a plot that follows the cursor."""

    # "app.pop_screen" calls the App's pop_screen action: back to the main screen.
    BINDINGS = [("escape", "app.pop_screen", "Back")]

    def __init__(self, topic: str, data: TopicFields, start: float) -> None:
        super().__init__()
        self.topic = topic
        self.data = data  # every numeric field of the topic (from bagdata's cache)
        self.start = start  # the bag's start, so the time axis counts from 0 s

    def compose(self) -> ComposeResult:
        yield Header()
        yield DataTable(id="fields", classes="box", cursor_type="row")
        yield PlotextPlot(id="field-plot", classes="box")
        yield Footer()

    def on_mount(self) -> None:
        """Fill the fields table and plot the first field."""
        self.sub_title = self.topic  # the header shows "bagman — /imu"
        self.query_one("#field-plot", PlotextPlot).theme = "clear"  # ANSI colours

        table = self.query_one("#fields", DataTable)
        table.border_title = f"Fields · {self.topic}"
        table.add_columns(
            "Field",
            Text("Min", justify="right"),
            Text("Max", justify="right"),
            Text("Mean", justify="right"),
        )
        for field, values in self.data.values.items():
            low, high, mean = format_stats(values)
            table.add_row(
                field,
                Text(low, justify="right"),
                Text(high, justify="right"),
                Text(mean, justify="right"),
                key=field,
            )
        table.focus()  # so the arrow keys move this table's cursor
        first_field = next(iter(self.data.values))  # the first key of the dict
        self.show_field_plot(first_field)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """When the cursor moves to a field, plot that field."""
        self.show_field_plot(event.row_key.value)

    def show_field_plot(self, field: str) -> None:
        """Plot one field over time, shrunk to about one point pair per column."""
        seconds = self.data.times - self.start
        # One bucket per terminal column. The plot is a bit narrower than the
        # terminal, so this is at least as much detail as it can show. (The plot's
        # own width isn't known yet the first time: the screen isn't laid out.)
        seconds, values = downsample_minmax(
            seconds, self.data.values[field], self.app.size.width
        )
        plot = self.query_one("#field-plot", PlotextPlot)
        plt = plot.plt
        plt.clear_data()
        plt.plot(seconds, values, color="green")
        plot.refresh()
        plot.border_title = f"{field} over time (s) · {self.topic}"
        plot.border_subtitle = f"{len(self.data.times)} points"
