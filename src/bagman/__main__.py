"""Command line entry point: `bagman <bag>` (or `python -m bagman <bag>`).

For now it prints the bag overview as text. Once the Textual app exists (step 5),
it will open the app instead.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

from bagman.bagdata import BagError, BagInfo, is_sim_time, read_bag_info


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line arguments; argparse also generates `--help`."""
    parser = argparse.ArgumentParser(
        prog="bagman",
        description="Evaluate robot test runs from ROS 1 bags.",
    )
    parser.add_argument("path", type=Path, help="a ROS 1 .bag file")
    return parser


def format_time_range(start: float, end: float) -> str:
    """'sim time 88.5 s → 222.4 s' for Gazebo bags, local date and time otherwise."""
    if is_sim_time(start):
        return f"sim time {start:.1f} s → {end:.1f} s"
    start_text = datetime.fromtimestamp(start).strftime("%Y-%m-%d %H:%M:%S")
    end_text = datetime.fromtimestamp(end).strftime("%H:%M:%S")
    return f"{start_text} → {end_text}"


def format_overview(info: BagInfo) -> str:
    """The bag overview as plain text lines (temporary, until the app exists)."""
    lines = [
        info.path.name,
        f"Duration {info.duration:.1f} s · {format_time_range(info.start, info.end)}",
        "",
        f"{'Topic':30} {'Type':32} {'Messages':>8} {'Rate':>10}",
    ]
    for topic in info.topics:
        rate = f"{topic.rate:.1f} Hz"
        lines.append(f"{topic.name:30} {topic.msgtype:32} {topic.count:>8} {rate:>10}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run bagman. `argv` is for tests; normally it's None and argparse reads sys.argv.

    Returns the exit code: 0 = success. Bad arguments exit with code 2 (argparse's
    convention) via `parser.error`.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    path: Path = args.path

    if not path.exists():
        parser.error(f"{path} does not exist")
    if path.is_dir():
        parser.error(f"{path} is a folder; only single bag files are supported for now")

    try:
        info = read_bag_info(path)
    except BagError as error:
        parser.error(str(error))

    print(format_overview(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
