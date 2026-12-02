"""Command line entry point: `bagman <bag> [--odom TOPIC]` (or `python -m bagman`).

Checks the argument, reads the bag overview and message times, then opens the app.
Errors are reported here, on the normal terminal, before the app takes over the screen.
"""

import argparse
import sys
from pathlib import Path

from bagman.app import BagApp, odometry_topics
from bagman.bagdata import BagError, read_bag_info, read_topic_times


def build_parser() -> argparse.ArgumentParser:
    """Describe the command line arguments; argparse also generates `--help`."""
    parser = argparse.ArgumentParser(
        prog="bagman",
        description="Evaluate robot test runs from ROS 1 bags.",
    )
    parser.add_argument("path", type=Path, help="a ROS 1 .bag file")
    parser.add_argument(
        "--odom",
        metavar="TOPIC",
        help="the nav_msgs/Odometry topic to use (default: the only one in the bag)",
    )
    return parser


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
        topic_times = read_topic_times(path)
    except BagError as error:
        parser.error(str(error))

    if args.odom is not None and args.odom not in odometry_topics(info.topics):
        parser.error(f"--odom {args.odom}: no nav_msgs/Odometry topic of that name")

    BagApp(info, topic_times, odom_topic=args.odom).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
