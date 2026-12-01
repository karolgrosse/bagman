"""Tests for the command line (__main__.py)."""

from pathlib import Path

import pytest

from bagman.__main__ import format_time_range, main


def test_sim_time_range():
    assert format_time_range(88.53, 222.37) == "sim time 88.5 s → 222.4 s"


def test_real_time_range_shows_a_date():
    text = format_time_range(1_700_000_000.0, 1_700_000_009.9)
    assert "sim time" not in text
    assert text.startswith("2023-11-")  # exact day/hour depend on the time zone


def test_prints_overview(synthetic_bag, capsys):
    # `capsys` is a built-in pytest fixture that captures what the code prints.
    exit_code = main([str(synthetic_bag)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "synthetic.bag" in output
    assert "Duration 9.9 s" in output
    assert "/odom" in output
    assert "nav_msgs/Odometry" in output


def test_missing_file_is_an_error(tmp_path: Path, capsys):
    # parser.error() exits the program; pytest.raises catches that exit here.
    with pytest.raises(SystemExit) as exit_info:
        main([str(tmp_path / "nope.bag")])
    assert exit_info.value.code == 2
    assert "does not exist" in capsys.readouterr().err


def test_folder_is_an_error(tmp_path: Path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([str(tmp_path)])
    assert exit_info.value.code == 2
    assert "is a folder" in capsys.readouterr().err


def test_not_a_bag_is_an_error(tmp_path: Path, capsys):
    not_a_bag = tmp_path / "notes.txt"
    not_a_bag.write_text("hello")
    with pytest.raises(SystemExit) as exit_info:
        main([str(not_a_bag)])
    assert exit_info.value.code == 2
    assert "not a readable ROS 1 bag" in capsys.readouterr().err
