"""Tests for the command line (__main__.py): the error cases.

A valid bag opens the full-screen app, which is tested in test_app.py instead.
`capsys` is a built-in pytest fixture that captures what the code prints.
"""

from pathlib import Path

import pytest

from bagman.__main__ import main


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


def test_odom_topic_that_does_not_exist_is_an_error(odometry_bag, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([str(odometry_bag), "--odom", "/pose"])
    assert exit_info.value.code == 2
    assert "--odom /pose: no nav_msgs/Odometry topic" in capsys.readouterr().err


def test_odom_topic_of_the_wrong_type_is_an_error(synthetic_bag, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([str(synthetic_bag), "--odom", "/cmd_vel"])
    assert exit_info.value.code == 2
    assert "--odom /cmd_vel: no nav_msgs/Odometry topic" in capsys.readouterr().err
