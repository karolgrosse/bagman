# bagman

[![CI](https://github.com/karolgrosse/bagman/actions/workflows/ci.yml/badge.svg)](https://github.com/karolgrosse/bagman/actions/workflows/ci.yml)

A terminal tool for evaluating robot test runs from ROS 1 `.bag` recordings.

It aims to answer three questions:

1. **What happened in this run?** Summary numbers and charts.
2. **Did the run meet the rules?** A rules file is checked against the bag, with a
   pass/fail verdict per rule.
3. **How do many runs compare?** A folder of bags becomes a results table.

bagman reads bags with [rosbags](https://gitlab.com/ternaris/rosbags), so no ROS
installation is needed.

> Work in progress. Single-bag overview works; rules and multi-run comparison are
> still to come.

## Usage

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 by itself).

```sh
uv sync
uv run bagman path/to/run.bag
uv run bagman path/to/run.bag --odom /pose   # choose the odometry topic
```

The screen shows:

- **Summary:** file name, duration and time range, and the odometry summary:
  distance driven, idle time (speed below 0.05 m/s), average speed, average while
  moving, and maximum speed. At start bagman reads the whole bag once in the
  background (a progress bar shows how far it is; big bags with camera images can
  take a minute or more). Odometry, `Enter` and `o` work once it's done (before
  that they say so); after that everything is instant.
- **Topics:** every topic with its message type, message count and rate.
- **Rate over time:** messages per second of the selected topic.

Press **Enter** on a topic to open its fields: every numeric field with its min, max
and mean, and a plot over time of the selected field. **Esc** goes back.

| Key | Action |
|---|---|
| `↑` `↓` | select a topic or field (the graph below follows) |
| `Enter` | open the selected topic's fields |
| `Esc` | back to the topics |
| `o` | use the selected topic as odometry (must be `nav_msgs/Odometry`) |
| `q` | quit |

Without `--odom`, bagman uses the bag's only `nav_msgs/Odometry` topic; if there are
several, select one and press `o`.

## Development

```sh
uv run pytest              # tests (synthetic bags, no ROS needed)
uv run ruff check          # lint
uv run ruff format         # format
```

## Test data

Example bags are not included in the repository. Download them into `data/bags/`:

| File | Source | Licence |
|---|---|---|
| `romr_stability_test.bag` (4.7 MB) | [ROMR project](https://osf.io/k83x7/), [direct download](https://osf.io/download/6u42q/) | GPL-3.0 |
| `tum_fr2_pioneer_360.bag` (787 MB) | [TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download), [direct download](https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_360.bag) | none stated; cite the publication |

```sh
mkdir -p data/bags
curl -L -o data/bags/romr_stability_test.bag https://osf.io/download/6u42q/
curl -L -o data/bags/tum_fr2_pioneer_360.bag https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_360.bag
```

## Licence

MIT, see [LICENSE](LICENSE).
