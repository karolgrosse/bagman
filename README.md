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

> Work in progress. Nothing is usable yet.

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
