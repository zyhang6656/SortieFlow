# SortieFlow

Round-trip trajectory planning for fixed-wing aircraft in 3D urban environments. SortieFlow uses a conditional flow model to propose control sequences for weighted Hybrid A* search. The PX4 Gazebo Classic plane is ported to MuJoCo/MJX with 25 physics steps per 100 ms command and a 2 m arrival radius.

## Environment

Windows x64, Python 3.13 and CUDA PyTorch 2.11.0 (cu128). Install PyTorch first, then run `python -m pip install -r requirements.txt`. Figures use Times New Roman and MuJoCo rendering.

## Model

The repository includes the selected epoch 14 weights and validation scores. Run `python -m algorithms.sortieflow.evaluate select` from the repository root to check the selection on eight independent maps.

To train from scratch, use a separate checkout. Expert generation replaces the dataset manifest tied to the published checkpoint.

```sh
python -m algorithms.sortieflow.expert
python -m algorithms.sortieflow.prepare
python -m algorithms.sortieflow.train --epochs 40
```

## Experiments

Run each module with `python -m`. For new city flights run `analysis.four_experiments.baselines` (SAS-A*+JITEP, SFC-SCP and A-B-spline) and `analysis.sortieflow.run` before comparing results. Timings and online replanning depend on hardware.

| Experiment | Module | Input |
| --- | --- | --- |
| 1, 3 · 100 paired cities with 54 and 72 buildings | `analysis.sortieflow.compare --repeat` | New city flights |
| 2 · Dynamic residuals on map 4241 | `analysis.sortieflow.quality` | Flight records (separate input) |
| 4 · Successive turns on map 4180 | `analysis.sortieflow.turns` | Flight records (separate input) |
| 5 · C-shaped obstacles | `analysis.local_replanning.static` | Included scene |
| 6 · Moving obstacles | `analysis.local_replanning.staged_flight` | Initial plan and checksums (separate inputs) |

## License

Original SortieFlow code is licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](LICENSE). For attribution, please credit the SortieFlow authors and link to [this repository](https://github.com/zyhang6656/SortieFlow).

Third-party components retain their own terms. See [third-party notices](THIRD_PARTY.md).
