# 2026 Robot and Algorithm Competition — Dexterous Hand Object Sorting

Team: 2026ITEAM灵巧手二队

This package uses Genesis + DexSuite with a Franka Panda arm and an Allegro hand to identify, grasp, and sort **9 objects: 3 shapes × 3 objects with random colors**. All Python code contains Chinese comments, as required by the competition.

Task rule: **shape determines the destination zone** (cube = square zone, sphere = circular zone, cylinder = ring zone). Within each shape zone, the 3 objects are placed from dark to light from the right slot to the left slot in the overhead view (i.e., from +Y to -Y; darkest at the right). Colors are not a fixed slot mapping; the system must recognize shape and compare lightness.

## 1. Simulation platform and versions

| Item | Version |
| --- | --- |
| OS | Ubuntu 22.04 (WSL2) |
| Python | 3.10.12 |
| Simulator | Genesis / genesis-world 0.4.3 |
| Framework | DexSuite 0.1.1 (this repository) |
| Deep learning | PyTorch 2.8.0+cu128 |
| GPU used | NVIDIA RTX 5070 Laptop |
| Control rate | 20 Hz |

## 2. Dependencies and installation

Core dependencies are listed in `requirements.txt` / `pyproject.toml`:

```bash
conda create -n dexsuite python=3.10 -y
conda activate dexsuite
pip install -r requirements.txt
pip install -e .
```

Video encoding calls the `ffmpeg` binary directly; install it if missing:

```bash
sudo apt install ffmpeg
```

BC-T inference requires robomimic. The submission includes a ready-to-load `bc-t.pt`; install only the three runtime packages (their other dependencies are already in `requirements.txt`):

```bash
mkdir -p il_probe
pip install --target il_probe --no-deps -r requirements-il.txt
export PYTHONPATH="$PWD/il_probe:$PYTHONPATH"
```

The Chinese video labels use the bundled `assets/fonts/NotoSansSC-VF.ttf` (Noto Sans SC, SIL OFL 1.1; see `assets/fonts/OFL.txt`), so no system Chinese font is required. Pass `--font /path/to/font.ttf` to override it.

## 3. Running the main task

Run from the repository root:

```bash
source /path/to/venv/bin/activate
export PYTHONPATH=".:$PYTHONPATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
export PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=4
```

Main task: 9 objects (3 shapes × 3 random colors)

```bash
python -m scripts.sorting_pick_place \
  --device cpu --seeds 211 \
  --task sorting_shape_color \
  --checkpoint outputs/sorting_grasps/bc-t-act-comparison-0.3.8/train/bc-t.pt \
  --output outputs/sorting_pick_place/demo-211 --video
```

Outputs: `seed-211-sorting-1080p.mp4` (overview + wrist picture-in-picture + slow motion), `summary.json`, and `seed-211.json`. You can also run `bash run_demo.sh`; it uses `il_probe/` by default, or `IL_PROBE_DIR` if set.

Legacy nine-object three-color demo:

```bash
python -m scripts.sorting_pick_place --device cpu --seeds 211 \
  --task sorting_pick_place \
  --checkpoint outputs/sorting_grasps/bc-t-act-comparison-0.3.8/train/bc-t.pt \
  --output outputs/sorting_pick_place/legacy-211 --video
```

Unit tests:

```bash
python -m unittest tests.test_sorting_shape_color -v
```

## 4. Model source

- Grasp policy: **BC-T** (`robomimic` `TransformerGMMActorNetwork`), reading the last 8 frames, 5 Gaussian modes, and outputting 19-D actions (3-D relative wrist displacement + 16 finger joints).
- Weight: `outputs/sorting_grasps/bc-t-act-comparison-0.3.8/train/bc-t.pt` (about 460 KB).
  SHA-256: `11f982720dd8dc714fe4f69e0698f5de8c2cc63738f39a2049b619ff88c834d6`.
  The weight was provided by the project group / team senior; **it is not newly trained by this team**.
- Grasping depends only on shape, so it works for objects with arbitrary colors; color only affects the placement order.

## 5. Objects and zones

Definitions are in `dexsuite/environments/single/sorting/layout.py` and `environment.py`.

| Shape | Geometry | Height | Count |
| --- | --- | --- | --- |
| Cube | 0.050 × 0.050 × 0.050 m | 0.050 m | 3 |
| Sphere | radius 0.027 m | 0.054 m | 3 |
| Cylinder | radius 0.026 m, height 0.056 m | 0.056 m | 3 |

- **Random colors**: each object gets a random hue and saturation (S = 0.6–0.9); lightness is assigned from three levels `(0.35, 0.65, 0.95)`. The 3 objects of one shape each receive a different level.
- **Initial poses**: objects are randomly sampled in the reachable table area (not fixed), with a minimum inter-object gap and clearance from the three target zones; see `sample_objects` in `layout.py`.
- **Zones**: cube = square (0.25 × 0.25 m), sphere = circle (radius 0.125 m), cylinder = ring (outer radius 0.125 m, inner radius 0.098 m).
- **Slots**: 3 positions (right / center / left in the overhead view, i.e., +Y to -Y) per zone, spacing 0.090 m; no extra visual markers.
- **Ordering**: within one shape, the 3 objects are placed from dark to light from the right slot to the left slot in the overhead view.
- **Placement check**: object center within `(0.062, 0.045)` m of the slot center, released, settled, and touching the table.
- **Release clearance**: 0.002 m above the table.

## 6. Directory structure

```text
dexsuite/                       framework, robot/object models, task environments
scripts/sorting_pick_place.py   sorting entry point (--task selects task)
scripts/sorting_demo.py         scene and cameras
scripts/train_sorting_bc_t.py   BC-T training/evaluation
tests/test_sorting_shape_color.py  shape/lightness layout tests
assets/fonts/                   bundled Noto Sans SC font + OFL license
docs/                           reproduction guide, handoff notes, development report
outputs/                        run artifacts (ignored by default; bc-t.pt included)
```

## 7. Notes

- Run artifacts under `outputs/` are ignored by default; this submission only includes the BC-T weight `bc-t.pt`.
- If rendering fails under WSL2, confirm `PYOPENGL_PLATFORM=egl` and `LD_LIBRARY_PATH=/usr/lib/wsl/lib`.
- CPU + Mesa software rendering is used for reproducible comparisons; for GPU runs, change `--device cpu` to `cuda`.
- `torch` is pinned to `2.8.0` in `requirements.txt`; for the CUDA 12.8 wheel use `--index-url https://download.pytorch.org/whl/cu128`.
- Python comments are in Chinese as required; the README is in English for convenience.
