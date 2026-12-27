# Multi-Object Motion Estimation

**Dense optical flow and background subtraction for multiple moving objects — from a single video to one motion vector per object.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.11-8CAAE6?logo=scipy&logoColor=white)
![Tests](https://img.shields.io/badge/tests-9%20passing-2e7d32)
![License](https://img.shields.io/badge/code%20license-MIT-0b3d6b)

A self-contained computer vision project that detects moving objects in grayscale video and estimates what each object does between consecutive frames. It runs unchanged on two real sequences: pedestrians on a street and vehicles on a highway.

The pipeline combines three classic ideas:

1. **Temporal-median background subtraction** to locate moving silhouettes.
2. **Horn–Schunck dense optical flow on a 4-level pyramid** to estimate motion everywhere, including large displacements.
3. **Median pooling per connected component** to turn a dense vector field into one robust displacement vector per object.

Everything is written from scratch with **NumPy, SciPy, Pillow and Matplotlib** — no OpenCV.

---

## Visual results

**Why a pyramid is needed.** Single-scale Horn–Schunck underestimates the left walker's motion (`u = −1.85 px/frame`); the 4-level pyramid recovers it (`u = −10.67 px/frame`).

![Single scale versus four-level pyramid on the left walker](outputs/real_street/compare_00.png)

**Background subtraction versus frame differencing.** The median-background mask gives fuller silhouettes and separates all seven street components (largest `o7` = 2,761 px).

![Frame differencing versus median background masks](outputs/real_street/masks_compare_00.png)

| Street pair 0 — 7 detected objects | Highway pair 0 — 6 detected objects |
|---|---|
| ![Street frames with component boxes](outputs/real_street/objects_00.png) | ![Highway frames with component boxes](outputs/vehicles/objects_00.png) |

More figures are in [`outputs/`](outputs/) and in the [report](report/report.pdf).

---

## Results at a glance

| | Street sequence | Highway sequence |
|---|---|---|
| Source | OpenCV `vtest.avi`, frames 720–739 | CDNet 2014 `highway` via BGSLibrary, frames 880–899 |
| Frames / size | 20 grayscale frames · 768 × 576 | 20 grayscale frames · 320 × 240 |
| Scene | Static camera · 8 pedestrians | Static camera · 4 complete cars + 1 car entering at the bottom edge |
| Components in pair 0 | **7** (8 pedestrians; `o7` merges two walkers, 2,761 px) | **6** (4 complete cars `o4`–`o7` + 2 edge fragments `o8`, `o9`) |
| Fastest object, pair 0 | `o9`: **−10.67, −3.66 px/frame** (≈ 11.3 px/frame total) | nearest complete car `o7`: **+3.51 px/frame** vertically (far car `o4`: +0.49) |
| Global background motion `g` | ≈ (0.00, 0.00) px/frame | all pairs: \|g\| < 0.1 px/frame |
| Variation over 19 pairs | 4–9 blobs per pair | 3–6 blobs per pair |

Exact per-object rows for every pair are in [`outputs/real_street/metrics.csv`](outputs/real_street/metrics.csv) (117 object rows) and [`outputs/vehicles/metrics.csv`](outputs/vehicles/metrics.csv) (78 object rows).

The highway result also shows the expected perspective effect: the nearest complete car (`o7`) moves about **7.1× faster** vertically than the far car (`o4`) for the same road direction. The two fragments (`o8`, `o9`) belong to a separate car entering at the bottom edge, so they are excluded from the four-car comparison.

---

## Pipeline

```mermaid
flowchart LR
    A["20 grayscale frames<br/>I_t(x, y)"] --> B["temporal_median_background()<br/>B = median_t I_t"]
    B --> C["background_mask()<br/>|I_t − B| > 30<br/>opening 1 + closing 2"]
    C --> D["components()<br/>4-connected blobs<br/>area ≥ 300 px"]
    A --> E["horn_schunck_pyramid()<br/>4 levels: blur + downsample"]
    E --> F["global_motion()<br/>median flow over background"]
    E --> G["object_motion()<br/>median flow inside each blob"]
    D --> F
    D --> G
    F --> H["residual()<br/>r = object motion − global motion"]
    G --> H
    H --> I["metrics.csv + figures"]
```

### Method details

- **Background model:** per-pixel median over 20 frames. A pedestrian or vehicle covers a pixel in only a few frames, so the median returns the empty road or pavement.
- **Segmentation:** `|frame − B| > 30`, then binary opening (1 iteration) and closing (2 iterations), 4-connected component labeling, and area filtering at `300 px`.
- **Optical flow:** brightness constancy `Iₓu + Iᵧv + Iₜ ≈ 0` is underdetermined per pixel (aperture problem); Horn–Schunck adds a smoothness penalty (`λ = 5.0`, passed as `alpha` in `src/flow.py`) and solves it with 60 Gauss–Seidel sweeps per level.
- **Coarse-to-fine:** a first-order linearisation is valid only for small displacements. A 4-level pyramid halves the street image three times (`576×768 → 288×384 → 144×192 → 72×96`), estimates flow at the coarsest level, upsamples and warps the next frame, and refines each finer level. The highway sequence goes `240×320 → 120×160 → 60×80 → 30×40`.
- **Object motion:** the median flow inside each connected component; **residual** = object median − background median. For a fixed camera, `g ≈ 0`.

---

## Quick start

Tested with Python 3.12. Pinned versions are in [`requirements.txt`](requirements.txt); a working C/Fortran toolchain is needed only if wheels are unavailable for your platform.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run the complete pipeline on both sequences:

```bash
# Street: 19 pairs, ~25 s
.venv/bin/python run_pipeline.py \
    --seq sequences/real_street/frames \
    --out outputs/real_street \
    --fig-pairs 0,5

# Highway: 19 pairs, ~5 s
.venv/bin/python run_pipeline.py \
    --seq sequences/vehicles/frames \
    --out outputs/vehicles \
    --fig-pairs 0,5,10,15

# Fast first-pair smoke test (writes to ignored outputs/test_run/)
.venv/bin/python run_pipeline.py --max-pairs 1 --out outputs/test_run
```

> Pass `--out` explicitly when using `--max-pairs`. Without it, the CLI writes to the default `outputs/real_street/` folder and would overwrite the full-run figures and `metrics.csv` with a one-pair result.

Run the tests:

```bash
.venv/bin/python test_pipeline.py
```

**9 tests, under 6 seconds** — controlled-shift recovery, real street pair 0 (7 components, largest 2,761 px, left walker moves left, global motion zero, no NaN), real highway pair 0 (≥3 components, background below 0.1 px/frame, bottom-edge component moves above 3 px/frame, no NaN), and CLI output contract (`metrics.csv` + three figures). Timing varies by machine.

### CLI options

| Option | Default | Meaning |
|---|---|---|
| `--seq` | `sequences/real_street/frames` | Frame folder containing `frame_*.png` |
| `--out` | `outputs/real_street` | Output directory |
| `--levels` | `4` | Number of pyramid levels |
| `--max-pairs` | `0` (all) | Process only the first N pairs |
| `--fig-pairs` | `0,5,10,15` | Pairs for which to save flow / mask / objects figures |

### Outputs

For every processed pair the CLI prints global motion and object count. It writes:

- `flow_XX.png` — Horn–Schunck dense field drawn over the frame (arrows ×4, colour bar in px/frame)
- `mask_XX.png` — pixels differing from the median background
- `objects_XX.png` — bounding boxes and IDs of detected components
- `metrics.csv` — one row per object per pair:

```text
pair, gx, gy, n_objects, object, area, cx, cy, u, v, res_u, res_v
```

---

## Repository structure

```text
FINAL-PROJECT/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── run_pipeline.py           # CLI: frames → background → mask → components → flow → separation → figures/CSV
├── test_pipeline.py          # 9 acceptance tests
├── make_report_figures.py    # regenerates the two comparison figures used in the report
├── src/
│   ├── frames.py             # grayscale frame loading, temporal-median background
│   ├── masks.py              # frame differencing, background subtraction masks, morphology
│   ├── components.py         # connected components, centroids, bounding boxes
│   ├── flow.py               # derivatives, Horn–Schunck, 4-level pyramid, warp, upsample
│   ├── separation.py         # global motion, per-object motion, residual
│   └── visuals.py            # quiver, mask overlay, object boxes
├── sequences/
│   ├── real_street/frames/   # 20 frames (720–739), 768×576, + source.txt
│   └── vehicles/frames/      # 20 frames (880–899), 320×240, + source.txt
├── outputs/
│   ├── real_street/          # metrics.csv + flow/mask/objects figures + comparison figures
│   └── vehicles/             # metrics.csv + flow/mask/objects figures
├── report/
│   ├── report.pdf            # 7-page project report
│   ├── report.html           # HTML source of the report
│   └── FST-Marrakech.png     # institutional logo used on the report cover
└── presentation/
    ├── presentation_final_16slides.pdf   # 16-slide project presentation (16:9)
    ├── presentation_brief_2pages.pdf     # two-page presenter brief and Q&A
    ├── linkedin_carousel_9slides.pdf     # 9-slide 4:5 LinkedIn carousel
    └── linkedin_post_copy.md             # caption + per-slide alt text
```

The `.venv/`, `__pycache__/` and `outputs/test_run/` paths are ignored by git.

---

## Data & provenance

Both clips are public benchmark material; the exact source, license and extraction command are stored next to the frames:

- **Street** — OpenCV sample data `vtest.avi`, frames 720–739, 768×576, grayscale, Apache-2.0. See [`sequences/real_street/source.txt`](sequences/real_street/source.txt).
- **Highway** — CDNet 2014 `highway` sequence distributed in BGSLibrary (`dataset/video03.avi`), frames 880–899, 320×240, grayscale, MIT. See [`sequences/vehicles/source.txt`](sequences/vehicles/source.txt).

The 20 extracted frames of each clip are included in the repository so the results can be reproduced offline.

---

## Report & presentation

- **Report (7 pages):** [`report/report.pdf`](report/report.pdf) · [HTML source](report/report.html)
- **Slides (16 slides, 16:9):** [`presentation/presentation_final_16slides.pdf`](presentation/presentation_final_16slides.pdf)
- **Presenter brief (2 pages):** [`presentation/presentation_brief_2pages.pdf`](presentation/presentation_brief_2pages.pdf)
- **LinkedIn carousel (9 slides, 4:5):** [`presentation/linkedin_carousel_9slides.pdf`](presentation/linkedin_carousel_9slides.pdf)

The presentation includes post hoc trajectory tracks added only for visualisation; the pipeline in this repository reports independent measurements per frame pair and does not track identities across pairs.

---

## Limitations & next steps

- **Static-camera background model:** objects that stay parked for most of the 20 frames enter the median background; a moving camera would need homography or a parametric camera-motion model.
- **Silhouettes, not identities:** touching people merge into one component (`o7`), and a vehicle cut by the image border splits into fragments (`o8`/`o9`). There is no tracking across frames in the pipeline.
- **One translation vector per component:** rotation, scaling and non-rigid deformation are averaged out.
- **Fixed parameters:** threshold `30`, minimum area `300`, smoothness weight `λ = 5.0` (`alpha` in `src/flow.py`), 60 iterations and 4 levels are fixed across both resolutions; other footage may need retuning.
- **No ground-truth labels:** validation is based on physical consistency, controlled-shift tests, background-motion bounds and reproducible metrics.

Natural extensions: identity tracking across frames, adaptive or GMM background subtraction, clustering by motion direction, homography for moving cameras, and combining Lucas–Kanade corners with the dense field at motion boundaries.

---

## Author & acknowledgements

**LUWI Mafuleti** — IRISI Engineering, S3  
Faculty of Sciences and Techniques, Marrakech (FST Marrakech)  
Course: Computer Vision · Project 2 · 2026–2027  
Instructor: **Pr. Laila AMIR**

Code released under the [MIT License](LICENSE). The two video sequences remain under their original licenses (Apache-2.0 and MIT) as documented in `sequences/*/source.txt`.
