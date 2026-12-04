# CDG figures

The figures of the CDG paper, their scripts and the data they are drawn from. Edit here, rebuild, and copy
the result into the paper.

| Figure | Script | Output |
|---|---|---|
| Fig. 1, full width in three columns, in Fig. 2's style (the paper's) | `figures/teaser_v3.py` | `out/teaser_v3.pdf` |
| Fig. 1, Tom's three-column draft | `figures/teaser_v2.py` | `out/teaser_v2.pdf` |
| Fig. 1's earlier one-column version | `figures/teaser.py` | `out/teaser.pdf` |
| that version as an editable PowerPoint slide | `figures/teaser_pptx.py` | `out/teaser.pptx` |
| Fig. 2 as an editable PowerPoint slide (written by `method.py`) | `figures/method.py` | `out/method.pptx` |
| Fig. 2, the method (full width) | `figures/method.py` | `out/method.pdf` |
| Fig. 3, the four domains (one column) | `figures/domains.py` | `out/domains.pdf` |
| Fig. 4, the sweeping failure case (one column) | `figures/sweep.py` | `out/sweep.pdf` |

`figures/canvas.py` holds what they share: colours, font, and drawing in inches.

## Setup

```bash
pip install -r requirements.txt
```

The figures use the font Noto Sans Mono (`fonts-noto` on Ubuntu, or from Google Fonts); without it,
matplotlib falls back to another font.

## Build

```bash
python figures/teaser_v3.py
python figures/teaser_v2.py
python figures/teaser.py
python figures/method.py
python figures/domains.py
python figures/sweep.py
python figures/teaser_pptx.py
./sync_paper.sh /path/to/the/paper     # copies out/ into the paper's figures/
```

## Data

Everything the scripts read is in `assets/`; nothing else is needed. When the data changes, replace the
files in `assets/` (same names) and rebuild. `make_assets.py` regenerates most of them from CDG's
outputs on a machine that has them; its docstring says where each file comes from.

- `space.npz`, `space.json`: hook toys' real-world episodes of human teleoperation, the program and the
  aligned program (gripper paths, camera, and each motion window's descriptors and cost under the both-stats
  measure), and the measure's DROID windows.
- `median_*.jpg`: the first frame of each source's median-length episode.
- `sim_paths.npz`, `sim_v*_start.png`, `demo_start.jpg`, `real_start.jpg`, `matched.json`:
  two versions of the aligned program in its simulator on the layout of the demonstration it was given, the
  human demonstration Fig. 2 shows, and the real episode closest to the final version's run, all seen from
  the same camera.
- `windows.npz`: three of the measure's held-out DROID joint windows, Fig. 2 a)'s sparklines.
- `results.json`: Fig. 1's successes of the fine-tuned models over `trials` real-robot trials (`null` = "?").
- `rollout_<source>.jpg`, `rollouts.npz`, `rollouts.json`: one trial of each fine-tuned model on the robot
  (human and aligned a success, program a failure; last frame, gripper path, which trial and its subgoals),
  fetched from the Hub by `make_assets.py --only rollouts` (pick the trials in its `ROLLOUTS`); a missing one
  shows as "?".
- `sweep/<row>_<t>s.png`: Fig. 4's frames, the evaluations' videos of the models fine-tuned on sweeping's human
  and aligned-program data on one layout at the moments the figure shows.
- `droid_*.jpg`: frames of DROID (`cadene/droid_1.0.1`, episodes 7, 60, 377).
- `domains/`: each domain's start, middle and end. Turn mug and pour are rendered with ABC-Sim's Blender
  renderer; hook toys and pack toys are frames of the aligned programs' real collections.
- `teleop_photo.jpg` (optional): a photo of the operator, inset in Fig. 1's human row.

## Colours

`figures/canvas.py` holds the palette, simplifiedsciencepublishing.com's accessible qualitative six (dark blue
#082a54 human, red #e02b35 program, teal #59a89c aligned / objective / pretraining distribution, purple
#a559aa coding agent) with its medium blue #2066a8 for the model and gold for actions; fills are each colour
at 18% over white (`tint`). Gripper-path dots use a brightened version (`bright`).
