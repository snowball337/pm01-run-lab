# PM01 forward-running expert motions

This dataset contains the six manually reviewed positive PM01 running clips used by
`AMP-Run-Flat-PM01-v1`. The source motions were retargeted with GMR, replayed in Isaac Sim,
cropped to stable forward-running intervals, and validated before being copied here.

| File | Source interval (s) | Frames | Duration (s) | Mean horizontal speed (m/s) |
| --- | ---: | ---: | ---: | ---: |
| `01_clip1_positive.npz` | `[112.400, 114.833)` | 73 | 2.433 | 1.974 |
| `02_clip8_positive.npz` | `[45.700, 47.900)` | 66 | 2.200 | 2.576 |
| `03_clip2_positive.npz` | `[56.500, 58.100)` | 48 | 1.600 | 2.419 |
| `04_clip3_positive.npz` | `[51.200, 52.600)` | 42 | 1.400 | 2.708 |
| `05_clip9_positive.npz` | `[84.200, 85.500)` | 39 | 1.300 | 2.802 |
| `06_clip10_positive.npz` | `[7.700, 9.200)` | 45 | 1.500 | 2.882 |

The six source clips contain 313 frames and 10.433 seconds of unique motion.
`config/dataset.yaml` preserves this original six-clip set. The Natural runner uses
`config/dataset_balanced.yaml`, which adds one sagittally mirrored copy of every clip,
producing 12 equally weighted motions and 626 sampled frames. Mirroring balances the
systematic right-arm excursion bias without overwriting or altering the reviewed originals.

Mirrored files are generated reproducibly with:

```bash
python scripts/amp/mirror_pm01_npz.py \
  --input_folder datasets/amp/pm01_run/data \
  --output_folder datasets/amp/pm01_run/data/mirrored
```

The original reviewed artifacts and validation reports remain under:

```text
/home/qw/文档/leju_output/gmr_data/pm01_true_run_round2/
```
