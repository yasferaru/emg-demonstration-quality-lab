# OpenTouch

Source: <https://github.com/OpenTouch-MIT/opentouch> (data on Google Drive, IDs in the repo's
`scripts/download_data.sh`). Code licence: MIT (`pyproject.toml`); **no data licence stated**. Files are never
redistributed; put them in `$EMG_DATA_ROOT/opentouch/data/`. Reader: `src/emgqlab/data/opentouch.py`.

## What the release contains (checked on the files)

- 26 recordings (`<environment>_<place>_pN.hdf5`), 2,958 clips (`data/demo_XX`), 327,030 frames.
- Per clip, sharing one `timestamps` vector (int64 ns, ~30 Hz):
  `rgb_images_jpeg` (480×640 JPEG), `right_pressure` (N, 16, 16), `right_hand_landmarks` (N, 21, 3, 3D world
  coordinates; capture method not stated), `right_wrist_pos`, `right_palm_pos`, `camera_poses` (N, 4, 4),
  and in 2,864 of 2,958 clips `labels` (`low_light`, `hand_out_of_frame` flags).
- `final_annotations/<recording>_merged.csv`: object, object category, environment, action, grip type, free-text
  description, and `onset_idx` / `peak_idx` / `post_idx` frame indices per clip (a `model` column suggests some
  labels are model-generated).
- Right hand only (`hand_mode='right'` in all 26 files). No EMG.

## Tactile values and layout

- Values rise with contact from a high resting level (about 2,990 of a 3,072 range): in 290 annotated clips the
  mean taxel value at `peak_idx` exceeded the value at `onset_idx` in 98%.
- The vendor layout `preprocess/scratch/handLayoutNewest_meshid.json` (in the OpenTouch repo) places each taxel
  on a hand outline and marks 87 of the 256 grid positions as erased (unused); the remaining 169 taxels are
  used. Erased taxels are set to NaN by the reader.
- Canonical regions (`src/emgqlab/data/opentouch_tactile_regions.json`): palm 77, thumb 20, index 18, middle 18,
  ring 18, little 18 taxels; fingers split into tip and proximal. Finger identity was set from the MANO mesh
  vertices each taxel covers (nearest standard MANO fingertip vertex), not from the 2D drawing, which reads as
  mirrored; tip/proximal from distance to the fingertip vertex. Not confirmed by the glove authors.

## Splits used here

The release has no participant IDs. Held-out unit = environment (eat, fablab, grocery, hardware, home, office,
sports), leave-one-environment-out. Baselines and contact thresholds are fit on the other environments.
