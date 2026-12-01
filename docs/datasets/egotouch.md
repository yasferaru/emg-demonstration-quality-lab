# EgoTouch

Source: <https://huggingface.co/datasets/zhouzhoujy/EgoTouch> (88.51 GB; scenes Home, Office, Outdoor, Retail,
Workbench). **No dataset card and no licence field.** Files are never redistributed; put them in
`$EMG_DATA_ROOT/egotouch/`. Reader: `src/emgqlab/data/egotouch.py`. Only the **Workbench** scene was used here
(313 episodes, 32 tasks).

## What an episode contains (checked on the files)

`<Scene>/<task>/<timestamp>/`, all streams one record per video frame with `frame_index` and `ts` (s), ~30 Hz:

| File | Content |
|---|---|
| `chest.mp4`, `left.mp4`, `right.mp4` | 640×480 RGB (the authors' visualization labels the chest view "Head") |
| `pressure_grids.npz` | processed (N, 21, 21) per hand, 0–1, NaN outside a 217-cell hand template; also `tactile_max`, `bend_max` |
| `jq_pressure.json` | raw 256 values per hand + glove IMU quaternions |
| `wilor_hands.json`, `hamer_hands.json` | vision-estimated 21-joint hand pose per hand (some frames have no detection) |
| `rokoko_hands.json` | glove-mocap hand pose |
| `vive_poses.json` | wrist and chest tracker poses |
| `manual_contact_annotation.json` | per-episode left/right contact booleans |
| `masks.npz` | object/hand segmentation masks |

No EMG.

## Tactile layout

The processed grid is drawn as a hand: four fingers (tip block rows 2–5, proximal rows 7–11), a thumb (rows 6–9
and 11–12) and a palm (rows 13–17); the left hand is mirrored. Canonical regions
(`src/emgqlab/data/egotouch_tactile_regions.json`): palm 91, thumb 18, each finger 27 cells. Finger identity
comes from the template's thumb position and mirror symmetry; not confirmed by the authors. Because the file
also stores a `bend_max`, some cells may carry finger-bend rather than pressure; the authors' own visualization
labels the whole grid as pressure.

## Splits used here

`split.json` lists train / val / test_seen / test_unseen by `<Scene>/<task>/<timestamp>`. Of the 313 local
Workbench episodes: 248 train, 28 val, 32 test_seen, 5 not listed (excluded). None of the 61 Workbench
test_unseen episodes are in the released folder, so unseen-task evaluation is not possible. Here train + val
are training data and test_seen is held out; participant identity is not given.
