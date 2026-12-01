# ActionSense (MIT ActionNet) wearables

Source: <https://action-net.csail.mit.edu/data.html>. Files are not redistributed; download them into
`$EMG_DATA_ROOT/actionsense/wearables/` (see the dataset folder's `README_datasets.md`). The reader is
`src/emgqlab/data/actionsense.py`.

The ActionNet code is MIT-licensed (copyright MIT CSAIL / Joseph DelPreto); the data page names no
data licence, so we treat the data as research-use only.

## What the reader exposes

| Item | Source stream | Notes |
|---|---|---|
| Left / right EMG, 8 channels | `myo-left/emg`, `myo-right/emg` | int8-range "Normalized" Myo counts, about 162 Hz effective |
| Tactile, 32×32 per hand | `tactile-glove-{left,right}/tactile_data` | raw ADC; values ≥ 1024 are invalid (set to NaN, following the official ActionNet analysis), about 6 Hz |
| Tactile hand regions | `actionsense_tactile_layout.json` | palm 23×19, thumb 5×9, little 11×4, index/middle/ring 13×4. **Block positions in the grid are not documented upstream, so region sums are disabled until they are supplied.** |
| Activity labels | `experiment-activities/activities` | Start/Stop rows paired into segments; `valid` is true only if both rows say "Good" |
| World-camera frame times | `eye-tracking-video-world/frame_timestamp` | timestamps only; the video itself is a separate download |
| Hand speed (motion fallback) | `xsens-segments/velocity_cm_s`, segments 10 (right hand) and 14 (left hand) | used when world video is not available |

All streams are aligned with `common_timeline()` / `resample_zoh()` on the recorded `time_s`
(host receive time). Resampling is a causal zero-order hold, so no grid point uses a later sample.

## HDF5 tree (S00, `2022-06-07_18-11-37_streamLog_actionNet-wearables_S00.hdf5`)

`time_str` datasets are omitted; every stream also has `time_s` with the same length as `data`.
Rates are `(n − 1) / duration` from `time_s`.

| device | stream | dataset | shape | dtype | samples | duration (s) | rate (Hz) |
|---|---|---|---|---|---|---|---|
| experiment-activities | activities | data | (104, 4) | |S500 | 104 | 3069.4 | 0.03 |
| experiment-activities | activities | time_s | (104, 1) | float64 | 104 | 3069.4 | 0.03 |
| experiment-calibration | arms | data | (0, 8) | |S80 | 0 |  |  |
| experiment-calibration | arms | time_s | (0, 1) | float64 | 0 |  |  |
| experiment-calibration | body | data | (6, 6) | |S80 | 6 | 3200.4 | 0.0 |
| experiment-calibration | body | time_s | (6, 1) | float64 | 6 | 3200.4 | 0.0 |
| experiment-calibration | gaze | data | (0, 5) | |S80 | 0 |  |  |
| experiment-calibration | gaze | time_s | (0, 1) | float64 | 0 |  |  |
| experiment-calibration | hand_poses | data | (0, 5) | |S80 | 0 |  |  |
| experiment-calibration | hand_poses | time_s | (0, 1) | float64 | 0 |  |  |
| experiment-calibration | tactile_gloves | data | (2, 5) | |S80 | 2 | 10.2 | 0.1 |
| experiment-calibration | tactile_gloves | time_s | (2, 1) | float64 | 2 | 10.2 | 0.1 |
| experiment-calibration | third_party | data | (0, 7) | |S80 | 0 |  |  |
| experiment-calibration | third_party | time_s | (0, 1) | float64 | 0 |  |  |
| experiment-notes | notes | data | (0, 1) | |S500 | 0 |  |  |
| experiment-notes | notes | time_s | (0, 1) | float64 | 0 |  |  |
| eye-tracking-gaze | confidence | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | confidence | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | eye_center_3d | data | (435802, 3) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | eye_center_3d | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | normal_3d | data | (435802, 3) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | normal_3d | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | point_3d | data | (435802, 3) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | point_3d | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | position | data | (435802, 2) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | position | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | timestamp | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-gaze | timestamp | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | circle3d_center | data | (435802, 3) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | circle3d_center | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | circle3d_normal | data | (435802, 3) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | circle3d_normal | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | circle3d_radius | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | circle3d_radius | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | confidence | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | confidence | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | diameter | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | diameter | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | diameter3d | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | diameter3d | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | polar_phi | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | polar_phi | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | polar_theta | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | polar_theta | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | position | data | (435802, 2) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | position | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | projected_sphere_angle | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | projected_sphere_angle | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | projected_sphere_axes | data | (435802, 2) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | projected_sphere_axes | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | projected_sphere_center | data | (435802, 2) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | projected_sphere_center | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | sphere_center | data | (435802, 3) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | sphere_center | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | sphere_radius | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | sphere_radius | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | timestamp | data | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-pupil | timestamp | time_s | (435802, 1) | float64 | 435802 | 3811.2 | 114.35 |
| eye-tracking-time | pupilCore_time_s | data | (549310, 1) | float64 | 549310 | 3811.2 | 144.13 |
| eye-tracking-time | pupilCore_time_s | time_s | (549310, 1) | float64 | 549310 | 3811.2 | 144.13 |
| eye-tracking-video-eye | frame_timestamp | data | (435789, 1) | float64 | 435789 | 3823.2 | 113.98 |
| eye-tracking-video-eye | frame_timestamp | time_s | (435789, 1) | float64 | 435789 | 3823.2 | 113.98 |
| eye-tracking-video-world | frame_timestamp | data | (113495, 1) | float64 | 113495 | 3822.9 | 29.69 |
| eye-tracking-video-world | frame_timestamp | time_s | (113495, 1) | float64 | 113495 | 3822.9 | 29.69 |
| eye-tracking-video-worldGaze | frame_timestamp | data | (113495, 1) | float64 | 113495 | 3822.9 | 29.69 |
| eye-tracking-video-worldGaze | frame_timestamp | time_s | (113495, 1) | float64 | 113495 | 3822.9 | 29.69 |
| myo-left | acceleration_g | data | (162631, 3) | float64 | 162631 | 3811.1 | 42.67 |
| myo-left | acceleration_g | time_s | (162631, 1) | float64 | 162631 | 3811.1 | 42.67 |
| myo-left | angular_velocity_deg_s | data | (162631, 3) | float64 | 162631 | 3811.1 | 42.67 |
| myo-left | angular_velocity_deg_s | time_s | (162631, 1) | float64 | 162631 | 3811.1 | 42.67 |
| myo-left | battery | data | (38, 1) | int32 | 38 | 3811.0 | 0.01 |
| myo-left | battery | time_s | (38, 1) | float64 | 38 | 3811.0 | 0.01 |
| myo-left | emg | data | (624467, 8) | int32 | 624467 | 3811.1 | 163.86 |
| myo-left | emg | time_s | (624467, 1) | float64 | 624467 | 3811.1 | 163.86 |
| myo-left | emg | time_s_original | (624467, 1) | float64 | 624467 | 3811.1 | 163.86 |
| myo-left | gesture | data | (764, 1) | |S25 | 764 | 3774.0 | 0.2 |
| myo-left | gesture | time_s | (764, 1) | float64 | 764 | 3774.0 | 0.2 |
| myo-left | orientation_quaternion | data | (162631, 4) | float64 | 162631 | 3811.1 | 42.67 |
| myo-left | orientation_quaternion | time_s | (162631, 1) | float64 | 162631 | 3811.1 | 42.67 |
| myo-left | rssi | data | (160, 1) | int32 | 160 | 3811.0 | 0.04 |
| myo-left | rssi | time_s | (160, 1) | float64 | 160 | 3811.0 | 0.04 |
| myo-left | synced | data | (2, 1) | int32 | 2 | 0.0 |  |
| myo-left | synced | time_s | (2, 1) | float64 | 2 | 0.0 |  |
| myo-right | acceleration_g | data | (159626, 3) | float64 | 159626 | 3811.0 | 41.88 |
| myo-right | acceleration_g | time_s | (159626, 1) | float64 | 159626 | 3811.0 | 41.88 |
| myo-right | angular_velocity_deg_s | data | (159626, 3) | float64 | 159626 | 3811.0 | 41.88 |
| myo-right | angular_velocity_deg_s | time_s | (159626, 1) | float64 | 159626 | 3811.0 | 41.88 |
| myo-right | battery | data | (38, 1) | int32 | 38 | 3811.0 | 0.01 |
| myo-right | battery | time_s | (38, 1) | float64 | 38 | 3811.0 | 0.01 |
| myo-right | emg | data | (616471, 8) | int32 | 616471 | 3811.1 | 161.76 |
| myo-right | emg | time_s | (616471, 1) | float64 | 616471 | 3811.1 | 161.76 |
| myo-right | emg | time_s_original | (616471, 1) | float64 | 616471 | 3811.1 | 161.76 |
| myo-right | gesture | data | (1204, 1) | |S25 | 1204 | 3637.8 | 0.33 |
| myo-right | gesture | time_s | (1204, 1) | float64 | 1204 | 3637.8 | 0.33 |
| myo-right | orientation_quaternion | data | (159626, 4) | float64 | 159626 | 3811.0 | 41.88 |
| myo-right | orientation_quaternion | time_s | (159626, 1) | float64 | 159626 | 3811.0 | 41.88 |
| myo-right | rssi | data | (160, 1) | int32 | 160 | 3811.0 | 0.04 |
| myo-right | rssi | time_s | (160, 1) | float64 | 160 | 3811.0 | 0.04 |
| myo-right | synced | data | (2, 1) | int32 | 2 | 0.0 |  |
| myo-right | synced | time_s | (2, 1) | float64 | 2 | 0.0 |  |
| tactile-calibration-scale | accuracy_plusMinus_g | data | (2032, 1) | float32 | 2032 | 3763.3 | 0.54 |
| tactile-calibration-scale | accuracy_plusMinus_g | time_s | (2032, 1) | float64 | 2032 | 3763.3 | 0.54 |
| tactile-calibration-scale | raw_data | data | (2032, 6) | int32 | 2032 | 3763.3 | 0.54 |
| tactile-calibration-scale | raw_data | time_s | (2032, 1) | float64 | 2032 | 3763.3 | 0.54 |
| tactile-calibration-scale | weight_g | data | (2032, 1) | float32 | 2032 | 3763.3 | 0.54 |
| tactile-calibration-scale | weight_g | time_s | (2032, 1) | float64 | 2032 | 3763.3 | 0.54 |
| tactile-glove-left | tactile_data | data | (22615, 32, 32) | float32 | 22615 | 3810.8 | 5.93 |
| tactile-glove-left | tactile_data | time_s | (22615, 1) | float64 | 22615 | 3810.8 | 5.93 |
| tactile-glove-right | tactile_data | data | (22741, 32, 32) | float32 | 22741 | 3810.8 | 5.97 |
| tactile-glove-right | tactile_data | time_s | (22741, 1) | float64 | 22741 | 3810.8 | 5.97 |
| xsens-CoM | acceleration_cm_ss | data | (230046, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | acceleration_cm_ss | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | acceleration_cm_ss | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | acceleration_cm_ss | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | position_cm | data | (230046, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | position_cm | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | position_cm | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | position_cm | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | velocity_cm_s | data | (230046, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | velocity_cm_s | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | velocity_cm_s | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-CoM | velocity_cm_s | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_xzy_deg | data | (230046, 6, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_xzy_deg | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_xzy_deg | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_xzy_deg | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_zxy_deg | data | (230046, 6, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_zxy_deg | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_zxy_deg | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-ergonomic-joints | rotation_zxy_deg | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-foot-contacts | foot_contact_points | data | (230046, 4) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-foot-contacts | foot_contact_points | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-foot-contacts | foot_contact_points | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-foot-contacts | foot_contact_points | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | child | data | (230046, 28) | float32 | 230046 | 3834.0 | 60.0 |
| xsens-joints | child | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | child | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-joints | child | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | parent | data | (230046, 28) | float32 | 230046 | 3834.0 | 60.0 |
| xsens-joints | parent | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | parent | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-joints | parent | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_xzy_deg | data | (230046, 60, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_xzy_deg | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_xzy_deg | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_xzy_deg | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_zxy_deg | data | (230046, 60, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_zxy_deg | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_zxy_deg | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-joints | rotation_zxy_deg | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | acceleration_cm_ss | data | (230046, 23, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | acceleration_cm_ss | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | acceleration_cm_ss | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | acceleration_cm_ss | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_acceleration_deg_ss | data | (230046, 23, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_acceleration_deg_ss | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_acceleration_deg_ss | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_acceleration_deg_ss | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_velocity_deg_s | data | (230046, 23, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_velocity_deg_s | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_velocity_deg_s | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | angular_velocity_deg_s | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_euler_deg | data | (230046, 63, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_euler_deg | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_euler_deg | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_euler_deg | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_quaternion | data | (230046, 63, 4) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_quaternion | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_quaternion | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | orientation_quaternion | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | position_cm | data | (230046, 63, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | position_cm | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | position_cm | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | position_cm | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | velocity_cm_s | data | (230046, 23, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | velocity_cm_s | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-segments | velocity_cm_s | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-segments | velocity_cm_s | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | free_acceleration_cm_ss | data | (230046, 17, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | free_acceleration_cm_ss | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | free_acceleration_cm_ss | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | free_acceleration_cm_ss | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | magnetic_field | data | (230046, 17, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | magnetic_field | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | magnetic_field | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | magnetic_field | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_euler_deg | data | (230046, 17, 3) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_euler_deg | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_euler_deg | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_euler_deg | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_quaternion | data | (230046, 17, 4) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_quaternion | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_quaternion | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-sensors | orientation_quaternion | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-time | stream_receive_time_s | data | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-time | stream_receive_time_s | time_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
| xsens-time | stream_receive_time_s | xsens_sample_number | (230046, 1) | int32 | 230046 | 3834.0 | 60.0 |
| xsens-time | stream_receive_time_s | xsens_time_since_start_s | (230046, 1) | float64 | 230046 | 3834.0 | 60.0 |
