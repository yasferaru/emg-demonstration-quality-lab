from pathlib import Path
import hashlib
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/emg1_8ch_train_automatic_est.h5';assert hashlib.sha256(p.read_bytes()).hexdigest()=='5d5dd269f6d471122e532e61b0cb94d3fbc1bb0b0dd52dce13cf5f0c4f2fd9ba'
r=a.emg1_stereo_est(p,'OP-001_s003_01');assert all(v.shape==(256,21,3) for v in r['modalities'].values()) and len(r['metadata']['keypoint_names'])==21 and not r['metadata']['validated'];print('automatic training stereo estimates; valid rows',int(r['metadata']['validity_masks']['valid_est'].sum()))
