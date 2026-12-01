"""Check source identity, angle ordering and source IK failure mask on train data."""
from pathlib import Path
import numpy as np
import dataset_adapters as a
p=Path(__file__).parent/'reader_samples/emg2pose.hdf5';r=a.read_emg2pose(p,'recording-14_right','recording-14_right',count=256,include_target=True)
m=r['metadata'];assert m['source_attributes']['split']=='train' and m['source_attributes']['user']=='4c4bfe28ea' and m['source_attributes']['side']=='right'
assert m['sampling_rate_hz']==2000 and r['target'].shape==(256,20) and len(m['channel_metadata']['joint_names'])==20
np.testing.assert_array_equal(m['validity_masks']['no_ik_failure_source'],~np.all(np.isclose(r['target'],0),axis=-1))
print('train:',m['source_attributes']['session'],'IK nonfailure count:',int(m['validity_masks']['no_ik_failure_source'].sum()),'finite target cells:',int(m['validity_masks']['joint_angles_finite'].sum()),'time:',m['timestamps']['values'][0])
