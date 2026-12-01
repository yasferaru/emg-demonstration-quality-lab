import sys,unittest,tempfile,pathlib,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import dataset_adapters as a
from signal_methods import interpret
class AdapterTests(unittest.TestCase):
 def test_npy_bounded(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'a.npy';np.save(p,np.arange(10));np.testing.assert_array_equal(a.read_numpy(p,None,2,3),[2,3,4])
 def test_npz_rejected(self):
  with self.assertRaises(ValueError): a.read_numpy('foo.npz',None)
 def test_bounds(self):
  for start,count in [(-1,1),(0,0),(0,100001)]:
   with self.assertRaises(ValueError):a.bounds(start,count)
 def test_mat(self):
  from scipy.io import savemat
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'a.mat';savemat(p,{'emg':np.arange(12).reshape(6,2)});self.assertEqual(a.read_mat(p,'emg',1,2).shape,(2,2))
 def test_hdf5(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'a.h5'
   with h5py.File(p,'w') as f:f['data']=np.arange(12).reshape(6,2)
   self.assertEqual(a.read_hdf5(p,'data',1,2).shape,(2,2))
 def test_endpoint_does_not_verify_saturation(self):
  x=interpret([-32767,0,32767],-32767,32767);self.assertIsNone(x['verified_acquisition_saturation']);self.assertIsNone(x['suspected_acquisition_saturation']);self.assertTrue(x['unknown_acquisition_mechanism'])
 def test_separate_indicators(self):
  x=interpret([0,1],0,1,verified_saturation=True,amplitude_anomaly=False,distribution_shift=True);self.assertTrue(x['verified_acquisition_saturation']);self.assertIsNone(x['suspected_acquisition_saturation']);self.assertFalse(x['statistical_amplitude_anomaly']);self.assertTrue(x['distribution_shift'])
if __name__=='__main__':unittest.main()

class DatasetSpecificTests(unittest.TestCase):
 def test_neuromotor_wrist_masks_and_target(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'w.h5';t=np.zeros(5,dtype=[('emg','f4',(16,)),('time','f8'),('wrist_angles','f8',(2,))]);t['emg'][1,0]=np.nan
   with h5py.File(p,'w') as f:f['data']=t
   x=a.read_neuromotor(p,'wrist','r','parent','p','s',count=3,include_target=True);self.assertEqual(x['signal'].shape,(3,16));self.assertFalse(x['metadata']['validity_masks']['emg'][1,0]);self.assertEqual(x['target'].shape,(3,2))
 def test_emg1_stored_mask(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'emg.h5'
   with h5py.File(p,'w') as f:f['emg/data']=np.ones((3,8));f['emg/finite']=np.zeros((3,8),bool);f['emg/t_ns']=np.arange(3)
   x=a.read_emg1(p,'8ch-mocap/full','r','parent',count=2);self.assertEqual(x['signal'].shape,(2,8));self.assertFalse(x['metadata']['validity_masks']['emg'].any())
 def test_unknown_neuromotor_branch(self):
  with self.assertRaises(ValueError): a.read_neuromotor('x','invalid','r','p')

class Emg2PoseMaskTests(unittest.TestCase):
 def test_source_ik_mask_and_identity(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'pose.h5';dtype=np.dtype([('time','f8'),('emg','f4',(16,)),('joint_angles','f4',(20,))]);rows=np.zeros(3,dtype=dtype);rows['joint_angles'][1,0]=0.2;rows['joint_angles'][2,0]=np.nan
   with h5py.File(p,'w') as f:
    g=f.create_group('emg2pose');g.attrs['user']='u';g.attrs['sample_rate']=2000.;g.create_dataset('timeseries',data=rows)
   r=a.read_emg2pose(p,'r','r',participant='u',count=3,include_target=True)
   self.assertEqual(r['metadata']['validity_masks']['no_ik_failure_source'].tolist(),[False,True,True]);self.assertFalse(r['metadata']['validity_masks']['joint_angles_finite'][2,0])
   with self.assertRaises(ValueError):a.read_emg2pose(p,'r','r',participant='wrong',count=1)
   self.assertIsNone(a.read_emg2pose(p,'r','r',count=1)['target'])
