import tempfile,unittest
from pathlib import Path
import numpy as np
from scipy.io import savemat
from emgqlab.data import modality_adapters as a

class TestDB6(unittest.TestCase):
 def test_repetition_object_and_recording_metadata(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.mat'
   savemat(p,{'repetition_object':np.arange(4,dtype=np.int8).reshape(-1,1),'subj':[[1]],'daytesting':[[1]],'time':[[2]]})
   out=a.ninapro_documented_mat(p,'ninapro_db6','repetition_object','train',start=1,count=2)
   self.assertEqual(out['signal'][:,0].tolist(),[1,2]);self.assertEqual(out['metadata']['source_identifiers']['time'],[[2]])
   self.assertEqual(out['metadata']['channel_metadata']['orientation'],'samples by channels');self.assertTrue(out['metadata']['validity_masks']['finite'].all())
   with self.assertRaises(ValueError):a.ninapro_documented_mat(p,'ninapro_db6','repetition_object','test')
   with self.assertRaises(ValueError):a.ninapro_documented_mat(p,'ninapro_db6','repetition_object','train',max_elements=2)

class TestDB7(unittest.TestCase):
 def test_glove_semantics_and_identity(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.mat';savemat(p,{'glove':np.ones((3,18),dtype=np.float32),'subject':[[1]],'exercise':[[1]]})
   r=a.ninapro_documented_mat(p,'ninapro_db7','glove','train',count=2)
   self.assertEqual(r['signal'].shape,(2,18));self.assertIn('uncalibrated',r['metadata']['semantics']);self.assertEqual(r['metadata']['source_identifiers']['subject'],[[1]])

class TestDB8(unittest.TestCase):
 def test_acquisition_three_is_reserved(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'S1_E1_A3.mat';savemat(p,{'emg':np.ones((2,16))})
   with self.assertRaisesRegex(ValueError,'reserved'):a.ninapro_documented_mat(p,'ninapro_db8','emg','train')
 def test_documented_timing_labels(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'S1_E1_A1.mat';savemat(p,{'stimulus':np.array([[0],[1]]),'subject':[[1]],'exercise':[[1]]})
   out=a.ninapro_documented_mat(p,'ninapro_db8','stimulus','train',count=2)
   self.assertIn('timing',out['metadata']['semantics']);self.assertEqual(out['signal'].shape,(2,1))
