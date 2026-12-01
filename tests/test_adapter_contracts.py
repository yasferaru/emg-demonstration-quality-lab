import tempfile,unittest
from pathlib import Path
import h5py,numpy as np
from emgqlab.data import dataset_adapters as a
from emgqlab.data import modality_adapters as m

class ForcebandMetadataTests(unittest.TestCase):
 def test_availability_is_not_clean_signal_ground_truth(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'trial.h5'
   with h5py.File(p,'w') as f:
    f.attrs['sample_rate_hz']=1000.;g=f.create_group('forceband/timeseries');g['emg']=np.ones((3,8));g['force']=np.ones((3,5));g['timestamps']=[0.,.001,.002];g['valid']=[True,False,True]
   r=a.read_forceband(p,'r','r',count=3);self.assertEqual(r['metadata']['sampling_rate_hz'],1000);self.assertEqual(r['metadata']['duration_seconds'],.003);self.assertIn('joint EMG/force availability',r['metadata']['validity_semantics']);self.assertIn('seconds',r['metadata']['timestamps']['units']);np.testing.assert_array_equal(r['metadata']['validity_masks']['emg'],[True,False,True])
   v=m.forceband(p,'r','r',count=3,modalities=('emg','force'));self.assertIn('joint EMG/force availability',v['metadata']['validity_semantics'])

class SourceQualityTests(unittest.TestCase):
 def test_source_flags_preserved_as_estimates_and_identity_checked(self):
  import json
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'quality.h5'
   with h5py.File(p,'w') as f:
    f['source/take/manifest.json']=json.dumps({'subject_id':'OP-001','session_id':'s003','trial_id':'01'})
    f['derived/qc_est']=json.dumps({'channels':[{'rail':1,'failure':True}]})
    f['derived/timing_est/emg']=json.dumps({'nominal_hz':2000})
   r=m.emg1_source_quality(p,'8ch-mocap/full','OP-001/s003/01')
   self.assertTrue(r['metadata']['quality']['channels'][0]['failure']);self.assertIn('not independent',r['metadata']['semantics']);self.assertFalse(r['metadata']['validated'])
   with self.assertRaises(ValueError):m.emg1_source_quality(p,'8ch-mocap/full','wrong')
 def test_three_channel_quality_windows_are_bounded(self):
  import json
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'quality.h5'
   with h5py.File(p,'w') as f:
    for key in ('qc','tier','segments'):f[key]=json.dumps({'bands':{}})
    f['quality_windows/left_rail']=np.arange(15).reshape(5,3);f['quality_windows/w0_ns']=100
   r=m.emg1_source_quality(p,'3ch-ego/extracted','caller',start=1,count=2);np.testing.assert_array_equal(r['quality_windows']['left_rail'],[[3,4,5],[6,7,8]]);self.assertIsNone(r['metadata']['validity_masks']);self.assertEqual(r['metadata']['window_anchor_ns'],100)

class MetadataContractTests(unittest.TestCase):
 def test_uniform_fields_are_explicit_without_inventing_values(self):
  from emgqlab.data import adapter_contract
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'trials.h5'
   with h5py.File(p,'w') as f:
    ds=f.create_dataset('forceband/trials',data=np.array([[1.,2.,3.,4.]]));ds.attrs['columns']='task_index,trial_in_task,start_s,end_s'
   result=m.forceband_trials(p,'recording',count=1);meta=result['metadata']
   self.assertTrue(set(adapter_contract.CONTRACT_FIELDS).issubset(meta));self.assertEqual(meta['dataset'],'forceband');self.assertEqual(meta['recording'],'recording');self.assertIsNone(meta['parent_recording']);self.assertIsNone(meta['gains']);self.assertEqual(meta['provenance']['input_paths']['path'],str(p));self.assertEqual(result['signal'].shape,(1,4))
 def test_all_public_source_adapters_have_uniform_contract(self):
  import ast
  tree=ast.parse(Path(m.__file__).read_text());public={n.name for n in tree.body if isinstance(n,ast.FunctionDef) and not n.name.startswith('_')};self.assertEqual(public,set(m._ADAPTER_DATASETS))
