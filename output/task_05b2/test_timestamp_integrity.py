import unittest
import numpy as np
from timestamp_integrity import analyze_timestamps,compare_clocks

class TimestampTests(unittest.TestCase):
 def test_monotonic_and_large_integer_epoch(self):
  t=np.array([1_790_000_000_000_000_000+i*500_000 for i in range(8)],dtype=np.int64);original=t.copy()
  r=analyze_timestamps(t,unit='ns',nominal_rate_hz=2000);self.assertTrue(r['strictly_increasing']);self.assertEqual(r['integer_step_gcd_native'],500000);self.assertEqual(r['effective_rate_hz_endpoint'],2000);np.testing.assert_array_equal(t,original)
 def test_quantization(self):
  r=analyze_timestamps(np.array([0,1,1,2,2,3]),unit='ms');self.assertFalse(r['strictly_increasing']);self.assertTrue(r['non_decreasing']);self.assertEqual(r['zero_steps'],2);self.assertEqual(r['integer_step_gcd_native'],1)
 def test_packet_repeats_are_not_rejected(self):
  r=analyze_timestamps([0,0,0,3,3,3],unit='ms',packet_ids=[1,1,1,2,2,2]);self.assertTrue(r['non_decreasing']);self.assertEqual(r['packet']['zero_steps_within_packet'],4);self.assertEqual(r['packet']['packet_run_length_quantiles']['0.5'],3)
 def test_missing_sample_gap(self):
  r=analyze_timestamps([0,1,2,7,8],unit='ms',nominal_rate_hz=1000);self.assertEqual(r['gap_count'],1);self.assertEqual(r['gap_step_indices'],[2])
 def test_clock_reset(self):
  r=analyze_timestamps([0.,.1,.2,-2.,-1.9],unit='s',nominal_rate_hz=10);self.assertEqual(r['negative_step_indices'],[2]);self.assertEqual(r['reset_suspicion_count'],1);self.assertIsNone(r['effective_rate_hz_endpoint'])
 def test_small_reversal_is_not_automatically_reset(self):
  r=analyze_timestamps([0.,.1,.09,.2],unit='s',nominal_rate_hz=10);self.assertEqual(r['negative_steps'],1);self.assertEqual(r['reset_suspicion_count'],0);self.assertFalse(r['non_decreasing'])
 def test_different_rates_nearest_and_unknown_domain(self):
  a=np.arange(0,1000,10,dtype=np.int64);b=np.arange(0,1000,40,dtype=np.int64)
  r=compare_clocks(a,b,unit='ms',mode='nearest',shared_clock=True);self.assertAlmostEqual(r['max_absolute_offset_seconds'],.03);self.assertFalse(compare_clocks(a,b,unit='ms')['available']);self.assertFalse(compare_clocks(a[::-1],b,unit='ms',mode='nearest',shared_clock=True)['available'])
 def test_unknown_unit_and_nonfinite(self):
  r=analyze_timestamps([0,1,2]);self.assertIsNone(r['effective_rate_hz_endpoint']);self.assertEqual(r['clock_domain'],'unknown');self.assertFalse(compare_clocks([0],[0],shared_clock=True)['available'])
  with self.assertRaises(ValueError):analyze_timestamps([0,float('nan')],unit='s')
 def test_paired_epoch_difference_and_size(self):
  a=np.array([1790000000000000000,1790000000000000100],dtype=np.int64);b=a+10
  self.assertAlmostEqual(compare_clocks(a,b,unit='ns',shared_clock=True)['median_offset_seconds'],1e-8)
  with self.assertRaises(ValueError):compare_clocks(a,b[:1],unit='ns',shared_clock=True)


class EdgeCases(unittest.TestCase):
 def test_too_few_values_and_mixed_precision(self):
  self.assertIsNone(analyze_timestamps([5],unit='ns')['non_decreasing'])
  self.assertFalse(compare_clocks(np.array([5],dtype='i8'),np.array([5.],dtype='f8'),unit='ns',shared_clock=True)['available'])
 def test_neuromotor_adapter_metadata_and_no_mutation(self):
  import tempfile,h5py,sys
  from pathlib import Path
  sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'task_05_methods'))
  import dataset_adapters as a
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.h5';data=np.zeros(3,dtype=[('time','f8'),('emg','f4',(16,))]);data['time']=[1,1,2]
   with h5py.File(p,'w') as f:f['data']=data
   out=a.read_neuromotor(p,'wrist','r','r',count=3);self.assertEqual(out['metadata']['sampling_rate_hz'],2000.0);self.assertIn('Unix',out['metadata']['timestamps']['units']);np.testing.assert_array_equal(out['metadata']['timestamps']['values'],[1,1,2])
 def test_emg1_adapter_keeps_native_packet_metadata(self):
  import tempfile,h5py,sys
  from pathlib import Path
  sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'task_05_methods'))
  import dataset_adapters as a
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'example.h5'
   with h5py.File(p,'w') as f:
    g=f.create_group('bands/left/emg');g['v']=np.zeros((3,3),dtype='f4');g['t_host_ns']=np.array([4,3,5]);g['t_dev']=np.array([1,2,3]);g['pkg_seq']=np.array([4,4,5]);g['i']=np.array([0,1,0]);g.attrs['timestamp_kind']='estimated device-to-host'
   out=a.read_emg1(p,'3ch-ego/extracted','r','r',count=3);np.testing.assert_array_equal(out['metadata']['timestamps']['values'],[4,3,5]);np.testing.assert_array_equal(out['metadata']['clock_context']['packet_sequence'],[4,4,5]);self.assertIn('estimated',out['metadata']['clock_context']['timestamp_kind_attribute'])

if __name__=='__main__':unittest.main()
