import unittest
import numpy as np
from emgqlab.data.signal_methods import interpret,physical,integrity,features,spectrum
class SignalTests(unittest.TestCase):
 def test_endpoint_is_not_saturation(self):
  a=interpret(np.array([-32767,0,32767]),-32767,32767); self.assertAlmostEqual(a['digital_endpoint_occupancy'],2/3);self.assertIsNone(a['suspected_acquisition_saturation']);self.assertTrue(a['unknown_acquisition_mechanism'])
 def test_independent_saturation_evidence(self): self.assertTrue(interpret([1,2],0,2,True)['suspected_acquisition_saturation'])
 def test_wfdb_conversion(self): np.testing.assert_allclose(physical([5,9],2,5),[0,2])
 def test_flat_and_duplicate(self): self.assertEqual(integrity(np.ones((10,2)),100)['duplicate_pairs'],[(1,0)])
 def test_features(self):
  a=features(np.array([[-1.],[1.],[-1.],[1.]]),100); self.assertEqual(a['zero_crossings'][0],3); self.assertEqual(a['rms'][0],1)
 def test_nyquist(self):
  with self.assertRaises(ValueError): spectrum(np.ones(200),100,(20,70))
if __name__=='__main__': unittest.main()
