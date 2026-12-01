import unittest,sys,pathlib,csv,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from split_validation import validate
from data_requirements import HAS_RESERVE_MANIFEST, NEEDS_RESERVE
P=pathlib.Path(__file__).resolve().parent; ROOT=P.parents[1]
def row(split='train',participant='p1',session='s1',parent='r1',derivative='d1'):
 return dict(dataset='A',split=split,participant=participant,session=session,parent_recording=parent,derivative=derivative)
class SplitTests(unittest.TestCase):
 def test_disjoint(self): self.assertTrue(validate([row(),row('test','p2','s2','r2','d2')])['valid'])
 def test_participant(self): self.assertFalse(validate([row(),row('test','p1','s2','r2','d2')])['valid'])
 def test_session(self): self.assertFalse(validate([row(),row('test','p1','s1','r2','d2')],False)['valid'])
 def test_parent(self): self.assertFalse(validate([row(),row('test','p2','s2','r1','d2')])['valid'])
 def test_derivative(self): self.assertFalse(validate([row(),row('test','p2','s2','r2','d1')])['valid'])
 def test_missing_fails_closed(self): self.assertFalse(validate([row(derivative='')])['valid'])
 def test_dataset_namespace(self):
  b=row('test');b['dataset']='B';self.assertTrue(validate([row(),b])['valid'])
 def test_eligibility_cross_product(self):
  m=list(csv.DictReader((P/'Method_Eligibility_Matrix.csv').read_text().splitlines())); d=list(csv.DictReader((ROOT/'output/emg_research/EMG_Dataset_Register.csv').read_text().splitlines()));s=list(csv.DictReader((ROOT/'output/acquisition/current_scope.csv').read_text().splitlines()));self.assertEqual(len({x['dataset_id'] for x in m}),16);self.assertEqual(len(m),len(s)*13);self.assertEqual(len({(x['dataset_id'],x['branch'],x['method']) for x in m}),len(m));self.assertTrue(all(all(v.strip() for v in r.values()) for r in m));self.assertEqual({x['dataset_id'] for x in m},{x['id'] for x in d})
 @unittest.skipUnless(HAS_RESERVE_MANIFEST, NEEDS_RESERVE)
 def test_reserve_forbids_tuning(self):
  r=json.loads((P/'Future_Evaluation_Reserve_Manifest.json').read_text());self.assertTrue(r['no_test_selection']);self.assertTrue(all(x['eligible_now'] is False for x in r['reserved_candidates']))
if __name__=='__main__': unittest.main()
