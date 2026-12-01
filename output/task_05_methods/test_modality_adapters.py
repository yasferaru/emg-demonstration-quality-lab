import pathlib,sys,tempfile,unittest,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent));import modality_adapters as m
class ModalityTests(unittest.TestCase):
 def test_forceband_modalities_and_masks(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'f.h5'
   with h5py.File(p,'w') as f:
    g=f.create_group('forceband/timeseries');g['emg']=np.zeros((4,8));g['imu']=np.zeros((4,10));g['force']=np.zeros((4,5));g['valid']=[1,0,1,1];g['imu_valid']=[0,1,1,1];g['timestamps']=np.arange(4.)
   a=m.forceband(p,'r','r',count=3,modalities=('emg','imu','force'));self.assertEqual(a['modalities']['force'].shape,(3,5));self.assertFalse(a['metadata']['validity_masks']['valid'][1]);self.assertFalse(a['metadata']['validity_masks']['imu_valid'][0])
 def test_supplement_predictions_not_truth(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.csv';p.write_text('trial_id,t_ns,role,thumb.ip_flex_deg\na,1,calibration,2.0\n');r=m.emg1_supplement(p,'a',count=1);self.assertFalse(r['metadata']['target_availability']['independent_target']);self.assertEqual(r['signal'].shape,(1,1))
   with self.assertRaises(ValueError):m.emg1_supplement(p,'other',count=1)
 def test_neuromotor_rejects_non_modality(self):
  with self.assertRaises(ValueError):m.neuromotor('not-needed','wrong','r','r')
if __name__=='__main__':unittest.main()

class McapPrefixTests(unittest.TestCase):
 def test_bounds_topic_and_message_metadata(self):
  from mcap.writer import Writer
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'sample.mcap'
   with p.open('wb') as f:
    w=Writer(f);w.start();s=w.register_schema('mudra.Sample','jsonschema',b'{}');c=w.register_channel('/mudra/wristband_left/emg','json',s);w.add_message(c,12,b'{"x":1}',13);w.finish()
   r=m.emg1_raw_mcap_prefix(p,'r','/mudra/wristband_left/emg',count=1)
   self.assertEqual(r['messages'][0]['log_time_ns'],12);self.assertEqual(r['messages'][0]['data'],b'{"x":1}')
   with self.assertRaises(ValueError):m.emg1_raw_mcap_prefix(p,'r','/other')
   with self.assertRaises(ValueError):m.emg1_raw_mcap_prefix(p,'r','/mudra/wristband_left/emg',max_file_bytes=1)

class PutemgVisualTests(unittest.TestCase):
 def test_depth_member_and_caps(self):
  import cv2,zipfile
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'d.zip';ok,buf=cv2.imencode('.png',np.array([[0,7]],np.uint8));self.assertTrue(ok)
   with zipfile.ZipFile(p,'w') as z:z.writestr('take/depth_00000001.png',buf.tobytes())
   r=m.putemg_depth(p,'take','1','take/depth_00000001.png');np.testing.assert_array_equal(r['signal'],[[0,7]]);self.assertIsNone(r['metadata']['validity_masks']['depth'])
   with self.assertRaises(ValueError):m.putemg_depth(p,'take','1','take/depth_00000001.png',max_member_bytes=1)
 def test_video_frame_limit(self):
  with self.assertRaises(ValueError):m.putemg_video('unused','r','1',count=17)

class MudraTests(unittest.TestCase):
 def test_clock_and_values_preserved(self):
  msg={'schema_name':'mudra.Sample','message_encoding':'json','topic':'/mudra/wristband_left/emg','data':b'{"v":[1,2,3],"t_host_ns":12,"t_mono_ns":9,"t_dev":4,"pkg_seq":2}'}
  r=m.emg1_raw_mudra_sample(msg);self.assertEqual(r['signal'].tolist(),[1,2,3]);self.assertEqual(r['metadata']['timestamps']['t_dev'],4)
  msg['schema_name']='other'
  with self.assertRaises(ValueError):m.emg1_raw_mudra_sample(msg)

class ForcebandTrialTests(unittest.TestCase):
 def test_trial_schema_and_recording_identity(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'f.h5'
   with h5py.File(p,'w') as f:
    f.attrs['recording']='r';ds=f.create_dataset('forceband/trials',data=[[0,1,0.1,1.2]]);ds.attrs['columns']='task_index,trial_in_task,start_s,end_s'
   r=m.forceband_trials(p,'r',count=1);self.assertEqual(r['signal'].shape,(1,4));self.assertEqual(r['metadata']['columns'][2],'start_s')
   with self.assertRaises(ValueError):m.forceband_trials(p,'wrong')

class NeuromotorEventsTests(unittest.TestCase):
 def test_hash_and_source_task_checked_before_unpickling(self):
  import h5py,hashlib
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.h5'
   with h5py.File(p,'w') as f:
    ds=f.create_dataset('data',data=[1]);ds.attrs['task']='wrist';g=f.create_group('stages');g['axis1']=[1]
   with self.assertRaises(ValueError):m.neuromotor_events(p,'wrist','stages','0'*64)
   sha=hashlib.sha256(p.read_bytes()).hexdigest()
   with self.assertRaises(ValueError):m.neuromotor_events(p,'handwriting','stages',sha)

class ReachModalTests(unittest.TestCase):
 def test_channel_alignment_and_missing_values(self):
  import json
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'d.csv').write_text('0,2,nan\n1,3,4\n');(p/'c.tsv').write_text('name\ttype\tunits\tsampling_frequency\na\tJNTANG\tDEG\t100\nb\tJNTANG\tDEG\t100\n');(p/'m.json').write_text(json.dumps({'SamplingFrequency':100,'TaskName':'Cyl'}))
   r=m.reach_modal_csv(p/'d.csv',p/'c.tsv',p/'m.json','r','sub-01',count=2);self.assertEqual(r['signal'].shape,(2,2));self.assertFalse(r['metadata']['validity_masks']['finite'][0,1]);self.assertEqual(r['metadata']['units'],['DEG','DEG'])
   (p/'m.json').write_text(json.dumps({'SamplingFrequency':200}))
   with self.assertRaises(ValueError):m.reach_modal_csv(p/'d.csv',p/'c.tsv',p/'m.json','r','sub-01',count=2)

class PutemgLabelTests(unittest.TestCase):
 def test_label_provenance_and_invalid_code(self):
  import h5py,pickle
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.h5';dtype=np.dtype([('index','f8'),('values_block_3','f8',(4,))]);x=np.zeros(2,dtype=dtype);x['values_block_3'][:,2]=[-1,3]
   with h5py.File(p,'w') as f:
    ds=f.create_dataset('data/table',data=x);ds.attrs['values_block_3_kind']=np.bytes_(pickle.dumps(['TRAJ_1','TRAJ_GT_NO_FILTER','TRAJ_GT','VIDEO_STAMP'],protocol=2))
   r=m.putemg_gesture_labels(p,'r','03',count=2);self.assertEqual(r['metadata']['validity_masks']['processed_label_usable'].tolist(),[False,True]);self.assertFalse(r['metadata']['target_availability']['independent_ground_truth'])

class PutemgForceTests(unittest.TestCase):
 def test_fields_selected_by_names_not_mixed_emg(self):
  import h5py,pickle
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'f.h5';dtype=np.dtype([('index','f8'),('values_block_3','f8',(3,))]);x=np.zeros(1,dtype=dtype);x['values_block_3'][0]=[42,3,5]
   with h5py.File(p,'w') as f:
    ds=f.create_dataset('data/table',data=x);ds.attrs['values_block_3_kind']=np.bytes_(pickle.dumps(['EMG_1','FORCE_1','TRAJ_1'],protocol=2))
   r=m.putemg_force_fields(p,'r','03',count=1);self.assertEqual(set(r['modalities']),{'FORCE_1','TRAJ_1'});self.assertEqual(r['modalities']['FORCE_1'][0],3)

class NinaproForceTests(unittest.TestCase):
 def test_forcecal_and_missing_variable(self):
  import zipfile,io
  from scipy.io import savemat
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'s.zip';buf=io.BytesIO();savemat(buf,{'subject':[[1]],'exercise':[[3]],'forcecal':np.ones((2,6)),'force':np.ones((3,6))})
   with zipfile.ZipFile(p,'w') as z:z.writestr('S1_E3.mat',buf.getvalue())
   r=m.ninapro_db2_forcecal(p,'S1_E3.mat');self.assertEqual(r['signal'].shape,(2,6));self.assertEqual(r['metadata']['exercise'],3)
   with self.assertRaises(ValueError):m.ninapro(p,'ninapro_db2','S1_E3.mat','glove',count=1)
   with self.assertRaises(ValueError):m.ninapro_db2_forcecal(p,'S1_E3.mat',max_member_bytes=1)

class Emg1MocapTests(unittest.TestCase):
 def test_marker_missing_and_finite_masks(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'m.h5'
   with h5py.File(p,'w') as f:
    g=f.create_group('markers');x=np.zeros((2,2,3));x[0,1,0]=np.nan;g['observed']=x;g['t_ns']=[1,2];g['missing']=[[0,0],[0,1]];g['labels']=[b'a',b'b']
   r=m.emg1(p,'8ch-mocap/full','r','r',modality='markers',count=2)
   self.assertEqual(r['metadata']['validity_masks']['markers'].tolist(),[[True,False],[True,False]]);self.assertEqual(r['metadata']['units'],'metres');self.assertEqual(r['metadata']['channel_metadata']['names'],['a','b'])
 def test_reject_unknown_proximity_finger(self):
  with self.assertRaises(ValueError):m.emg1_proximity('missing','r','thumb')

class Emg1EgoAuxTests(unittest.TestCase):
 def test_aux_clock_and_mask(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'a.h5'
   with h5py.File(p,'w') as f:
    g=f.create_group('imu_head');g['v']=[[1.,float('nan'),3,4,5,6]];g['t_ns']=[123]
   r=m.emg1_ego_aux(p,'r','imu_head',count=1);self.assertEqual(r['metadata']['timestamps']['values'][0],123);self.assertFalse(r['metadata']['validity_masks']['finite'][0,1])
   with self.assertRaises(ValueError):m.emg1_ego_aux(p,'r','unknown')

class ForcebandVideoTests(unittest.TestCase):
 def test_recording_identity_and_count(self):
  import json
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'meta.json';p.write_text(json.dumps({'recording':'r','videos':[]}))
   with self.assertRaises(ValueError):m.forceband_video('x','x',p,'other')
   with self.assertRaises(ValueError):m.forceband_video('x','x',p,'r',count=17)

class HyserLabelTests(unittest.TestCase):
 def test_one_based_mapping_and_bounds(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.txt';p.write_text('4, 7,9\n');self.assertEqual(m.hyser_pr_label(p,'dynamic',2)['label'],7)
   with self.assertRaises(ValueError):m.hyser_pr_label(p,'dynamic',0)
   with self.assertRaises(ValueError):m.hyser_pr_label(p,'dynamic',4)
   p.write_text('1,broken');
   with self.assertRaises(ValueError):m.hyser_pr_label(p,'dynamic',1)

class GrabmyoIdentityTests(unittest.TestCase):
 def test_identity_validation_precedes_wfdb_read(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'trial';p.with_suffix('.hea.original').write_text('wrong_name 32 2048 10240\n')
   with self.assertRaises(ValueError):m.grabmyo(p,'session1_participant1_gesture10_trial1','unused')
   with self.assertRaises(ValueError):m.grabmyo(p,'session9_participant1_gesture10_trial1','unused')

class HyserIdentityTests(unittest.TestCase):
 def test_reject_invalid_path_and_header(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x';p.with_suffix('.hea.original').write_text('other 256 2048 100\n')
   with self.assertRaises(ValueError):m.hyser_record(p,'1dof_dataset/subject01_session1/1dof_raw_finger1_sample1.dat')
   with self.assertRaises(ValueError):m.hyser_record(p,'pr_dataset/subject01_session1/dynamic_force_sample1.dat')

class Emg1EstimateTests(unittest.TestCase):
 def test_vendor_is_unverified_and_clock_not_aligned(self):
  import json
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'v.json';p.write_text(json.dumps({'data':{'start_ts':100,'segments':[{'title':'x','start_ts':100,'end_ts':200}]},'human_ground_truth':False}))
   r=m.emg1_vendor_segments(p,'r');self.assertFalse(r['metadata']['human_ground_truth']);self.assertEqual(r['metadata']['clip_start_vendor_ms'],100)
   with self.assertRaises(ValueError):m.emg1_vendor_segments(p,'r',max_segments=0)
 def test_invalid_clock_stream_rejected(self):
  with self.assertRaises(ValueError):m.emg1_ego_clock_est('unused','r','other','emg')

class Emg1Mcap8Tests(unittest.TestCase):
 def test_topic_and_size_guard(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'p';p.write_bytes(b'bad')
   with self.assertRaises(ValueError):m.emg1_8ch_mcap_prefix(p,'r','/unknown')
   with self.assertRaises(ValueError):m.emg1_8ch_mcap_prefix(p,'r','/video',max_file_bytes=1)

class StereoEstimateTests(unittest.TestCase):
 def test_take_identity_checked(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.h5'
   with h5py.File(p,'w') as f:f.attrs['take_id']='correct'
   with self.assertRaises(ValueError):m.emg1_stereo_est(p,'wrong')

class Emg1IndexedChunkTests(unittest.TestCase):
 def test_guards_before_reading_chunk(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x';p.write_bytes(b'abc')
   with self.assertRaises(ValueError):m.emg1_ego_indexed_chunk(p,p,'/bad')
   with self.assertRaises(ValueError):m.emg1_ego_indexed_chunk(p,p,'/mudra/wristband_left/emg',max_compressed_bytes=1)
 def test_depth_rejects_wrong_schema(self):
  with self.assertRaises(ValueError):m.emg1_decode_depth_message({'schema_name':'bad','message_encoding':'cdr'})

class Emg1RosPayloadTests(unittest.TestCase):
 def test_host_clock_semantics_and_wrong_schema(self):
  msg={'schema_name':'mudra.HostClock','message_encoding':'json','topic':'/mudra/wristband_left/host_clock','log_time_ns':20,'data':b'{"t_host_ns":10,"t_mono_ns":5,"streams":{"emg":{"dev_clock_hz_est":1000}}}'}
  r=m.emg1_decode_host_clock(msg);self.assertEqual(r['message']['t_mono_ns'],5)
  with self.assertRaises(ValueError):m.emg1_decode_ros2_message(msg)
  msg['data']=b'{}'
  with self.assertRaises(ValueError):m.emg1_decode_host_clock(msg)

class NinaproExerciseIdentityTests(unittest.TestCase):
 def test_filename_and_internal_exercise_remain_distinct(self):
  import zipfile,io
  from scipy.io import savemat
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'s.zip';buf=io.BytesIO();savemat(buf,{'subject':[[1]],'exercise':[[3]],'emg':np.ones((3,16))})
   with zipfile.ZipFile(p,'w') as z:z.writestr('S1_E1_A1.mat',buf.getvalue())
   r=m.ninapro(p,'ninapro_db5','S1_E1_A1.mat','emg',count=2);self.assertEqual(r['metadata']['exercise_identity']['internal_exercise'],3);self.assertTrue(r['metadata']['exercise_identity']['mismatch'])

class PutemgIdentityTests(unittest.TestCase):
 def test_requires_source_identity_fields(self):
  import h5py
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.h5'
   with h5py.File(p,'w') as f:f.create_dataset('data/table',data=np.zeros(1,dtype=[('index','f8')]))
   with self.assertRaises(ValueError):m.putemg_identity(p,'03',count=1)

class Emg2QwertyTests(unittest.TestCase):
 def test_bilateral_and_separate_event_semantics(self):
  import h5py,json
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'q.h5';dtype=[('time','f8'),('emg_left','f4',(16,)),('emg_right','f4',(16,))];x=np.zeros(3,dtype=dtype);x['emg_right'][1,0]=np.nan
   with h5py.File(p,'w') as f:
    g=f.create_group('emg2qwerty');g.attrs['session_name']='r';g.attrs['daq_sample_rate']='2000';g.attrs['prompts']=json.dumps([{'start':1,'end':2,'payload':'x'}]);g.create_dataset('timeseries',data=x)
   r=m.emg2qwerty(p,'r',count=3);self.assertEqual(r['modalities']['emg_left'].shape,(3,16));self.assertFalse(r['metadata']['validity_masks']['emg_right'][1,0]);e=m.emg2qwerty_events(p,'r','prompts',count=1);self.assertIn('not proof',e['metadata']['semantics'])
   with self.assertRaises(ValueError):m.emg2qwerty(p,'wrong')
   with self.assertRaises(ValueError):m.emg2qwerty_events(p,'r','other')

class NinaproDocumentedTests(unittest.TestCase):
 def test_db8_contralateral_and_role_guard(self):
  from scipy.io import savemat
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.mat';savemat(p,{'subject':[[1]],'exercise':[[1]],'glove':np.zeros((3,18))})
   r=m.ninapro_documented_mat(p,'ninapro_db8','glove','train',count=2);self.assertEqual(r['signal'].shape,(2,18));self.assertIn('contralateral',r['metadata']['semantics'])
   with self.assertRaises(ValueError):m.ninapro_documented_mat(p,'ninapro_db8','glove','test')
   with self.assertRaises(ValueError):m.ninapro_documented_mat(p,'ninapro_db8','glove','train',max_elements=2)
