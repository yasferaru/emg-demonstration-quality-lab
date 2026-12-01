from pathlib import Path
import json,hashlib,subprocess,tempfile
from mcap.records import Schema
from mcap_protobuf.decoder import DecoderFactory
import modality_adapters as a
P=Path(__file__).parent/'reader_samples/more';H=P/'emg1_train_raw_prefix.mcap.part';records=json.loads((P/'emg1_ego_chunk_manifest.json').read_text());topics={'left_imu':'/mudra/wristband_left/imu_h','right_emg':'/mudra/wristband_right/emg','left_emg':'/mudra/wristband_left/emg','left_ppg':'/mudra/wristband_left/ppg','right_imu':'/mudra/wristband_right/imu_h','right_ppg':'/mudra/wristband_right/ppg','wrist_left_video':'/wrist_left/image_compressed','wrist_right_video':'/wrist_right/image_compressed','head_right_video':'/ego/zed_head/right/image_compressed','head_depth':'/ego/zed_head/depth/image_compressed','head_left_info':'/ego/zed_head/left/camera_info','head_right_info':'/ego/zed_head/right/camera_info','head_depth_info':'/ego/zed_head/depth/camera_info','tf_static':'/tf_static','odom':'/ego/zed_head/odom','tf':'/tf','head_imu':'/imu/head','wrist_right_info':'/wrist_right/image/camera_info','wrist_right_camera_imu':'/imu/wrist_right','wrist_left_info':'/wrist_left/image/camera_info','wrist_left_camera_imu':'/imu/wrist_left','right_host_clock':'/mudra/wristband_right/host_clock','left_host_clock':'/mudra/wristband_left/host_clock'}
def video(m):
 s=Schema(id=0,name=m['schema_name'],encoding=m['schema_encoding'],data=m['schema']);v=DecoderFactory().decoder_for(m['message_encoding'],s)(m['data']);assert v.format=='h264'
 with tempfile.NamedTemporaryFile(suffix='.h264') as f:
  f.write(v.data);f.flush();p=subprocess.run(['ffmpeg','-v','error','-i',f.name,'-frames:v','1','-f','framehash','-'],capture_output=True,text=True,check=True);assert any(not x.startswith('#') for x in p.stdout.splitlines() if x.strip())
 return v.frame_id
for x in records:
 path=P/Path(x['path']).name;assert hashlib.sha256(path.read_bytes()).hexdigest()==x['sha256'];m=a.emg1_ego_indexed_chunk(path,H,topics[x['name']])
 if m['schema_name']=='mudra.Sample':
  r=a.emg1_raw_mudra_sample(m);n=6 if x['name'].endswith('imu') else 2 if x['name'].endswith('ppg') else 3;assert r['signal'].shape==(n,);print(x['name'],n,'clock fields preserved')
 elif m['schema_name']=='mudra.HostClock':
  r=a.emg1_decode_host_clock(m);assert 'streams' in r['message'];print(x['name'],'source clock estimates')
 elif m['message_encoding']=='cdr' and x['name']!='head_depth':
  r=a.emg1_decode_ros2_message(m);assert r['message'] is not None;print(x['name'],m['schema_name'])
 elif x['name']=='head_depth':
  r=a.emg1_decode_depth_message(m);assert r['signal'].shape==(1200,1920) and str(r['signal'].dtype)=='uint16' and r['metadata']['validity_masks']['depth'] is None;print(x['name'],r['signal'].shape)
 else:print(x['name'],video(m))
head=a.emg1_raw_mcap_prefix(H,'training','/ego/zed_head/left/image_compressed')['messages'][0];print('head_left_video',video(head))
