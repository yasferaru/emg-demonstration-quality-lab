"""Recheck bounded samples with pinned source identities; no evaluation data."""
import hashlib,pathlib,subprocess,tempfile
from mcap_protobuf.decoder import DecoderFactory
import modality_adapters as a
P=pathlib.Path(__file__).resolve().parent
p=P/'reader_samples/more/emg1_supplement_train.csv'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='205e64439978b2e26e2e77ed19980c356880c5d7476b35e207f76e7e3658c624'
r=a.emg1_supplement(p,'OP-001/s003/01'); assert r['signal'].shape==(256,20) and r['metadata']['validity_masks']['estimated_pose'].all()
assert not r['metadata']['target_availability']['independent_target'] and set(r['metadata']['target_availability']['roles'])=={'calibration'}
p=P/'reader_samples/more/emg1_train_raw_prefix.mcap.part'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='30e5cdc8ccc057218ac3a09961db5d644210bf749e60d8d5e17228d7b4973146'
r=a.emg1_raw_mcap_prefix(p,'20260929_egox-005_060356_c7c94f56','/ego/zed_head/left/image_compressed'); msg=r['messages'][0]
from mcap.records import Schema
schema=Schema(id=8,data=msg['schema'],encoding=msg['schema_encoding'],name=msg['schema_name'])
decoder=DecoderFactory().decoder_for(msg['message_encoding'],schema); v=decoder(msg['data'])
assert v.format=='h264' and v.frame_id=='zed_head_left_camera_optical_frame'
assert v.timestamp.seconds*10**9+v.timestamp.nanos==msg['publish_time_ns']
with tempfile.NamedTemporaryFile(suffix='.h264') as f:
 f.write(v.data);f.flush(); result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height','-of','csv=p=0',f.name],capture_output=True,text=True,check=True)
 assert result.stdout.strip()=='h264,1920,1200', result.stdout
print('Training supplement and one encoded MCAP video message verified; no alignment assertion')
