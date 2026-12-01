from pathlib import Path
import hashlib,subprocess,tempfile,h5py
from mcap.records import Schema
from mcap_protobuf.decoder import DecoderFactory
import modality_adapters as a
P=Path(__file__).parent/'reader_samples/more';p=P/'emg1_8ch_train_mcap_prefix.part';assert hashlib.sha256(p.read_bytes()).hexdigest()=='bfed47a1e40f47e7d5b794fb595583c6a0eeeaebafd6960232ce86b64bfd0544'
r=a.emg1_8ch_mcap_prefix(p,'OP-001/s003/01','/video');m=r['messages'][0];s=Schema(id=0,name=m['schema_name'],encoding=m['schema_encoding'],data=m['schema']);v=DecoderFactory().decoder_for(m['message_encoding'],s)(m['data']);assert v.format=='h264' and v.frame_id=='cam_01' and v.timestamp.seconds*10**9+v.timestamp.nanos==m['log_time_ns']
with h5py.File(P/'emg1_8ch-mocap_full.hdf5') as f:
 assert bool(f['video/has_frame'][3]) and f['video/t_ns'][3]==m['log_time_ns']
with tempfile.NamedTemporaryFile(suffix='.h264') as f:
 f.write(v.data);f.flush();probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height','-of','csv=p=0',f.name],capture_output=True,text=True,check=True);assert probe.stdout.strip()=='h264,2560,720'
 z=subprocess.run(['ffmpeg','-v','error','-i',f.name,'-frames:v','1','-f','framehash','-'],capture_output=True,text=True,check=True);assert any(not line.startswith('#') for line in z.stdout.splitlines() if line.strip())
print('8ch training video first frame decoded; frame-log row 3 source timestamp matches')
