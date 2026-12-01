"""Fetch first indexed training-clip chunks only, preserving range provenance."""
import pathlib,subprocess,hashlib,json,re
from emgqlab.paths import READER_SAMPLES_DIR
P=READER_SAMPLES_DIR/'more';url='https://pub-b29550bc5a1c44e08e91624ebf1cb243.r2.dev/v1.0.1/raw/egox-005/20260929/20260929_egox-005_060356_c7c94f56.mcap';etag='7983bc85c1c58ac9d4474a71289743ce-129'
# Extracted from release object's MCAP summary index; one chunk per source topic.
items=[('left_imu',4,1686163364,1717254),('right_emg',5,1698421500,1795602),('left_emg',6,1728960470,1809032),('left_ppg',7,1759699639,1411228),('right_imu',8,1761110867,1680983),('right_ppg',9,1773110315,1410180),('wrist_left_video',2,619808345,8471916),('wrist_right_video',3,1199220746,8429549),('head_right_video',10,1774520495,8446024),('head_depth',11,2384771952,8931743),('head_left_info',12,8597281023,126362),('head_right_info',13,8597407385,126377),('head_depth_info',14,8597533762,126372),('tf_static',15,8597660134,18785),('odom',16,8597678919,1875458),('tf',17,8599554377,445886),('head_imu',18,8600000263,1479865),('wrist_right_info',19,8603836420,128750),('wrist_right_camera_imu',20,8603965170,1487367),('wrist_left_info',21,8607864293,128230),('wrist_left_camera_imu',22,8607992523,1544203),('right_host_clock',23,8611948025,39161),('left_host_clock',24,8611987186,38956)]
manifest=[]
for name,channel,offset,length in items:
 path=P/f'emg1_ego_chunk_{name}.mcapchunk';header=P/f'emg1_ego_chunk_{name}.headers'
 if not path.exists():subprocess.run(['curl','-fLsS','--max-time','90','-D',str(header),'--range',f'{offset}-{offset+length-1}',url,'-o',str(path)],check=True)
 text=header.read_text().lower();assert f'content-range: bytes {offset}-{offset+length-1}/8645915579' in text and f'etag: "{etag}"' in text and path.stat().st_size==length
 digest=hashlib.sha256(path.read_bytes()).hexdigest();manifest.append({'name':name,'channel_id':channel,'offset':offset,'length':length,'etag':etag,'sha256':digest,'path':str(path)})
 (P/'emg1_ego_chunk_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,length,flush=True)
