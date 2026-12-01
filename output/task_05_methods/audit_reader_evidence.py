"""Bind each current reader-verification row to an executed verifier and actual input."""
import csv,hashlib,json,re
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];errors=[]
with (P/'Real_Data_Reader_Verification.csv').open(newline='') as f: rows=list(csv.DictReader(f))
if len(rows)!=155:raise ValueError('record layout changed; re-audit mapping')
# Row groups are checked below against captured source outputs and named source verifiers.
def verifier(i):
 if i<=5:return 'verify_readers.py (redirect historical output)'
 if i<=23:return 'verify_more_readers.py (redirect historical output)'
 if i<=41:return 'verify_05b1.py (redirect historical output)'
 if i<=44:return 'verify_05b1_prefix.py'
 if i<=47:return 'verify_putemg_visual.py'
 d={48:'verify_emg1_saved_indexed.py',49:'verify_forceband_trials.py',50:'verify_emg2pose_mask.py',59:'verify_putemg_labels.py',60:'verify_putemg_force.py',67:'verify_emg1_mocap.py',68:'verify_emg1_mocap.py',77:'verify_forceband_video.py',78:'verify_reach_modalities.py',79:'verify_hyser_pr_label.py',80:'verify_grabmyo_identity.py',86:'verify_emg1_ego_estimates.py',87:'verify_emg1_ego_estimates.py',88:'verify_emg1_ego_estimates.py',89:'verify_emg1_8ch_video.py',90:'verify_emg1_stereo_est.py',121:'verify_putemg_identity.py',122:'verify_putemg_identity.py'}
 if i in d:return d[i]
 if 51<=i<=55:return 'verify_neuromotor_events.py'
 if 56<=i<=58:return 'verify_reach_modalities.py'
 if 61<=i<=66:return 'verify_ninapro_exercises.py'
 if 69<=i<=76:return 'verify_emg1_ego_aux.py'
 if 81<=i<=85:return 'verify_hyser_preprocessed.py'
 if 91<=i<=113:return 'verify_emg1_ego_raw_chunks.py'
 if 114<=i<=120:return 'verify_ninapro_identity.py'
 if 123<=i<=126:return 'verify_emg2qwerty.py'
 if 127<=i<=135:return 'verify_ninapro_db6_real.py'
 if 136<=i<=144:return 'verify_ninapro_db7_real.py'
 if 145<=i<=153:return 'verify_ninapro_db8_real.py'
 if 154<=i<=155:return 'verify_emg1_quality.py'
 raise ValueError(f'unmapped verification row {i}')
reg=json.loads((P/'Task_05B1_Regression_Results.json').read_text())['results'];passed={x['name'] for x in reg if x['exit_code']==0}
extra=json.loads((P/'Task_05B3_Additional_Execution.json').read_text())['runs']
for x in extra:
 if x['exit_code']==0 and len(x['command'])>=2:passed.add(Path(x['command'][1]).name)
# Compare regenerated legacy records to original rows, not just that scripts exited.
for filename,start,end in [('Additional_Real_Data_Reader_Verification.csv',6,23),('Additional_05B1_Verification.csv',24,41)]:
 with (P/'final_audit'/filename).open(newline='') as f: cap=list(csv.DictReader(f))
 current=rows[start-1:end]
 if len(cap)!=len(current):errors.append('legacy count mismatch '+filename);continue
 for orig,checked in zip(current,cap):
  if any(orig[k]!=checked[k] for k in ('dataset','branch','modality','sample_path','sample_shape','recording')):errors.append('legacy identity or shape mismatch '+filename+' '+orig['modality'])
with (P/'final_audit/Real_Data_Reader_Verification.csv').open(newline='') as f:cap=list(csv.DictReader(f))
if len(cap)!=5 or [x['dataset'] for x in cap]!=[x['dataset'] for x in rows[:5]]:errors.append('base verifier inventory mismatch')
else:
 for orig,checked in zip(rows[:5],cap):
  if checked['sample_path'] not in (orig['sample_path'],orig['sample_path'].removesuffix('.dat')) or checked['sample_shape']!=orig['sample_shape']:errors.append('base verifier path/shape mismatch '+orig['dataset'])
# Source-manifest hashes are not conflated with publisher checksums.
known={}
for j in json.loads((P/'reader_samples/more/fetch_results.json').read_text()):
 if j.get('status')=='HASH_VERIFIED':known[j['path']]=j['sha256_expected']
for j in json.loads((P/'reader_samples/more/emg1_ego_chunk_manifest.json').read_text()):known[j['path']]=j['sha256']
for d in ('6','7','8'):
 z=json.loads((P/f'reader_samples/more/ninapro_db{d}_source.json').read_text());known[z['path']]=z['sha256_local']
for k,v in json.loads((R/'output/task_05b2/Timestamp_Input_Hashes.json').read_text()).items():
 try:known[str(Path(k).relative_to(R))]=v['sha256_local']
 except ValueError:pass
cache={};out=[]
for i,row in enumerate(rows,1):
 v=verifier(i);path=R/row['sample_path']
 if v not in passed:errors.append(f'row {i} missing passing verifier {v}')
 if not path.is_file():errors.append(f'row {i} sample missing');continue
 if path not in cache:
  sha=hashlib.sha256();md5=hashlib.md5()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(1048576),b''):sha.update(block);md5.update(block)
  cache[path]=(sha.hexdigest(),md5.hexdigest())
 actual,md5=cache[path];refs=[x.lower() for x in re.findall(r'(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])',row['provenance'])]
 if refs and actual not in refs:errors.append(f'row {i} source SHA256 does not match a provenance digest')
 md5refs=[x.lower() for x in re.findall(r'(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])',row['provenance'])] if 'md5' in row['provenance'].lower() else []
 if md5refs and md5 not in md5refs:errors.append(f'row {i} source MD5 does not match a provenance digest')
 expected=known.get(row['sample_path'])
 if expected and actual!=expected:errors.append(f'row {i} source SHA256 disagrees with recorded source manifest')
 if 127<=i<=153:
  db=row['dataset'][-1];fields=json.loads((P/f'Ninapro_DB{db}_Representative_Verification.json').read_text());item=next((x for x in fields if x['modality']==row['modality']),None)
  if item is None or item['sha256_local']!=actual or str(item['shape'])!=row['sample_shape']:errors.append(f'row {i} NinaPro field evidence mismatch')
 if 91<=i<=113:
  chunks=json.loads((P/'reader_samples/more/emg1_ego_chunk_manifest.json').read_text());matches=[z for z in chunks if z['name']==row['modality']]
  if len(matches)!=1 or matches[0]['sha256']!=actual:errors.append(f'row {i} MCAP topic/hash mismatch')
 if i in (154,155):
  qc=json.loads((P/'final_audit/EMG1_Quality_Verification.json').read_text());key='3ch' if i==154 else '8ch'
  if row['modality']!='source-derived QC metadata' or qc[key]['sample_sha256']!=actual:errors.append(f'row {i} source QC evidence mismatch')
 script=P/v.split(' (')[0];script_digest=hashlib.sha256(script.read_bytes()).hexdigest() if script.is_file() else None
 out.append({'row':i,'dataset':row['dataset'],'branch':row['branch'],'modality':row['modality'],'recording':row['recording'],'sample_path':row['sample_path'],'recorded_sample_shape':row['sample_shape'],'sha256_actual':actual,'recorded_sha256_reference':'matched' if expected or refs else 'not independently matched here; verifier or source note documents integrity scope','source_integrity_limit':row['provenance'],'executed_verifier':v,'verifier_sha256':script_digest,'verifier_result':'PASS' if v in passed else 'FAIL','execution_evidence':'Task_05B3_Additional_Execution.json' if v in ('verify_emg1_quality.py','verify_emg1_saved_indexed.py','verify_ninapro_db6_real.py','verify_ninapro_db7_real.py','verify_ninapro_db8_real.py') else 'Task_05B1_Regression_Results.json','configuration_or_limit':row['limitations']})
with (P/'final_audit/Reader_Record_Evidence.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
summary={'status':'pass' if not errors else 'fail','records':len(rows),'unique_files':len(cache),'row_evidence':'final_audit/Reader_Record_Evidence.csv','passed_verifiers':len(passed),'errors':errors,'limitations':'A local SHA-256 and passed parser do not establish a publisher checksum or corpus-wide completeness. Where no independent digest exists, see each provenance entry.'}
(P/'final_audit/Reader_Record_Evidence_Summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));raise SystemExit(bool(errors))
