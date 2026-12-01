"""Completion evidence audit; reads no new labels or recordings."""
from pathlib import Path
import csv,hashlib,json
P=Path(__file__).resolve().parent;R=P.parents[1];errors=[]
needed=['timestamp_integrity.py','Timestamp_Semantics_Registry.json','Timestamp_Integrity_Results.csv','Synchronization_Limitations.csv','Task_05B2_Handoff.md','test_timestamp_integrity.py','Test_Results.json','Cross_Modality_Comparisons.json','Neuromotor_Plateau_Analysis.json','Training_Selection.json','Training_Acquisition.json','figures/emg1_host_device_steps.png','figures/neuromotor_plateaus.png']
for n in needed:
 if not (P/n).is_file() or not (P/n).stat().st_size:errors.append('missing or empty '+n)
with (P/'Timestamp_Integrity_Results.csv').open(newline='') as f: rows=list(csv.DictReader(f))
if len(rows)!=79 or any(x['split']!='train' for x in rows):errors.append('timestamp windows or train-only scope mismatch')
for key in ('strictly_increasing','non_decreasing','zero_steps','negative_steps','positive_step_quantiles_native','effective_rate_hz_endpoint','integer_step_gcd_native','float_ulp_at_start_native','gap_count','reset_suspicion_count','negative_step_indices_absolute','packet'):
 if key not in rows[0]:errors.append('missing result field '+key)
host_rows=[r for r in rows if r['dataset']=='emg1' and r['branch']=='3ch-ego/extracted' and r['field'].endswith('/emg/t_host_ns')]
if len(host_rows)!=18 or len({r['recording'] for r in host_rows})!=3 or sum(int(r['negative_steps']) for r in host_rows)!=9385 or any(json.loads(r['packet'])['negative_steps_within_packet'] for r in host_rows):errors.append('EMG-1 host evidence mismatch')
w=[r for r in rows if r['dataset']=='generic_neuromotor' and r['branch']=='wrist']
if len(w)!=6 or len({r['recording'] for r in w})!=2 or any(int(r['negative_steps']) for r in w) or sum(int(r['zero_steps']) for r in w)!=530429:errors.append('wrist repetition evidence mismatch')
if not {'forceband','emg2pose','emg2qwerty','putemg'} <= {r['dataset'] for r in rows}:errors.append('additional branch checks missing')
for n,info in json.loads((P/'Timestamp_Input_Hashes.json').read_text()).items():
 path=Path(n);h=hashlib.sha256()
 if not path.is_file():errors.append('missing input '+n);continue
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 if h.hexdigest()!=info['sha256_local']:errors.append('changed input '+n)
for s in json.loads((P/'Training_Acquisition.json').read_text()):
 if s['return_code'] or not s['length_ok'] or s.get('published_hash_ok') is False or s.get('range_response_ok') is False:errors.append('new source acquisition incomplete '+s['recording'])
for t in json.loads((P/'Test_Results.json').read_text())['runs']:
 if t['exit_code']!=0 or 'OK' not in t['summary']:errors.append('test suite failure '+str(t['command']))
with (R/'output/task_05_methods/Dataset_Exposure_Ledger.csv').open(newline='') as f:ex=list(csv.DictReader(f))
if sum('Task 05B.2' in r['partition_or_branch'] for r in ex)<13:errors.append('missing input exposure ledger rows')
pres=json.loads((R/'output/task_05_methods/Task_05B1_Preservation_Results.json').read_text())
if pres['task04_snapshot_mismatches'] or pres['prior_training_sample_mismatches'] or not pres['reserve_sha256_matches']:errors.append('historical or reserve hash mismatch')
registry=json.loads((P/'Timestamp_Semantics_Registry.json').read_text())
if not {'emg1_3ch_ego','generic_neuromotor'}<=set(registry['datasets']):errors.append('missing affected collection semantics')
if len(json.loads((P/'Cross_Modality_Comparisons.json').read_text()))<2:errors.append('missing timing comparisons')
out={'status':'complete' if not errors else 'incomplete','timestamp_rows':len(rows),'emg_host_windows':len(host_rows),'wrist_windows':len(w),'input_files_hashed':len(json.loads((P/'Timestamp_Input_Hashes.json').read_text())),'test_summary':[x['summary'] for x in json.loads((P/'Test_Results.json').read_text())['runs']],'errors':errors,'limitations':'Bounded training observations only; clock causality and independent physical synchronization remain unresolved.'}
(P/'Completion_Audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2));raise SystemExit(bool(errors))
