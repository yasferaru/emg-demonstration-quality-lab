"""Fail-closed evidence audit of the current 05B.1 matrix and representative samples."""
import collections,csv,datetime,json,pathlib
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
with (P/'Adapter_Compatibility_Matrix.csv').open(newline='') as f: matrix=list(csv.DictReader(f))
with (P/'Real_Data_Reader_Verification.csv').open(newline='') as f: real=list(csv.DictReader(f))
errors=[]
keys={(r['dataset'],r['branch'],r['modality']) for r in real if r['status']=='VERIFIED_REAL_DATA'}
alias={
 ('ninapro_db6','EMG'):{'emg'},('ninapro_db6','accelerometry'):{'acc'},('ninapro_db6','gesture/object labels'):{'stimulus','restimulus','object','reobject','repetition','rerepetition','repetition_object'},
 ('ninapro_db7','EMG'):{'emg'},('ninapro_db7','accelerometry'):{'acc'},('ninapro_db7','gyroscope'):{'gyro'},('ninapro_db7','magnetometer'):{'mag'},('ninapro_db7','gesture/repetition labels'):{'stimulus','restimulus','repetition','rerepetition'},
 ('ninapro_db8','EMG'):{'emg'},('ninapro_db8','accelerometry'):{'acc'},('ninapro_db8','gyroscope'):{'gyro'},('ninapro_db8','magnetometer'):{'mag'},('ninapro_db8','contralateral glove'):{'glove'},('ninapro_db8','gesture/repetition labels'):{'stimulus','restimulus','repetition','rerepetition'}}
for row in matrix:
 ds,branch,mod,status=(row[k] for k in ('dataset','branch','modality','adapter_status'))
 if status=='VERIFIED_REAL_DATA':
  if mod=='branch overall':
   if not any(k[0]==ds and k[1]==branch for k in keys):errors.append('branch lacks evidence '+str((ds,branch)))
  else:
   expected=alias.get((ds,mod),{mod})
   for field in expected:
    if (ds,branch,field) not in keys:errors.append('missing representative verification '+str((ds,branch,mod,field)))
 elif status=='PARTIALLY_IMPLEMENTED':
  if (ds,branch,mod)!=('ninapro_db6','dataset','branch overall'):errors.append('unexpected incomplete branch '+str((ds,branch,mod)))
  if not row['known_limitations']:errors.append('partial branch lacks limitation')
 elif status=='UNSUPPORTED_SOURCE_NOT_IN_CHECKED_ARCHIVE':
  if (ds,branch,mod)!=('ninapro_db6','dataset','eye tracking and scene video') or not row['known_limitations']:errors.append('unsupported modality without evidence '+str((ds,branch,mod)))
 elif status=='NOT_VERIFIED_NO_PERMITTED_SAMPLE':
  if ds not in ('egoemg','kaiwu_kitchen') or not row['known_limitations'] or not row['provenance']:errors.append('unverified accessible or undocumented modality '+str((ds,branch,mod)))
 elif status=='BLOCKED_EXTERNAL':
  if ds not in ('egoemg','kaiwu_kitchen','ninapro_db6') or not row['known_limitations'] or not row['external_blockers']:errors.append('unsupported external-blocked classification '+str((ds,branch,mod)))
  if ds=='ninapro_db6' and mod!='eye tracking and scene video':errors.append('unexpected DB6 source-availability blocker '+mod)
 elif status!='NOT_APPLICABLE':errors.append('unexpected matrix state '+str((ds,branch,mod,status)))
for r in real:
 if r['status']=='VERIFIED_REAL_DATA' and not (R/r['sample_path']).is_file():errors.append('missing sample '+r['sample_path'])
for db in ('DB6','DB7','DB8'):
 path=P/f'Ninapro_{db}_Representative_Verification.json'
 samples=json.loads(path.read_text())
 if len(samples)!=9 or any(s['shape'][0]!=256 or s['source_quality_mask']!='not provided' for s in samples):errors.append(db+' incomplete data or mask evidence')
for ds in ('ninapro_db6','ninapro_db7','ninapro_db8'):
 with (P/'Dataset_Exposure_Ledger.csv').open(newline='') as f:
  if not any(r['dataset']==ds and r['classification']=='training exposed' for r in csv.DictReader(f)):errors.append('training exposure absent '+ds)
idx=json.loads((P/'reader_samples/more/ninapro_db6_index.json').read_text())
if not idx['members'] or any(not (m['name'].lower().endswith('.mat') or m['name'].endswith('/') or '.ds_store' in m['name'].lower()) for m in idx['members']):errors.append('DB6 unsupported modality index needs review')
tests=json.loads((P/'Task_05B1_Followup_Test_Result.json').read_text());pres=json.loads((P/'Task_05B1_Preservation_Results.json').read_text());reserve=json.loads((P/'Future_Evaluation_Reserve_Manifest.json').read_text())
if tests['exit_code']!=0 or not any('Ran 61 tests' in x for x in tests['summary']):errors.append('test suite did not pass')
if pres['task04_snapshot_count']!=637 or pres['task04_snapshot_mismatches'] or pres['prior_training_sample_mismatches'] or not pres['reserve_sha256_matches'] or not reserve.get('no_test_selection'):errors.append('preservation check failed')
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'passed_with_documented_source_limitations' if not errors else 'failed','matrix_counts':dict(collections.Counter(x['adapter_status'] for x in matrix)),'real_data_verification_rows':len(real),'test_result':'Task_05B1_Followup_Test_Result.json','preservation':'Task_05B1_Preservation_Results.json','remaining_limitations':['DB6 eye/video absent from inspected archive; no supported sample or format established','EgoEMG and Kaiwu prior access failures; no new attempts','NinaPro redistribution terms not established; source publicly invites research use'],'errors':errors}
(P/'Task_05B1_Completion_Gate.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2));raise SystemExit(bool(errors))
