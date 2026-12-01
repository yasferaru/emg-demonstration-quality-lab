"""Task 05B final acceptance gate; no remote access and no evaluation labels."""
import ast,collections,csv,datetime,hashlib,json,re,sys,tempfile
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parents[1];T=R/'output/task_05b2';sys.path[:0]=[str(P),str(T)]
import adapter_contract,dataset_adapters,modality_adapters,signal_methods,timestamp_integrity
errors=[]
def require(ok,message):
 if not ok:errors.append(message)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
for p in [P/'Dataset_Encoding_Registry.json',P/'Adapter_Compatibility_Matrix.csv',P/'Real_Data_Reader_Verification.csv',P/'Dataset_Exposure_Ledger.csv',P/'Task_05B_Handoff.md',P/'final_audit/Original_And_Continuation_Requirements.md',T/'Timestamp_Semantics_Registry.json',T/'Timestamp_Integrity_Results.csv',T/'Synchronization_Limitations.csv',T/'Task_05B2_Handoff.md']:
 require(p.is_file() and p.stat().st_size>0,'missing deliverable '+str(p))
original=(P/'final_audit/Original_And_Continuation_Requirements.md').read_text()
require('TASK 05B — Complete dataset adapters' in original and 'TASK 05B — Finish outstanding dataset adapters' in original and 'TASK 05B.1' in original,'original or continuation requirements not recovered')
recon=json.loads((P/'final_audit/Acquisition_Reconciliation.json').read_text());require(not recon['errors'] and recon['datasets']==16 and recon['registered_branches']==recon['reconciled_branches']==33 and recon['registered_modality_rows']==54,'acquisition register reconciliation failed')
with (P/'Adapter_Compatibility_Matrix.csv').open(newline='') as f:matrix=list(csv.DictReader(f))
allowed={'VERIFIED_REAL_DATA','IMPLEMENTED_NOT_REAL_DATA_VERIFIED','BLOCKED_EXTERNAL','NOT_APPLICABLE'}
for row in matrix:
 s=row['adapter_status'];require(s in allowed,'unclassified matrix row '+str((row['dataset'],row['branch'],row['modality'],s)))
 if s=='BLOCKED_EXTERNAL':require(bool(row['external_blockers'] and row['provenance']),'blocked row without specific evidence '+row['dataset']+'/'+row['modality'])
 if s=='IMPLEMENTED_NOT_REAL_DATA_VERIFIED':require(bool(row['known_limitations'] and row['provenance']),'unverified implementation lacks justification')
with (P/'Real_Data_Reader_Verification.csv').open(newline='') as f:real=list(csv.DictReader(f))
with (P/'final_audit/Reader_Record_Evidence.csv').open(newline='') as f:bindings=list(csv.DictReader(f))
evidence=json.loads((P/'final_audit/Reader_Record_Evidence_Summary.json').read_text());require(evidence['status']=='pass' and not evidence['errors'] and len(real)==len(bindings)==155,'reader evidence incomplete')
file_hashes={};verifier_hashes={}
for idx,(a,b) in enumerate(zip(real,bindings),1):
 require(str(idx)==b['row'] and all(a[k]==b[k] for k in ('dataset','branch','modality','sample_path')) and b['verifier_result']=='PASS','reader evidence mismatch row '+str(idx))
 sample=R/b['sample_path'];script=P/b['executed_verifier'].split(' (')[0]
 if sample.is_file():
  if sample not in file_hashes:file_hashes[sample]=sha(sample)
  require(file_hashes[sample]==b['sha256_actual'],'sample changed since evidence audit row '+str(idx))
 else:errors.append('missing source sample row '+str(idx))
 if script.is_file():
  if script not in verifier_hashes:verifier_hashes[script]=sha(script)
  require(verifier_hashes[script]==b['verifier_sha256'],'reader verifier changed since evidence audit row '+str(idx))
 else:errors.append('missing reader verifier row '+str(idx))
reg=json.loads((P/'Task_05B1_Regression_Results.json').read_text())['results'];require(len(reg)==27 and all(r['exit_code']==0 for r in reg),'reader regression failure');unit=reg[0]['stderr'];m=re.search(r'Ran (\d+) tests',unit);nunit=int(m.group(1)) if m else 0
require(nunit==66 and 'OK' in unit and 'test_endpoint_does_not_verify_saturation' in unit and 'test_all_public_source_adapters_have_uniform_contract' in unit,'adapter/signal suite incomplete')
extra=json.loads((P/'Task_05B3_Additional_Execution.json').read_text())['runs'];require(len(extra)==8 and all(r['exit_code']==0 for r in extra),'additional verification failure')
time_tests=next((r for r in extra if len(r['command'])>1 and r['command'][1]=='-m'),None);require(time_tests is not None and 'Ran 12 tests' in time_tests['stderr'] and 'OK' in time_tests['stderr'],'timestamp tests incomplete')
for name,digest in json.loads((P/'final_audit/Code_Manifest.json').read_text())['files'].items():
 path=R/name;require(path.is_file() and sha(path)==digest,'code changed since tests: '+name)
# Metadata contract applies to every public source-specific modality adapter;
# generic bare-array helpers in dataset_adapters are not dataset adapters.
tree=ast.parse((P/'modality_adapters.py').read_text());public={n.name for n in tree.body if isinstance(n,ast.FunctionDef) and not n.name.startswith('_')};require(public==set(modality_adapters._ADAPTER_DATASETS) and all(hasattr(getattr(modality_adapters,n),'__wrapped__') for n in public),'source-specific metadata contract incomplete')
with tempfile.NamedTemporaryFile() as f:
 base=dataset_adapters.meta('dataset','record','parent',None,None,f.name);require(set(adapter_contract.CONTRACT_FIELDS)<=set(base),'base adapter missing explicit fields')
endpoint=signal_methods.interpret(np.array([-32767,0,32767]),-32767,32767);require(endpoint['verified_acquisition_saturation'] is None and endpoint['suspected_acquisition_saturation'] is None,'endpoint occupancy automatically classified as saturation')
a=np.array([0,1,1,2]);before=a.copy();ts=timestamp_integrity.analyze_timestamps(a,unit='ms');require(ts['zero_steps']==1 and ts['non_decreasing'] and not ts['strictly_increasing'] and np.array_equal(a,before),'timestamp repetition handling or preservation failed')
pres=json.loads((P/'Task_05B1_Preservation_Results.json').read_text());require(pres['task04_snapshot_count']==pres['task04_snapshot_matches']==637 and not pres['task04_snapshot_mismatches'] and pres['prior_training_sample_count']==15 and not pres['prior_training_sample_mismatches'] and pres['reserve_sha256_matches'],'snapshot or reserve preservation failed')
hist=json.loads((P/'final_audit/Historical_Provenance_Exceptions.json').read_text());unresolved=[x for x in hist if not x['historical_manifest_match'] and not x.get('historical_prefix_matches')];require(len(unresolved)==5 and sum(x['current_sha256'] is None for x in unresolved)==1,'historical exceptions not separately accounted for')
with (P/'Dataset_Exposure_Ledger.csv').open(newline='') as f:ledger=list(csv.DictReader(f))
require(sum('source QC verification' in x['partition_or_branch'] for x in ledger)==2 and sum('Task 05B.2' in x['partition_or_branch'] for x in ledger)>=13,'exposure ledger missing final verification')
timestamp=json.loads((T/'Completion_Audit.json').read_text());require(timestamp['status']=='complete','timestamp audit not complete')
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'PASS_WITH_DOCUMENTED_LIMITATIONS' if not errors else 'FAIL','dataset_ids':16,'registered_branches':33,'registered_modality_descriptions':54,'branch_status_counts':recon['branch_status_counts'],'matrix_status_counts':dict(collections.Counter(x['adapter_status'] for x in matrix)),'real_data_verification_records':len(real),'real_data_dataset_ids':len({x['dataset'] for x in real}),'unique_local_sample_files':evidence['unique_files'],'metadata_contract_source_specific_functions':len(public),'tests':{'adapter_and_signal':nunit,'timestamp':12,'regression_commands_including_unit_suite':len(reg),'additional_commands':len(extra)},'preservation':{'task04_snapshot_match':637,'previous_training_samples_match':15,'reserve_manifest_sha256_matches':True,'earlier_unresolved_mismatches':4,'earlier_missing_file':1,'command_log_historical_prefix_matches':True},'blocked_source_limitations':['EgoEMG prior Baidu manifest errno 112; other routes not ruled out','Kaiwu prior participant file-info no access and download endpoint 404','NinaPro DB6 eye/video sample or format not found in checked official archive; no universal transport denial claimed'],'scientific_limitations':['Representative verification is not corpus-wide coverage','Predicted pose, proximity, source QC and weak labels are not independent ground truth','Calibration, units, electrode anatomy and synchronization remain unknown where not established','Dataset-specific NinaPro DB6–8 redistribution terms unresolved','Existing reserve-manifest hash does not establish independent evaluation eligibility'],'reader_record_evidence':'output/task_05_methods/final_audit/Reader_Record_Evidence.csv','branch_reconciliation':'output/task_05_methods/final_audit/Branch_Reconciliation.csv','registered_modality_reconciliation':'output/task_05_methods/final_audit/Registered_Modality_Reconciliation.csv','errors':errors}
(P/'Task_05B_Final_Verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2));raise SystemExit(bool(errors))
