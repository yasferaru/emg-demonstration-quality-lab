import pathlib,csv,json,hashlib,datetime,collections
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1];S=P/'reader_samples/more'
base=list(csv.DictReader((P/'Real_Data_Reader_Verification.csv').open()));add=list(csv.DictReader((P/'Additional_Real_Data_Reader_Verification.csv').open()));f=['dataset','branch','modality','status','sample_path','sample_shape','recording','provenance','limitations'];normalized=[]
for r in base:
 if r.get('digest_algorithm'):
  normalized.append({'dataset':r['dataset'],'branch':r['branch'].replace(' raw EMG',''),'modality':'EMG','status':'VERIFIED_REAL_DATA','sample_path':r['sample_path'],'sample_shape':r['sample_shape'],'recording':'see original verification manifest','provenance':r['digest_algorithm']+': '+r['digest']+'; '+r['hash_reference'],'limitations':r['limitations']})
 else: normalized.append({k:r.get(k,'') for k in f})
for r in add:
 if not any(x['dataset']==r['dataset'] and x['branch']==r['branch'] and x['modality']==r['modality'] and x['sample_path']==r['sample_path'] for x in normalized):normalized.append(r)
def write(p,rows):
 with p.open('w',newline='') as o:w=csv.DictWriter(o,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
write(P/'Real_Data_Reader_Verification.csv',normalized)
rows=list(csv.DictReader((R/'output/acquisition/current_scope.csv').open()));table=[]
for s in rows:
 ds=s['dataset_id'];branch=s['branch'];matching=[r for r in normalized if r['dataset']==ds and (r['branch']==branch or branch=='dataset' and r['branch']=='dataset')];
 if matching:status='PARTIALLY_IMPLEMENTED';reason='One or more modalities verified below; complete branch-level modalities, targets and metadata remain unverified'
 elif s['decision']=='MIXED_BRANCH_DECISIONS':status='NOT_APPLICABLE';reason='Aggregate only; see individual branches'
 elif 'BLOCKED' in s['decision']:status='BLOCKED_EXTERNAL';reason=s['decision_reason']
 else:status='PARTIALLY_IMPLEMENTED';reason='No verified source-specific complete adapter and modality tests; work remains'
 table.append({'dataset':ds,'branch':branch,'modality':'branch overall','adapter_status':status,'source_metadata_verification':'Partial or unknown; see per-modality rows','real_data_verification':'Partial sample only' if matching else 'Not completed','tests_executed':'task_05b_tests.log','files_inspected':'; '.join(r['sample_path'] for r in matching) or 'none in current reader tests','provenance':'output/acquisition/current_scope.csv; Real_Data_Reader_Verification.csv','known_limitations':reason,'external_blockers':s['error'] or ('access or licence unresolved' if status=='BLOCKED_EXTERNAL' else 'none established')})
 for r in matching:
  table.append({'dataset':ds,'branch':branch,'modality':r['modality'],'adapter_status':'VERIFIED_REAL_DATA','source_metadata_verification':'Partial, see evidence; not all scientific metadata established','real_data_verification':'bounded training sample','tests_executed':'verify_readers.py or verify_more_readers.py; task_05b_tests.log','files_inspected':r['sample_path'],'provenance':r['provenance'],'known_limitations':r['limitations'],'external_blockers':'none established'})
write(P/'Adapter_Compatibility_Matrix.csv',table)
reg=json.loads((P/'Dataset_Encoding_Registry.json').read_text()); adapters={'emg1':'read_emg1','generic_neuromotor':'read_neuromotor','ninapro_db2':'read_ninapro_archive','ninapro_db5':'read_ninapro_archive','grabmyo':'read_wfdb'}
for ds,name in adapters.items():reg['datasets'][ds]['adapter']=name
reg['verification']='One or more training sample modalities checked for 10 dataset IDs; see Real_Data_Reader_Verification.csv. A verified modality does not establish a verified complete branch.';(P/'Dataset_Encoding_Registry.json').write_text(json.dumps(reg,indent=2)+'\n')
ledger=list(csv.DictReader((P/'Dataset_Exposure_Ledger.csv').open()));existing={(r['dataset'],r['partition_or_branch'],r['signal_inspection']) for r in ledger}
for r in normalized:
 s='Task 05B bounded reader sample: '+r['sample_path']+' ('+r['modality']+')'; key=(r['dataset'],r['branch'],s)
 if key in existing:continue
 ledger.append({'dataset':r['dataset'],'partition_or_branch':r['branch'],'signal_inspection':s,'target_inspection':'HySER force modality read for adapter verification' if r['dataset']=='hyser' and r['modality']=='force' else 'No target intentionally requested; compound HDF5 rows may physically contain target fields','model_selection':'No model selection for reader checks','checkpoint_pretraining':'Unknown','classification':'training sample reader inspection','evidence':r['provenance'],'limitations':r['limitations']})
write(P/'Dataset_Exposure_Ledger.csv',ledger)
original=list(csv.DictReader((R/'output/task_04_diagnostics/current_original_output_snapshot.csv').open()));bad=[]
for r in original:
 p=R/r['file'];h=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
 if h!=r['sha256']:bad.append({'file':r['file'],'expected':r['sha256'],'actual':h})
(P/'Task_05B_Preservation_Check.json').write_text(json.dumps({'snapshot_count':len(original),'matches':len(original)-len(bad),'mismatches':bad,'meaning':'Compared against Task 04 current snapshot; not evidence of earlier historical preservation'},indent=2)+'\n');print('verified modality rows',len(normalized),'matrix rows',len(table),'snapshot mismatches',len(bad))
