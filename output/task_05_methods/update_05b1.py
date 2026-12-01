import pathlib,csv,json,datetime
P=pathlib.Path(__file__).resolve().parent
read=lambda p:list(csv.DictReader(p.open()))
def write(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
new=read(P/'Additional_05B1_Verification.csv');allr=read(P/'Real_Data_Reader_Verification.csv');keys={(r['dataset'],r['branch'],r['modality'],r['sample_path']) for r in allr}
for r in new:
 if (r['dataset'],r['branch'],r['modality'],r['sample_path']) not in keys:allr.append(r)
write(P/'Real_Data_Reader_Verification.csv',allr)
mat=read(P/'Adapter_Compatibility_Matrix.csv');keys={(r['dataset'],r['branch'],r['modality'],r['files_inspected']) for r in mat}
for r in new:
 key=(r['dataset'],r['branch'],r['modality'],r['sample_path'])
 if key in keys:continue
 mat.append({'dataset':r['dataset'],'branch':r['branch'],'modality':r['modality'],'adapter_status':'VERIFIED_REAL_DATA','source_metadata_verification':'Partial; documented unknowns remain','real_data_verification':'One bounded training sample','tests_executed':'verify_05b1.py; task_05b1_tests.log','files_inspected':r['sample_path'],'provenance':r['provenance'],'known_limitations':r['limitations'],'external_blockers':'none established'})
write(P/'Adapter_Compatibility_Matrix.csv',mat)
ledger=read(P/'Dataset_Exposure_Ledger.csv');seen={(r['dataset'],r['partition_or_branch'],r['signal_inspection']) for r in ledger}
for r in new:
 desc='Task 05B.1 sample modality read: '+r['sample_path']+' ('+r['modality']+')';key=(r['dataset'],r['branch'],desc)
 if key in seen:continue
 ledger.append({'dataset':r['dataset'],'partition_or_branch':r['branch'],'signal_inspection':desc,'target_inspection':'training target or labels inspected for adapter verification where indicated by modality','model_selection':'none','checkpoint_pretraining':'unknown','classification':'training sample reader inspection','evidence':r['provenance'],'limitations':r['limitations']})
write(P/'Dataset_Exposure_Ledger.csv',ledger)
state=json.loads((P/'execution_state.json').read_text());state['task_05b1']={'status':'incomplete','updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'additional_checks':len(new),'total_modality_checks':len(allr),'tests_passed':28,'remaining':'Accessible modalities, visual and MCAP source formats, precise identity and units metadata, and source documentation remain unverified; see matrix.'};(P/'execution_state.json').write_text(json.dumps(state,indent=2)+'\n')
q=json.loads((P/'task_queue.json').read_text());e=next(x for x in q['items'] if x['id']=='05B_PARTIAL');e.update(status='RETRY_REQUIRED',attempt_count=e['attempt_count']+1,blocker_details='Accessible modalities and branch-specific verification remain incomplete; external blockers are distinguished from implementation gaps.',evidence_of_completion={'additional_modality_checks':len(new),'total_modality_checks':len(allr),'tests_passed':28,'evidence':'output/task_05_methods/Additional_05B1_Verification.csv'});(P/'task_queue.json').write_text(json.dumps(q,indent=2)+'\n')
print('new',len(new),'total',len(allr),'matrix rows',len(mat))
