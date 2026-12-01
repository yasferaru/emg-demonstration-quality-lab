import csv,json,pathlib
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]; reg=list(csv.DictReader((R/'output/emg_research/EMG_Dataset_Register.csv').open()));scope=list(csv.DictReader((R/'output/acquisition/current_scope.csv').open()));old=json.loads((P/'Dataset_Encoding_Registry.json').read_text()); known={'forceband':'read_forceband','hyser':'read_wfdb','emg2pose':'read_emg2pose','reach_grasp':'read_reach_csv','putemg':'read_putemg'}
registry={'schema_version':'0.2','warning':'Registry describes documented modalities and explicitly unknown calibration; unverified branches do not have validated adapters.','datasets':{}}
for d in reg:
 id=d['id'];registry['datasets'][id]={'release':d['release_version'],'documented_modalities':d['modalities'].replace('\n','; '),'documented_targets':d['native_labels'].replace('\n','; '),'source':d['landing_url'],'encoding':'Unknown unless individual channel headers or recording schema establish it','sensor_units':'Unknown unless source metadata establishes them','sampling_rates':'Per recording; unknown until read','electrode_configuration':'Unknown unless documented or provided in recording','adc_characteristics':'Unknown; stored endpoints are not hardware saturation evidence','calibration':'Not independently established','synchronization':'Not independently established','adapter':known.get(id,'NOT_IMPLEMENTED'),'prior_dataset_specific_encoding':old.get('HySER_2.0.0' if id=='hyser' else 'ForceBand' if id=='forceband' else '_none',None)}
(P/'Dataset_Encoding_Registry.json').write_text(json.dumps(registry,indent=2)+'\n')
verified={('forceband','dataset'),('hyser','1dof_dataset'),('emg2pose','dataset'),('reach_grasp','dataset'),('putemg','emg_force/data-hdf5')};rows=[]
for s in scope:
 d=s['dataset_id'];branch=s['branch']; pair=(d,branch);access=s['decision'];
 if pair in verified: status='VERIFIED_ONE_TRAINING_SAMPLE';reason='Bounded sample passed hash and format checks; other branch recordings not verified'
 elif 'BLOCKED' in access:status='SOURCE_ACCESS_OR_TERMS_BLOCKED';reason=s['decision_reason']
 elif access=='MIXED_BRANCH_DECISIONS':status='AGGREGATE_BRANCH_NOT_READER';reason='Select concrete branch and source-specific schema'
 else:status='NOT_VERIFIED_OR_NOT_IMPLEMENTED';reason='Source-specific adapter or representative branch validation has not been completed; acquisition metadata alone is not reader verification'
 rows.append({'dataset':d,'branch':branch,'documented_access':access,'adapter':known.get(d,'NOT_IMPLEMENTED'),'status':status,'reason':reason,'source_evidence':'output/acquisition/current_scope.csv; output/emg_research/EMG_Dataset_Register.csv; Real_Data_Reader_Verification.csv','limitations':'No independent hardware ADC, calibration or clock claims without source evidence'})
with (P/'Adapter_Compatibility_Matrix.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(len(reg),'datasets',len(rows),'branch rows',len(verified),'real sample branches')
