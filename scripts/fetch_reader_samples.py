import json,pathlib,hashlib,subprocess,concurrent.futures,csv
from emgqlab.paths import LEGACY_OUTPUT_DIR, READER_SAMPLES_DIR
dest=READER_SAMPLES_DIR/'more';dest.mkdir(parents=True,exist_ok=True);jobs=[]
for fn in ('hyser_train_quality.jsonl','hyser_selected_quality.jsonl'):
 rows=[json.loads(l) for l in (LEGACY_OUTPUT_DIR/'audit'/fn).open()];
 for branch in sorted({x['branch'] for x in rows}):
  for kind in ('raw','force'):
   choices=[x for x in rows if x['branch']==branch and x['split']=='train' and ('_'+kind+'_' in x['recording'] or '/'+kind+'_' in x['recording']) and not x['error']]
   if not choices: continue
   r=choices[0];jobs.append({'id':'hyser_'+branch+'_'+kind,'url':r['source_url'],'header_url':r['header_url'],'recording':r['recording'],'kind':'wfdb','audit':r})
rows=[json.loads(l) for l in (LEGACY_OUTPUT_DIR/'audit/selected_training_quality.jsonl').open()]
for ds,branch in [('emg1','3ch-ego/extracted'),('emg1','8ch-mocap/full'),('generic_neuromotor','wrist'),('generic_neuromotor','handwriting'),('generic_neuromotor','discrete_gestures')]:
 r=next(x for x in rows if x['dataset_id']==ds and x['branch']==branch and not x['error']);jobs.append({'id':ds+'_'+branch.replace('/','_'),'url':r['source_url'],'recording':r['recording'],'kind':'hdf5','offset':r['byte_range'][0],'size':r['byte_range'][1],'sha256':r['sha256_local']})
rows=[json.loads(l) for l in (LEGACY_OUTPUT_DIR/'audit/putemg_train_quality.jsonl').open()];r=next(x for x in rows if 'emg_gestures' in x['recording'] and not x['error']);jobs.append({'id':'putemg_gestures','url':r['source_url'],'recording':r['recording'],'kind':'hdf5','sha256':r['prior_local_sha256']})
sums=dict(line.split(' ',1)[::-1] for line in (LEGACY_OUTPUT_DIR/'acquisition/sources/resume_20261128/hyser_sums.metadata').read_text().splitlines() if ' ' in line)
def run(j):
 try:
  target=dest/(j['id']+('.dat' if j['kind']=='wfdb' else '.hdf5'));cmd=['curl','-fLsS','--max-time','900','--retry','2','-o',str(target)];
  if j.get('offset') is not None:cmd+=['--range',f"{j['offset']}-{j['offset']+j['size']-1}"]
  cmd+=[j['url']];z=subprocess.run(cmd,capture_output=True,text=True);j['exit_code']=z.returncode;j['error']=z.stderr[-500:];
  if z.returncode:return j
  h=hashlib.sha256(target.read_bytes()).hexdigest();want=sums[j['recording']] if j['kind']=='wfdb' else j['sha256'];j['sha256_actual']=h;j['sha256_expected']=want
  if h!=want:raise ValueError('hash mismatch')
  if j['kind']=='wfdb':
   hdr=target.with_suffix('.hea');z=subprocess.run(['curl','-fLsS','--max-time','90','-o',str(hdr),j['header_url']],capture_output=True,text=True);assert z.returncode==0; assert hashlib.sha256(hdr.read_bytes()).hexdigest()==sums[j['recording'][:-4]+'.hea'];lines=hdr.read_text().splitlines();tokens=lines[0].split();tokens[0]=target.stem;lines[0]=' '.join(tokens)
   for i in range(1,int(tokens[1])+1):
    chunks=lines[i].split();chunks[0]=target.name;lines[i]=' '.join(chunks)
   # Preserve source header and create a local path-adjusted header alongside it.
   hdr.with_suffix('.hea.original').write_bytes(hdr.read_bytes());hdr.write_text('\n'.join(lines)+'\n')
  j['path']=str(target.relative_to(R));j['status']='HASH_VERIFIED'
 except Exception as e:j['status']='FAILED';j['error']=repr(e)
 return j
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:out=list(pool.map(run,jobs))
(dest/'fetch_results.json').write_text(json.dumps(out,indent=2)+'\n');print([(x['id'],x.get('status'),x.get('error','')[:100]) for x in out])
