"""Fetch only five previously audited train records' corresponding filtered signals."""
import json,pathlib,hashlib,subprocess,concurrent.futures
from emgqlab.paths import LEGACY_OUTPUT_DIR, READER_SAMPLES_DIR
S=READER_SAMPLES_DIR/'more'
sums={line.split(' ',1)[1]:line.split(' ',1)[0] for line in (LEGACY_OUTPUT_DIR/'acquisition/sources/resume_20261128/hyser_sums.metadata').read_text().splitlines() if ' ' in line}
jobs=[x for x in json.loads((S/'fetch_results.json').read_text()) if x['id'].startswith('hyser_') and x['id'].endswith('_raw') and x['audit']['split']=='train']
def get(x):
 branch=x['id'][:-4];src=x['recording'].replace('_raw_','_preprocess_');url=x['url'].replace('_raw_','_preprocess_');target=S/(branch+'_preprocess.dat')
 for ext in ('dat','hea'):
  orig=target if ext=='dat' else target.with_suffix('.hea.original');u=url[:-3]+ext
  if not orig.exists():subprocess.run(['curl','-fLsS','--max-time','180',u,'-o',str(orig)],check=True)
  h=hashlib.sha256()
  with orig.open('rb') as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  assert h.hexdigest()==sums[src[:-3]+ext],src
 h=target.with_suffix('.hea.original');lines=h.read_text().splitlines();parts=lines[0].split();parts[0]=target.stem;lines[0]=' '.join(parts)
 for i in range(1,int(parts[1])+1):
  col=lines[i].split();col[0]=target.name;lines[i]=' '.join(col)
 target.with_suffix('.hea').write_text('\n'.join(lines)+'\n')
 return {'branch':branch,'source_recording':src,'source_url':url,'path':str(target.relative_to(R)),'sha256':sums[src],'header_sha256':sums[src[:-3]+'hea']}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(get,jobs))
(S/'hyser_preprocessed_fetch.json').write_text(json.dumps(results,indent=2)+'\n');print([(x['branch'],x['source_recording']) for x in results])
