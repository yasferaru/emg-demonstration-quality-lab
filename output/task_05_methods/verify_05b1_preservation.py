"""Verify Task 04 snapshot, protected reserve, and original local training samples."""
import csv,hashlib,json,pathlib,datetime
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
def digest(path,alg='sha256'):
 h=hashlib.new(alg)
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
rows=list(csv.DictReader((R/'output/task_04_diagnostics/current_original_output_snapshot.csv').open()));bad=[]
for x in rows:
 path=R/x['file']
 if not path.is_file() or digest(path)!=x['sha256']:bad.append(x['file'])
reserve=P/'Future_Evaluation_Reserve_Manifest.json';reserve_expected='5997aa05a8a7629d71340f37c4d18f80ba36ad841dc260bba3541972feb62a96';reserve_ok=digest(reserve)==reserve_expected
sample_bad=[];jobs=json.loads((P/'reader_samples/more/fetch_results.json').read_text())
for x in jobs:
 if x.get('status')=='HASH_VERIFIED':
  path=R/x['path']
  if not path.is_file() or digest(path)!=x['sha256_expected']:sample_bad.append(x['path'])
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task04_snapshot_count':len(rows),'task04_snapshot_matches':len(rows)-len(bad),'task04_snapshot_mismatches':bad,'reserve_sha256_matches':reserve_ok,'prior_training_sample_count':sum(x.get('status')=='HASH_VERIFIED' for x in jobs),'prior_training_sample_mismatches':sample_bad,'meaning':'Task 04 snapshot comparison is not proof of earlier historical preservation; reserve file hash verifies manifest content, not independent evaluation eligibility.'}
(P/'Task_05B1_Preservation_Results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if bad or not reserve_ok or sample_bad:raise SystemExit(1)
