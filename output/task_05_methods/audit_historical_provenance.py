"""Report pre-existing manifest differences separately from snapshot preservation."""
import csv,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];rows=list(csv.DictReader((P/'Historical_Artifact_Provenance_Resolution.csv').open()));results=[]
for row in rows:
 path=R/row['file'];actual=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
 r={'file':row['file'],'expected_historical_sha256':row['expected_sha256'],'current_sha256':actual,'historical_manifest_match':actual==row['expected_sha256'],'prior_resolution':row['resolution']}
 if row['file']=='output/acquisition/commands.jsonl' and path.is_file():
  with path.open('rb') as f:prefix=b''.join(f.readline() for _ in range(7114))
  r['historical_first_7114_lines_sha256']=hashlib.sha256(prefix).hexdigest();r['historical_prefix_matches']=r['historical_first_7114_lines_sha256']==row['expected_sha256']
 results.append(r)
(P/'final_audit/Historical_Provenance_Exceptions.json').write_text(json.dumps(results,indent=2)+'\n')
unresolved=[r for r in results if not r['historical_manifest_match'] and not r.get('historical_prefix_matches')]
assert len(unresolved)==5 and sum(r['current_sha256'] is None for r in unresolved)==1
lines=['# Historical provenance exceptions','', 'These differences predate this closure. The 637-file snapshot verification checks a later documented interval and does not reconstruct older content. Four historical digests mismatch and one historical file is absent; they remain excluded as scientific inputs.','']
for r in unresolved:lines.append('- `'+r['file']+'`: '+('missing' if r['current_sha256'] is None else 'historical SHA-256 differs from current bytes')+'.')
lines+=['','The acquisition command log differs from the earlier whole-file hash, but its first 7,114 complete lines match the historical digest; later append does not establish semantic completeness. Exact digests and policies are in `Historical_Provenance_Exceptions.json` and `../Historical_Artifact_Provenance_Resolution.csv`.']
(P/'final_audit/Historical_Provenance_Exceptions.md').write_text('\n'.join(lines)+'\n');print('unresolved:',len(unresolved),'prefix matches:',next(r['historical_prefix_matches'] for r in results if r['file']=='output/acquisition/commands.jsonl'))
