import csv,json,pathlib,hashlib
P=pathlib.Path(__file__).resolve().parent; R=P.parents[1]
rows=list(csv.DictReader((P/'Historical_Artifact_Provenance_Resolution.csv').open())); assert len(rows)==6
r=next(x for x in rows if x['file'].endswith('commands.jsonl')); h=hashlib.sha256()
with (R/r['file']).open('rb') as f:
 for _,line in zip(range(7114),f): h.update(line)
assert h.hexdigest()==r['expected_sha256']; assert sum(x['resolution']=='unresolved' for x in rows)==5
reg=json.loads((P/'Dataset_Encoding_Registry.json').read_text());assert 'not proof' in reg['datasets']['hyser']['prior_dataset_specific_encoding']['endpoint_policy']
reserve=json.loads((P/'Future_Evaluation_Reserve_Manifest.json').read_text()); assert reserve['status']=='candidate_reservations_only_not_approved_for_independent_evaluation' and reserve['no_test_selection']
print('historical prefix verified; five remaining exceptions excluded; encoding and reserve assertions passed')
