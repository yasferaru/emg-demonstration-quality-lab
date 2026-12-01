import pathlib,json,csv,hashlib,collections
P=pathlib.Path(__file__).resolve().parent; R=P.parents[1]; B=R/'output/benchmark'; sm=json.loads((B/'splits_manifest.json').read_text()); report={'purpose':'Historical split audit; no prospective split approved','manifests':[],'limits':['A matching hash verifies manifest integrity, not lack of earlier exposure or cross-corpus identity.','Missing participant/session/parent/derivative IDs cannot be verified by historical split files.','Canonical split_validation.validate is required on all four identity levels before prospective experiments.']}
for x in sm['splits']:
 path=(B/x['path']).resolve(); actual=hashlib.sha256(path.read_bytes()).hexdigest();rows=list(csv.DictReader(path.open())); fields=rows[0].keys();dataset_field='dataset' if 'dataset' in fields else None
 if x['id']=='shared_20261128':key='group';level='group (not necessarily participant)'
 elif x['id']=='meta_20261128':key='person';level='person'
 elif x['id'] in ('db2','db5','reach'):key='subject';level='subject'
 elif x['id']=='putemg':key='participant';level='participant'
 else:key='user';level='user across configurations'
 grouped=collections.defaultdict(set)
 for r in rows:
  dataset=r[dataset_field] if dataset_field else x['id'];grouped[(dataset,r[key])].add(r['split'])
 conflicts=[{'dataset':a,'identity':b,'splits':sorted(v)} for (a,b),v in grouped.items() if len(v)>1]
 report['manifests'].append({'id':x['id'],'path':str(path.relative_to(R)),'sha256_expected':x['sha256'],'sha256_actual':actual,'sha256_match':actual==x['sha256'],'rows':len(rows),'audited_level':level,'cross_split_identity_count':len(conflicts),'cross_split_identity_examples':conflicts[:20],'session_parent_derivative_validation':'not established from this audit; additional canonical manifest required'})
(P/'Split_Validation_Report.json').write_text(json.dumps(report,indent=2)+'\n');print([(x['id'],x['sha256_match'],x['cross_split_identity_count']) for x in report['manifests']])
