"""Fail-closed split validator for canonicalized experiment manifests."""
from collections import defaultdict

def validate(records, require_participant_disjoint=True):
    errors=[]; seen=defaultdict(set)
    for n,r in enumerate(records):
        for key in ('dataset','split','participant','session','parent_recording','derivative'):
            if not str(r.get(key,'')).strip(): errors.append({'row':n,'kind':'missing_identity','field':key})
        dataset=str(r.get('dataset','')).strip(); split=str(r.get('split','')).strip(); participant=str(r.get('participant','')).strip()
        if not dataset or not split: continue
        for level,ident in [('participant',(participant,)),('session',(participant,str(r.get('session','')).strip())),('parent_recording',(str(r.get('parent_recording','')).strip(),)),('derivative',(str(r.get('derivative','')).strip(),))]:
            if all(ident): seen[(dataset,level,ident)].add(split)
    for (dataset,level,ident),splits in seen.items():
        if len(splits)>1 and (level!='participant' or require_participant_disjoint): errors.append({'dataset':dataset,'kind':'cross_split_leakage','level':level,'identity':ident,'splits':sorted(splits)})
    return {'valid':not errors,'errors':errors,'records':len(records),'participant_disjoint_required':require_participant_disjoint}
