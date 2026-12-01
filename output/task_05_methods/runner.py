"""Execute ready automated queue items; preserve evidence and never infer completion from file existence."""
import json, pathlib, subprocess, time, datetime, os, sys
P=pathlib.Path(__file__).resolve().parent; ROOT=P.parents[1]; Q=P/'task_queue.json'; LOG=P/'runner_logs'; LOG.mkdir(exist_ok=True)
def save(q):
 t=Q.with_suffix('.tmp');t.write_text(json.dumps(q,indent=2)+'\n');t.replace(Q)
def run():
 q=json.loads(Q.read_text()); items=q['items']; lookup={x['id']:x for x in items}
 for item in items:
  if item['status']=='RUNNING': item['status']='RETRY_REQUIRED';item['blocker_details']='Previous execution interrupted'
 save(q)
 for item in items:
  if item['status'] not in ('PENDING','RETRY_REQUIRED') or not item.get('command'): continue
  if not all(lookup[d]['status']=='VERIFIED_COMPLETE' for d in item['dependencies']): continue
  if item['attempt_count']>=item.get('max_attempts',2): continue
  item['status']='RUNNING';item['attempt_count']+=1;save(q); start=time.monotonic()
  try:
   proc=subprocess.run(item['command'],cwd=ROOT,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=item.get('timeout_seconds',600)); code=proc.returncode; out=proc.stdout;err=proc.stderr
  except subprocess.TimeoutExpired as e: code=124;out=str(e.stdout or '');err='timeout: '+str(e)
  elapsed=time.monotonic()-start; stem=f"{item['id']}_{item['attempt_count']}"; (LOG/(stem+'.stdout')).write_text(out);(LOG/(stem+'.stderr')).write_text(err)
  missing=[p for p in item['expected_output_files'] if not (ROOT/p).exists()]
  item['evidence_of_completion']={'exit_status':code,'runtime_seconds':elapsed,'stdout':str((LOG/(stem+'.stdout')).relative_to(ROOT)),'stderr':str((LOG/(stem+'.stderr')).relative_to(ROOT)),'missing_outputs':missing,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
  item['status']='VERIFIED_COMPLETE' if code==0 and not missing else 'RETRY_REQUIRED'; item['blocker_details']='' if item['status']=='VERIFIED_COMPLETE' else 'Command failed or expected output absent; inspect logs';save(q)
 counts={s:sum(i['status']==s for i in items) for s in ['PENDING','RUNNING','VERIFIED_COMPLETE','RETRY_REQUIRED','BLOCKED_EXTERNAL']}; (P/'completion_report.json').write_text(json.dumps({'counts':counts,'items':[{'id':i['id'],'status':i['status'],'blocker':i['blocker_details']} for i in items]},indent=2)+'\n'); print(json.dumps(counts))
if __name__=='__main__':run()
