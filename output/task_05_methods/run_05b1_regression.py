"""Run Task 05B.1 checks without overwriting any historical verification CSV."""
import pathlib,subprocess,os,sys,json,datetime
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1];env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join([str(P/'vendor/mcap_clean'),str(P/'vendor/pytables'),env.get('PYTHONPATH','')]);tests=['verify_outputs.py','verify_05b1_prefix.py','verify_forceband_trials.py','verify_forceband_video.py','verify_emg2pose_mask.py','verify_neuromotor_events.py','verify_reach_modalities.py','verify_putemg_visual.py','verify_putemg_labels.py','verify_putemg_force.py','verify_putemg_identity.py','verify_ninapro_exercises.py','verify_ninapro_identity.py','verify_hyser_pr_label.py','verify_hyser_preprocessed.py','verify_grabmyo_identity.py','verify_emg1_mocap.py','verify_emg1_ego_aux.py','verify_emg1_ego_estimates.py','verify_emg1_8ch_video.py','verify_emg1_stereo_est.py','verify_emg1_ego_raw_chunks.py','verify_emg2qwerty.py']
legacy=['verify_readers.py','verify_more_readers.py','verify_05b1.py']
wrapper='''import pathlib,runpy,sys,tempfile\nold=pathlib.Path.open\nwith tempfile.TemporaryDirectory() as d:\n def safe(self,*args,**kwargs):\n  mode=args[0] if args else kwargs.get('mode','r')\n  if self.name in {'Real_Data_Reader_Verification.csv','Additional_Real_Data_Reader_Verification.csv','Additional_05B1_Verification.csv'} and any(c in mode for c in 'wax+'):\n   return old(pathlib.Path(d)/self.name,*args,**kwargs)\n  return old(self,*args,**kwargs)\n pathlib.Path.open=safe\n runpy.run_path(sys.argv[1],run_name='__main__')\n'''
commands=[('unit tests',[sys.executable,'-m','unittest','discover','-s',str(P),'-p','test_*.py','-v'])]+[(n,[sys.executable,str(P/n)]) for n in tests]+[(n+' (redirect historical output)',[sys.executable,'-c',wrapper,str(P/n)]) for n in legacy]
results=[]
for name,cmd in commands:
 try:
  r=subprocess.run(cmd,cwd=R,env=env,capture_output=True,text=True,timeout=180);item={'name':name,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
 except subprocess.TimeoutExpired as e:item={'name':name,'exit_code':None,'stdout':'','stderr':'timeout after 180s'}
 results.append(item);print(name,'PASS' if item['exit_code']==0 else 'FAIL',flush=True)
(P/'Task_05B1_Regression_Results.json').write_text(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'results':results},indent=2)+'\n')
if any(x['exit_code']!=0 for x in results):raise SystemExit(1)
