"""Capture legacy verifier outputs away from the canonical records."""
import pathlib,runpy,sys,tempfile,shutil
P=pathlib.Path(__file__).resolve().parent; old=pathlib.Path.open
names={'Real_Data_Reader_Verification.csv','Additional_Real_Data_Reader_Verification.csv','Additional_05B1_Verification.csv'}
with tempfile.TemporaryDirectory() as tmp:
 def safe(self,*args,**kwargs):
  mode=args[0] if args else kwargs.get('mode','r')
  if self.name in names and any(c in mode for c in 'wax+'):return old(pathlib.Path(tmp)/self.name,*args,**kwargs)
  return old(self,*args,**kwargs)
 pathlib.Path.open=safe
 try:
  runpy.run_path(sys.argv[1],run_name='__main__')
 finally:pathlib.Path.open=old
 for source in pathlib.Path(tmp).iterdir():shutil.copy2(source,P/'final_audit'/source.name)
