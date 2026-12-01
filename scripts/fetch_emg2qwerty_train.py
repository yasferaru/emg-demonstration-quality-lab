"""Stream a fixed gzip prefix to recover one previously audited generic-training member.

Prior validation member is skipped by tar streaming; its signal and targets are not inspected.
"""
import csv,hashlib,tarfile,subprocess,pathlib,json,os
from emgqlab.paths import LEGACY_OUTPUT_DIR, READER_SAMPLES_DIR
S=READER_SAMPLES_DIR;target='2020-08-13-1597355141-keystrokes';expected='93873883e9c66d725cb74372ed59ef86f9a26263ac823c0581d85e791939f564'
rows=list(csv.DictReader((LEGACY_OUTPUT_DIR/'acquisition/split_freeze_emg2qwerty_task01.csv').open()));assert any(x['session']==target and x['configuration']=='generic' and x['split']=='train' for x in rows)
url='https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz';limit=512*1024*1024
q=subprocess.Popen(['curl','-fLsS','--max-time','300','--range',f'0-{limit-1}',url],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
class Limited:
 def __init__(self,src):self.src=src;self.n=0
 def read(self,n=-1):
  if n<0 or self.n+n>limit:raise ValueError('compressed byte budget exceeded')
  b=self.src.read(n);self.n+=len(b);return b
src=Limited(q.stdout);dest=S/'more/emg2qwerty_train.hdf5';tmp=dest.with_suffix('.part');skipped=[]
try:
 with tarfile.open(fileobj=src,mode='r|gz') as tar:
  found=False
  for member in tar:
   if not member.isfile() or not member.name.endswith('.hdf5'):continue
   name=pathlib.PurePosixPath(member.name).name[:-5]
   if name!=target:skipped.append({'name':name,'payload':'skipped, not inspected'});continue
   if member.size!=156711448:raise ValueError('unexpected member length')
   h=hashlib.sha256()
   with tar.extractfile(member) as inp,tmp.open('wb') as out:
    for block in iter(lambda:inp.read(1048576),b''):h.update(block);out.write(block)
   if h.hexdigest()!=expected:raise ValueError('member hash differs from prior training audit')
   os.replace(tmp,dest);found=True;break
  if not found:raise ValueError('training member absent within byte budget')
finally:
 q.terminate()
 try:q.wait(timeout=5)
 except subprocess.TimeoutExpired:q.kill();q.wait()
 if tmp.exists():tmp.unlink()
metadata={'source_url':url,'recording':target,'role':'generic training per frozen manifest','member_sha256_local':expected,'member_size':dest.stat().st_size,'compressed_bytes_consumed':src.n,'skipped_members':skipped,'limitation':'archive prefix traversed sequentially; skipped validation payload not interpreted; member hash agrees prior local audit, not publisher checksum'}
(S/'more/emg2qwerty_train_fetch.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata))
