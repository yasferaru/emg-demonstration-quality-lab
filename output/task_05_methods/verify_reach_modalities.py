"""Verify three checksum-matched source modalities of one training task."""
import pathlib,hashlib
import modality_adapters as a
p=pathlib.Path(__file__).parent/'reader_samples/more'
for name,fn,side,n,md5 in [('cyberglove','reach_train_cyberglove.csv','motion',18,'b4e4b1fc05448954bc6a5c359b45b6e5'),('vicon','reach_train_vicon.csv','motion',31,'4912e52aea6f453cf8c905873a5c07af'),('tactileglove','reach_train_tactile.csv','tactile',58,'564493a176d8b2bcc7823b0e6d28931d')]:
 f=p/fn;assert hashlib.md5(f.read_bytes()).hexdigest()==md5
 rec=f'sub-01_task-Cyl_acq-{name}_{side}'
 r=a.reach_modal_csv(f,p/f'reach_train_{name}_channels.tsv',p/f'reach_train_{name}_{side}.json',rec,'sub-01')
 assert r['signal'].shape==(256,n) and r['metadata']['sampling_rate_hz']==100 and r['metadata']['task_name']=='Cyl'
 print(name,r['signal'].shape,'finite',r['metadata']['validity_masks']['finite'].sum(),'units',set(r['metadata']['units']))
for name,filename,channels,md5 in [('cometa','../reach.csv',10,'b2707b809af9f2bf2dfacfdfdc245845'),('sessantaquattro','reach_train_sessantaquattro.csv',64,'2a6d825eb7e241a1b524ac8ba6f3e7e4')]:
 f=p/filename;h=hashlib.md5()
 with f.open('rb') as src:
  for block in iter(lambda:src.read(1048576),b''):h.update(block)
 assert h.hexdigest()==md5
 r=a.reach_modal_csv(f,p/f'reach_train_{name}_channels.tsv',p/f'reach_train_{name}_emg.json',f'sub-01_task-Cyl_acq-{name}_emg','sub-01')
 assert r['signal'].shape==(256,channels) and r['metadata']['sampling_rate_hz']==2000 and set(r['metadata']['units'])=={'mV'}
 print(name,r['signal'].shape,'verified')
