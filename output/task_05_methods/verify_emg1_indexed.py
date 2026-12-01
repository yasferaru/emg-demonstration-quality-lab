import io,requests
from mcap.reader import SeekingReader
class Remote(io.RawIOBase):
 def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.total=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  return self.pos
 def readinto(self,b):
  v=self.read(len(b)); b[:len(v)]=v; return len(v)
 def read(self,n=-1):
  if n<0: raise ValueError('unbounded read')
  if n==0:return b''
  if self.total+n>32*1024*1024:raise ValueError('32 MiB budget exceeded')
  end=min(self.pos+n,self.size)-1
  if end<self.pos:return b''
  r=requests.get(self.url,headers={'Range':f'bytes={self.pos}-{end}'},timeout=30);r.raise_for_status();assert r.headers.get('ETag','').strip(chr(34))=='7983bc85c1c58ac9d4474a71289743ce-129';assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {self.pos}-{end}/'),(r.status_code,r.headers.get('Content-Range'))
  self.pos+=len(r.content);self.total+=len(r.content);return r.content
url='https://pub-b29550bc5a1c44e08e91624ebf1cb243.r2.dev/v1.0.1/raw/egox-005/20260929/20260929_egox-005_060356_c7c94f56.mcap'
raw=Remote(url,8645915579);f=io.BufferedReader(raw,buffer_size=1048576);r=SeekingReader(f,record_size_limit=16*1024*1024)
schema,channel,message=next(r.iter_messages(topics=['/mudra/wristband_left/emg'],log_time_order=False))
import json,pathlib
import modality_adapters as adapters
parsed=adapters.emg1_raw_mudra_sample({'schema_name':schema.name,'message_encoding':channel.message_encoding,'topic':channel.topic,'data':message.data})
value=json.loads(message.data)
assert parsed['signal'].shape==(3,) and parsed['metadata']['validity_masks']['finite'].all()
assert schema.name=='mudra.Sample' and len(value['v'])==3 and all(x in value for x in ('t_host_ns','t_mono_ns','t_dev','pkg_seq'))
record={'source_url':url,'object_size':8645915579,'expected_etag':'7983bc85c1c58ac9d4474a71289743ce-129','bytes_transferred':raw.total,'recording':'20260929_egox-005_060356_c7c94f56','topic':channel.topic,'schema':schema.name,'log_time_ns':message.log_time,'publish_time_ns':message.publish_time,'payload':value}
pathlib.Path('output/task_05_methods/reader_samples/more/emg1_raw_emg_message.json').write_text(json.dumps(record,indent=2)+'\n')
print('verified bounded message',raw.total,value)
