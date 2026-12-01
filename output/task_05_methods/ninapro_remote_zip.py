"""Read central directory and one named train ZIP member using HTTP byte ranges."""
import hashlib,io,json,urllib.request,zipfile
from pathlib import Path

class HTTPRange(io.RawIOBase):
 def __init__(self,url,size,etag):
  self.url=url;self.size=size;self.etag=etag;self.pos=0;self.transferred=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  p=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  if p<0:raise ValueError('negative offset')
  self.pos=p;return p
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0:return b''
  start=self.pos;end=start+n-1
  req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}','If-Match':self.etag,'Accept-Encoding':'identity'})
  with urllib.request.urlopen(req,timeout=120) as r:
   if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':raise ValueError('unexpected range response')
   b=r.read(n+1)
  if len(b)!=n:raise IOError('incomplete byte range')
  self.pos+=n;self.transferred+=n;return b

def index(url):
 req=urllib.request.Request(url,method='HEAD',headers={'Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=60) as r:
  size=int(r.headers['Content-Length']);etag=r.headers['ETag']
 f=HTTPRange(url,size,etag)
 with zipfile.ZipFile(f) as z:
  files=[dict(name=i.filename,bytes=i.file_size,compressed_bytes=i.compress_size,crc32=f'{i.CRC:08x}',method=i.compress_type) for i in z.infolist()]
 return {'url':url,'size':size,'etag':etag,'directory_transfer_bytes':f.transferred,'members':files}

if __name__=='__main__':
 import sys
 data=index(sys.argv[1]); print(json.dumps(data,indent=2))

def extract_one(url,member,target,max_uncompressed=300000000):
 """Download only the frozen member; zipfile validates the member CRC at EOF."""
 import os,tempfile
 meta=index(url);matches=[x for x in meta['members'] if x['name']==member]
 if len(matches)!=1 or matches[0]['bytes']>max_uncompressed:raise ValueError('missing, duplicate or oversized member')
 target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
 reader=HTTPRange(url,meta['size'],meta['etag']);digest=hashlib.sha256()
 fd,tmp=tempfile.mkstemp(prefix='.ninapro_',dir=target.parent)
 try:
  with os.fdopen(fd,'wb') as out,zipfile.ZipFile(reader) as z,z.open(member) as src:
   while True:
    chunk=src.read(4*1024*1024)
    if not chunk:break
    digest.update(chunk);out.write(chunk)
  if os.path.getsize(tmp)!=matches[0]['bytes']:raise IOError('unexpected uncompressed length')
  os.replace(tmp,target)
 except BaseException:
  if os.path.exists(tmp):os.unlink(tmp)
  raise
 return {'source':url,'etag':meta['etag'],'archive_size':meta['size'],'member':matches[0],'bytes_transferred':reader.transferred,'sha256_local':digest.hexdigest(),'crc32_verified_at_eof':True,'full_archive_hash_verified':False,'path':str(target)}
