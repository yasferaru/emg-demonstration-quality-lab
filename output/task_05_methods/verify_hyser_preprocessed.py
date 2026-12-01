"""Check one checksum-matched filtered EMG training recording in each HySER branch."""
import json,pathlib,hashlib
import modality_adapters as a
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
for x in json.loads((P/'reader_samples/more/hyser_preprocessed_fetch.json').read_text()):
 path=R/x['path'];h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 assert h.hexdigest()==x['sha256'];original=path.with_suffix('.hea.original');assert hashlib.sha256(original.read_bytes()).hexdigest()==x['header_sha256']
 source=x['source_recording'];parts=source.split('/');session=parts[1];r=a.hyser_record(path.with_suffix(''),source,count=256)
 assert r['signal'].shape==(256,256) and r['metadata']['sampling_rate_hz']==2048 and len(r['metadata']['channel_metadata']['names'])==256
 print(x['branch'],r['signal'].shape,'valid',int(r['metadata']['validity_masks']['signal'].sum()))
