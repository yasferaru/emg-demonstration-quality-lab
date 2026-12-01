"""Verify already-audited training files; event tables include full source labels."""
from pathlib import Path
import modality_adapters as a
P=Path(__file__).parent/'reader_samples/more'
items=[('wrist','3c22a274be7fb202f0ccc8b52aed8840022db868bf1be1cf1ac0d500609d29d6',('stages',)),('discrete_gestures','a0c078f3899f6f680d92f4af4dc208b7f164b84f90191a7fa11799db8b539ac9',('stages','prompts')),('handwriting','485855c51f44623fdf63dbb2f19c65ee02f1abea89a68ba0e5b1d0a4f458e603',('stages','prompts'))]
for branch,sha,tables in items:
 p=P/f'generic_neuromotor_{branch}.hdf5'
 for table in tables:
  r=a.neuromotor_events(p,branch,table,sha);frame=r['events'];assert len(frame)>0
  assert 'name' in frame.columns if table=='stages' else ('time' in frame.columns if branch=='discrete_gestures' else 'prompt' in frame.columns)
  print(branch,table,len(frame),list(frame.columns))
