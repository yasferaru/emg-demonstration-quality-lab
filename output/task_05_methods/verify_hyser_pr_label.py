from pathlib import Path
import hashlib
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/hyser_pr_train_label_dynamic.txt';assert hashlib.sha256(p.read_bytes()).hexdigest()=='0ded85465dddcc8a10a455959da3cdfaed0c581efd8cb6821dc24460b0a31705'
r=a.hyser_pr_label(p,'dynamic',1);assert r['label']==1;print('HySER subject01 session1 dynamic raw sample1 class:',r['label'],'label count:',r['metadata']['label_count'])
