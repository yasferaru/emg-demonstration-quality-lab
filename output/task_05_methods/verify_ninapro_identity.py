"""Record DB5 source exercise discrepancy; do not infer how to reconcile."""
from pathlib import Path
import modality_adapters as a
P=Path(__file__).parent/'reader_samples/more'
for f,e in ((1,3),(2,1),(3,2)):
 r=a.ninapro(P/'ninapro_db5.zip','ninapro_db5',f's1/S1_E{f}_A1.mat','emg',count=256);identity=r['metadata']['exercise_identity'];assert identity=={'member_name_exercise':f,'internal_exercise':e,'mismatch':True,'resolution':'preserve both; no semantic reconciliation inferred'}
for mod in ('restimulus','rerepetition'):
 r=a.ninapro(P/'ninapro_db5.zip','ninapro_db5','s1/S1_E1_A1.mat',mod);assert r['signal'].shape==(256,1)
for mod in ('emg','acc','stimulus','repetition'):
 r=a.ninapro(P/'ninapro_db2.zip','ninapro_db2','S1_E3_A1.mat',mod);assert r['metadata']['exercise_identity']['mismatch'] is False and r['metadata']['exercise_identity']['internal_exercise']==3
print('DB5 member/internal exercise discrepancies and DB2 E3 fields preserved')
