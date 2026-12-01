"""DB2 subject 1 training: MAT selected variables materialized, returned slices bounded."""
from pathlib import Path
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/ninapro_db2.zip'
for member,mod,shape in [('S1_E3_A1.mat','force',(256,6)),('S1_E3_A1.mat','activation',(256,6)),('S1_E1_A1.mat','inclin',(256,2)),('S1_E1_A1.mat','restimulus',(256,1)),('S1_E1_A1.mat','rerepetition',(256,1))]:
 r=a.ninapro(p,'ninapro_db2',member,mod);assert r['signal'].shape==shape and r['metadata']['participant']=='1' and r['metadata']['validity_masks'][mod].all()
r=a.ninapro_db2_forcecal(p,'S1_E3_A1.mat');assert r['signal'].shape==(2,6) and r['metadata']['exercise']==3 and r['metadata']['validity_masks']['finite'].all()
print('DB2 train selected variables and calibration metadata verified')
