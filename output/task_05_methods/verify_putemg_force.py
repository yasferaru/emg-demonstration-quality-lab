from pathlib import Path
import hashlib
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/putemg.hdf5';assert hashlib.sha256(p.read_bytes()).hexdigest()=='dffa2be4d06d9054fac2f349ae22e70ce18afd755574f2a9c668601fdc067dbf'
r=a.putemg_force_fields(p,'emg_force-03-bias-2018-05-11-11-20-41-581','03');assert len(r['modalities'])==15 and all(x.shape==(256,) for x in r['modalities'].values());assert all(x.all() for x in r['metadata']['validity_masks'].values());print('11 force-named and 4 trajectory-named fields; units and physical meaning unknown')
