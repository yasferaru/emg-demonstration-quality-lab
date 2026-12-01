from pathlib import Path
import hashlib
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more';seq=p/'grabmyo_MotionSequence.txt';assert hashlib.sha256(seq.read_bytes()).hexdigest()=='10e2919838e85e4837fd63ec096deae1a7353ecf53ac033093d64b551018067e'
r=a.grabmyo(p/'grabmyo_trial','Session1/session1_participant1/session1_participant1_gesture10_trial1',seq);m=r['metadata'];assert r['signal'].shape==(256,32) and sum(m['channel_metadata']['structurally_used'])==28 and m['target_availability']['gesture_name']=='Thumb Finger Extension';print('GRABMyo participant 1 session 1 trial 1, gesture 10, 28 used + 4 structural channels verified')
