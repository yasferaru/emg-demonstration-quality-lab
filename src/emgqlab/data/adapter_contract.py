"""Uniform metadata contract for source-specific adapter outputs.

None means unknown or unavailable, never zero or a negative finding. Known
source-specific values win; this layer does not infer physical calibration,
parent identity, synchronization, quality labels or checksum validity.
"""
from functools import wraps
from inspect import signature
from pathlib import Path

CONTRACT_FIELDS=('dataset','recording','parent_recording','participant','session','task_id','trial_id','duration_seconds','modality_availability','raw_digital_representation','stored_quantization','gains','baselines','physical_conversion','units','sampling_rate_hz','channel_metadata','electrode_configuration','timestamps','target_availability','validity_masks','calibration_limitations','synchronization_limitations','provenance')

def metadata_contract(function,dataset_hint=None):
 sig=signature(function)
 @wraps(function)
 def wrapped(*args,**kwargs):
  bound=sig.bind(*args,**kwargs);bound.apply_defaults();out=function(*args,**kwargs)
  if not isinstance(out,dict):raise TypeError('source-specific adapter must return a mapping')
  meta=out.setdefault('metadata',{})
  if not isinstance(meta,dict):raise TypeError('adapter metadata must be a mapping')
  params=bound.arguments
  defaults={k:None for k in CONTRACT_FIELDS}
  defaults.update(dataset=params.get('dataset',dataset_hint),recording=params.get('recording'),parent_recording=params.get('parent'),participant=params.get('participant'),session=params.get('session'),calibration_limitations='Unknown unless explicitly established in source metadata',synchronization_limitations='Unknown unless independently established')
  paths={key:str(value) for key,value in params.items() if value is not None and (key=='path' or key.endswith('_path')) and isinstance(value,(str,Path))}
  defaults['provenance']={'input_paths':paths,'checksums':'not checked by metadata wrapper; see source-specific verifier'} if paths else {'input_paths':{},'checksums':'unknown; caller supplied an in-memory message'}
  for key,value in defaults.items():meta.setdefault(key,value)
  return out
 return wrapped
