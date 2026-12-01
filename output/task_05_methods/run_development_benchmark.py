"""Development-only HySER comparison; validates source hashes before loading."""
import os,time,json,hashlib,pathlib,resource
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,RobustScaler,FunctionTransformer
from sklearn.linear_model import Ridge,ElasticNet
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyRegressor
P=pathlib.Path(__file__).resolve().parent; R=P.parents[1]; H=R/'output/benchmark/hyser_confirmation'; source=json.loads((R/'output/task_04_diagnostics/execution_state.json').read_text())['input_hashes']; manifest=H/'frozen_trial_manifest.csv'
def check(p):
 rel=str(p.relative_to(R)); assert rel in source, f'no historical input hash: {rel}'; assert hashlib.sha256(p.read_bytes()).hexdigest()==source[rel], f'hash mismatch {rel}'
check(manifest); m=pd.read_csv(manifest,dtype=str); m=m[m['split'].isin(['train','validation'])]; assert len(m)==100
xx=[]; yy=[]; meta=[]
for _,r in m.iterrows():
 p=H/'derived'/f"s{r.subject}_d{r.session}_f{r.finger_task}_sample{r['sample']}.npz"; check(p)
 with np.load(p) as a:
  valid=a['valid']; xx.extend(a['X'][valid]); yy.extend(a['y'][valid]); meta.extend([(r['split'],r.subject,r.session,int(r.finger_task))]*int(valid.sum()))
X=np.asarray(xx); Y=np.asarray(yy); M=pd.DataFrame(meta,columns=['split','subject','session','task']); tr=M['split'].eq('train').to_numpy(); va=~tr; assert tr.sum()==7920 and va.sum()==1980
# Parameters specified before this run; no claims of independent selection.
class QuantileClip:
 def fit(self,X,y=None): self.lo=np.quantile(X,.005,axis=0);self.hi=np.quantile(X,.995,axis=0);return self
 def transform(self,X): return np.clip(X,self.lo,self.hi)
 def fit_transform(self,X,y=None): return self.fit(X,y).transform(X)
models={'mean':DummyRegressor(strategy='mean'),'standard_ridge':make_pipeline(StandardScaler(),Ridge(alpha=1000)), 'robust_ridge':make_pipeline(RobustScaler(),Ridge(alpha=1000)), 'clipped_ridge':make_pipeline(QuantileClip(),StandardScaler(),Ridge(alpha=1000)), 'low_variance_ridge':make_pipeline(VarianceThreshold(threshold=1e-12),StandardScaler(),Ridge(alpha=1000)), 'pca16_ridge':make_pipeline(StandardScaler(),PCA(n_components=16,svd_solver='randomized',random_state=42),Ridge(alpha=1000))}
rows=[]; profiles=[]
for name,model in models.items():
 t=time.perf_counter();model.fit(X[tr],Y[tr]);train=time.perf_counter()-t;t=time.perf_counter();pred=model.predict(X[va]);lat=time.perf_counter()-t
 err=abs(pred-Y[va]); instructed=err[np.arange(va.sum()),M.loc[va,'task'].to_numpy()-1]; rows.append({'method':name,'dataset':'HySER 2.0.0','split':'previously exposed validation 17-18; development only','training_subjects':'01-08','validation_subjects':'17-18','n_train':int(tr.sum()),'n_validation':int(va.sum()),'metric':'instructed finger MAE, sensor V','mae_instructed_V':float(instructed.mean()),'mae_all_V':float(err.mean()),'prediction_sd_V':float(pred.std()),'target_sd_V':float(Y[va].std()),'input':'250 ms EMG MAV and RMS','force_history':False,'task_label_input':False,'target_definition':'contemporaneous sensor voltage, not physical force','selection':'fixed exploratory parameters; no independent validation'})
 profiles.append({'method':name,'training_seconds':train,'inference_seconds_total':lat,'validation_windows':int(va.sum()),'process_maxrss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
pd.DataFrame(rows).to_csv(P/'Benchmark_Results.csv',index=False);pd.DataFrame(profiles).to_csv(P/'Computational_Profile.csv',index=False);pd.DataFrame(rows).to_csv(P/'Preprocessing_Comparison.csv',index=False)
sc=StandardScaler().fit(X[tr]); z=sc.transform(X[va]); shift=[]
for (sub,ses),g in M[va].groupby(['subject','session']):
 ix=np.flatnonzero((M.loc[va,'subject'].to_numpy()==sub)&(M.loc[va,'session'].to_numpy()==ses)); shift.append({'participant':sub,'session':ses,'n':len(ix),'max_abs_z':float(np.max(abs(z[ix]))),'p99_abs_z':float(np.quantile(abs(z[ix]),.99)),'windows_abs_z_gt_10':int(np.sum(np.max(abs(z[ix]),axis=1)>10))})
pd.DataFrame(shift).to_csv(P/'Distribution_Shift_Benchmark.csv',index=False)
pd.DataFrame({'feature':np.arange(X.shape[1]),'channel':np.arange(X.shape[1])%256,'training_variance':sc.var_,'validation_max_abs_z':np.max(abs(z),axis=0),'validation_p99_abs_z':np.quantile(abs(z),.99,axis=0)}).to_csv(P/'Extrapolation_Diagnostics.csv',index=False)
(P/'benchmark_manifest.json').write_text(json.dumps({'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'verified_derived_count':len(m),'n_train':int(tr.sum()),'n_validation':int(va.sum()),'seed':42,'exposure':'development only, validation previously inspected; no confirmation records read','parameter_selection':'fixed exploratory only; no fresh tuning or evaluation','force_history':False,'task_label_input':False,'temporal_context':'250 ms','horizon':'same window','preprocessing_causality':'release filter phase unknown','calibration':'unknown','checkpoint':'none','code_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
print(pd.DataFrame(rows)[['method','mae_instructed_V']].to_string(index=False))
