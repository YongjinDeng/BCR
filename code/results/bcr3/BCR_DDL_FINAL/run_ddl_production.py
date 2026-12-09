from __future__ import annotations
import os,sys,json,time,gc,hashlib
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import numpy as np,pandas as pd,nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
ROOT=PATHS.archive_root; OUT=PATHS.ddl_final_output
SRC=PATHS.source_tree_root/'results'/'bcr3'/'BCR_FINAL_13'; C2=PATHS.closure_v2_root
W2=PATHS.w2_root; CD2=PATHS.core_dose_02_root
sys.path.insert(0,str(SRC)); import run_final13_observed as obs
EDGES=np.array([-10,-5,-2,0,2,4,6,8,10,15,20,30,40],float)
BANDS=['(-inf,-10]','(-10,-5]','(-5,-2]','(-2,0]','(0,2]','(2,4]','(4,6]','(6,8]','(8,10]','(10,15]','(15,20]','(20,30]','(30,40]','(40,+inf)']
def log(s):
 t=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {s}';print(t,flush=True)
 with (OUT/'ddl_production.log').open('a',encoding='utf-8') as f:f.write(t+'\n')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def writecsv(p,d):
 t=Path(str(p)+'.tmp');d.to_csv(t,index=False);t.replace(p)
atomic_csv=writecsv
def writejson(p,d):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x: x.item() if hasattr(x,'item') else str(x)),encoding='utf-8');t.replace(p)
def bi_fn(sd,edges=EDGES):return np.searchsorted(edges,np.asarray(sd),side='left').astype(np.int8)
def req2(rx,n,ab=2):
 return float(rx)*(float(rx)/float(n)+ab)/(2+ab) if np.isfinite(rx) and np.isfinite(n) and n>0 else np.nan
def loadsets():
 h=pd.read_csv(SRC/'historical_unit_sets.csv')
 low=set(map(tuple,h.loc[h['set']=='LOW_LOCAL_1009',['patient_id','dkt_region']].astype(int).to_numpy()))
 high=set(map(tuple,h.loc[h['set']=='HIGH_EXPOSURE_36',['patient_id','dkt_region']].astype(int).to_numpy()))
 sh=pd.read_csv(C2/'shifted_unit_exposures_all_states_corrected.csv',usecols=['patient_id','dkt_region','state','is_low_1009','TRK_585_EQD2_Gy','GEO_585_EQD2_Gy'])
 sh=sh[sh.is_low_1009.eq(1)];g=sh.groupby(['patient_id','dkt_region']).agg(states=('state','nunique'),t=('TRK_585_EQD2_Gy','count'),g=('GEO_585_EQD2_Gy','count'))
 common={tuple(map(int,k)) for k,r in g.iterrows() if r.states==13 and r.t==13 and r.g==13}
 env=pd.read_csv(C2/'envelope_mask_reconciliation.csv'); envp=set(env.loc[env.status_reconciled=='PRESENT','patient_id'].astype(int))
 sens={x for x in low if x[0] in envp}
 if (len(low),len(common),len(sens))!=(1009,1005,982):raise RuntimeError(f'fixed-set check failed {len(low)}/{len(common)}/{len(sens)}')
 return low,high,common,sens,envp
def atlas_masks(wimg,dkt):
 at=ROOT/'atlas'/'dsi_studio'/'dsi_studio_win'/'atlas'/'human'
 tissue=np.rint(np.asarray(resample_from_to(nib.load(str(at/'FreeSurferDKT_Tissue.nii.gz')),(wimg.shape[:3],wimg.affine),order=0,mode='constant',cval=0).dataobj)).astype(np.int16)
 subt=np.rint(np.asarray(resample_from_to(nib.load(str(at/'FreeSurferDKT_Subcortical.nii.gz')),(wimg.shape[:3],wimg.affine),order=0,mode='constant',cval=0).dataobj)).astype(np.int16)
 return (dkt>0)|(tissue>0)|(subt>0),tissue,subt
def patient_curve(eq,valid,lesion,atlas,wm,sd,voxelvol,pid,rx,nfx):
 sup=atlas&valid&(~lesion)&np.isfinite(eq); wmsp=(wm>=.5)&sup; oth=sup&~wmsp
 hasdist=bool(np.isfinite(sd).any());idx=bi_fn(sd).ravel() if hasdist else np.full(eq.size,-1,np.int8);dose=eq.ravel().astype(np.float64);n=len(BANDS)
 def get(mask):
  ii=np.flatnonzero(mask.ravel()&(idx>=0)); cnt=np.bincount(idx[ii],minlength=n) if hasdist else np.zeros(n,dtype=int);vol=cnt*voxelvol
  sm=np.bincount(idx[ii],weights=dose[ii]*voxelvol,minlength=n)
  return cnt,vol,np.divide(sm,vol,out=np.full(n,np.nan),where=vol>0) if hasdist else np.full(n,np.nan)
 c,v,m=get(sup);cw,vw,mw=get(wmsp);co,vo,mo=get(oth)
 mean=float(np.mean(dose[sup.ravel()])) if sup.any() else np.nan
 rows=[]
 for b in range(n):
  rows.append(dict(patient_id=pid,band_index=b,distance_band=BANDS[b],lower_mm=(-np.inf if b==0 else EDGES[b-1]),upper_mm=(np.inf if b==n-1 else EDGES[b]),mu_EQD2_Gy=m[b],brain_voxels=int(c[b]),brain_volume_mm3=float(v[b]),mu_W05_EQD2_Gy=mw[b],W05_voxels=int(cw[b]),mu_other_atlas_EQD2_Gy=mo[b],other_voxels=int(co[b]),whole_atlas_mean_EQD2_Gy=mean,Rx_physical_Gy=rx,nfx_planned=nfx,Rx_EQD2_ab2_Gy=req2(rx,nfx,2),Rx_EQD2_ab3_Gy=req2(rx,nfx,3),support_voxels=int(sup.sum())))
 return idx,rows,m,mw,mo
def patient_do(pid,assets,atlas,low,high,common,sens,envp,cp):
 uf=cp/f'p{pid:03d}_units.csv';bf=cp/f'p{pid:03d}_bands.csv';cf=cp/f'p{pid:03d}_curve.csv'
 if uf.exists() and bf.exists() and cf.exists():
  rf=cp/f'p{pid:03d}_runtime.json'
  if not rf.exists():writejson(rf,dict(pid=int(pid),seconds=None,runtime_status='outputs_committed_before_runtime_metadata_fix',n_units=len(pd.read_csv(uf)),n_band_rows=len(pd.read_csv(bf))))
  return
 t0=time.time();im,phys,eq,lesion,valid,nfx,rx,src=obs.load_dose(pid)
 wimg,W,roiids,dkt,pwm,tf,cats,shellcache,wids,trk,geo,weight,vmap=assets
 if tuple(im.shape[:3])!=tuple(W.shape) or not np.allclose(im.affine,wimg.affine,atol=1e-5,rtol=0):raise RuntimeError(f'grid mismatch patient {pid}')
 valid=np.asarray(valid,bool)&np.isfinite(phys)&np.isfinite(eq);lesion=np.asarray(lesion,bool);env=valid&(phys>=.95*rx);ne=int(env.sum())
 spacing=tuple(map(float,im.header.get_zooms()[:3]))
 if ne:
  d_out=distance_transform_edt(~env,sampling=spacing)-.5*min(spacing);d_in=-(distance_transform_edt(env,sampling=spacing)-.5*min(spacing));sd=np.where(env,d_in,d_out).astype(np.float32);del d_out,d_in
 else:sd=np.full(phys.shape,np.nan,np.float32)
 vm=float(abs(np.linalg.det(wimg.affine[:3,:3])));pwm=np.asarray(pwm,np.float32)
 bidx,cr,mu,muw,muo=patient_curve(eq,valid,lesion,atlas,pwm,sd,vm,pid,rx,nfx)
 Wf=W.ravel();omega=Wf&valid.ravel()&(~lesion.ravel())
 trkreg,_=obs.composite(trk,weight,Wf,omega,omega.size);georeg,_=obs.composite(geo,weight,Wf,omega,omega.size)
 iso=obs.make_iso(trkreg,dkt,roiids,Wf,omega,shellcache,wids,None)
 ve_weight={e:weight[e]*vmap[e] for e in weight if e in vmap}; geove,_=obs.composite(geo,ve_weight,Wf,omega,omega.size)
 maps={'TRK585':trkreg,'GEO585_HIST':georeg,'GEO585_VE':geove,'GISO585':iso}
 regfile=W2/'patients'/f'{pid:03d}'/'region_exposures.csv'
 if regfile.exists():wr=pd.read_csv(regfile)
 else:
  wr=pd.read_csv(W2/'W2_REGION_EXPOSURES.csv');wr=wr[wr.patient_id.astype(int).eq(int(pid))]
 wr=wr[wr.status.eq('PASS')]
 rows=[];bands=[];eqf=eq.ravel().astype(float);bflat=bidx.ravel()
 for z in cr:z['envelope_status']='PRESENT' if ne else 'NO_95PCT_RX_VOXELS'
 for rr in wr.itertuples():
  r=int(rr.dkt_region);key=(pid,r);u=dict(patient_id=pid,dkt_region=r,L_physical_Gy=float(rr.L_physical_Gy),W2_N_lin_EQD2_Gy=float(rr.N_lin_EQD2_Gy),low_local_1009=key in low,historical_TRK_high_36=key in high,fixed_TRK_GEO_1005=key in common,envelope_status='PRESENT' if ne else 'NO_95PCT_RX_VOXELS',envelope_voxels=ne,Rx_physical_Gy=rx,nfx_planned=nfx,Rx_EQD2_ab2_Gy=req2(rx,nfx,2),dose_source=src)
  vals={}
  for kn,km in maps.items():
   if r not in km:u.update({kn+'_status':'MISSING_KERNEL_SUPPORT',kn+'_N_EQD2_Gy':np.nan,kn+'_N_tilde_EQD2_Gy':np.nan,kn+'_epsilon_EQD2_Gy':np.nan,kn+'_kernel_mass':np.nan,kn+'_m_band_sum_error':np.nan});continue
   ids,kw,den,mratio=km[r];ids=np.asarray(ids,np.int64);kw=np.asarray(kw,float);N=float(np.dot(kw,eqf[ids]));mass=np.bincount(bflat[ids],weights=kw,minlength=len(BANDS)).astype(float) if ne else np.zeros(len(BANDS),float);unassigned=float(kw.sum()) if not ne else 0.
   miss=[b for b in range(len(BANDS)) if mass[b]>1e-12 and not np.isfinite(mu[b])]
   nt=np.nan if miss else float(np.dot(mass,np.nan_to_num(mu,nan=0)));eps=N-nt if np.isfinite(nt) else np.nan
   stat='NO_ENVELOPE_DISTANCE_UNDEFINED' if not ne else ('UNDEFINED_NONZERO_MASS_WITHOUT_BRAIN_DOSE_BAND' if miss else 'OK')
   if not ne: nt=np.nan;eps=np.nan
   u.update({kn+'_status':stat,kn+'_N_EQD2_Gy':N,kn+'_N_tilde_EQD2_Gy':nt,kn+'_epsilon_EQD2_Gy':eps,kn+'_kernel_mass':float(kw.sum()),kn+'_distance_unassigned_mass':unassigned,kn+'_support_ratio':float(mratio),kn+'_m_band_sum_error':float(mass.sum()+unassigned-kw.sum()),kn+'_missing_mu_bands':'|'.join(map(str,miss))})
   vals[kn]=(mass,N,nt,eps)
   for b,x in enumerate(mass):
    bands.append(dict(patient_id=pid,dkt_region=r,kernel=kn,band_index=b,distance_band=BANDS[b],kernel_mass=float(x),distance_unassigned_mass=unassigned,mu_EQD2_Gy=float(mu[b]) if np.isfinite(mu[b]) else np.nan,contribution_EQD2_Gy=float(x*mu[b]) if x>0 and np.isfinite(mu[b]) else np.nan,mu_W05_EQD2_Gy=float(muw[b]) if np.isfinite(muw[b]) else np.nan,mu_other_atlas_EQD2_Gy=float(muo[b]) if np.isfinite(muo[b]) else np.nan,low_local_1009=key in low,historical_TRK_high_36=key in high,fixed_TRK_GEO_1005=key in common))
  for comp,other in [('GEO585_HIST','GEO585_HIST'),('GISO585','GISO585'),('GEO585_VE','GEO585_VE')]:
   if 'TRK585' in vals and other in vals:
    u['delta_TRK_minus_'+comp+'_Gy']=vals['TRK585'][1]-vals[other][1];u['delta_tilde_TRK_minus_'+comp+'_Gy']=vals['TRK585'][2]-vals[other][2] if np.isfinite(vals['TRK585'][2]) and np.isfinite(vals[other][2]) else np.nan;u['delta_epsilon_TRK_minus_'+comp+'_Gy']=u['delta_TRK_minus_'+comp+'_Gy']-u['delta_tilde_TRK_minus_'+comp+'_Gy'] if np.isfinite(u['delta_tilde_TRK_minus_'+comp+'_Gy']) else np.nan
  if 'TRK585' in vals:u['TRK_recomputed_minus_W2_Gy']=vals['TRK585'][1]-float(rr.N_lin_EQD2_Gy)
  rows.append(u)
 atomic_csv(uf,pd.DataFrame(rows));atomic_csv(bf,pd.DataFrame(bands));atomic_csv(cf,pd.DataFrame(cr))
 writejson(cp/f'p{pid:03d}_runtime.json',dict(pid=pid,seconds=time.time()-t0,n_units=len(rows),n_band_rows=len(bands),envelope_voxels=ne,dose_source=src))
 log(f'patient {pid} complete units={len(rows)} bands={len(bands)} env={ne} sec={time.time()-t0:.1f}')

def r2_equal(q,y,p):
 q=q[[y,p,'patient_id']].dropna()
 if q.empty:return np.nan
 z=q.groupby('patient_id').apply(lambda g:pd.Series({'my':g[y].mean(),'my2':np.mean(g[y].to_numpy()**2),'mse':np.mean((g[y]-g[p])**2),'mae':np.mean(np.abs(g[y]-g[p]))}))
 mean=z.my.mean();den=np.mean(z.my2-2*mean*z.my+mean**2)
 return float(1-z.mse.mean()/den) if den>1e-15 else np.nan
def metrics(q,y,p):
 q=q[[y,p,'patient_id']].dropna()
 if q.empty:return dict(n_units=0,n_patients=0,R2=np.nan,MAE=np.nan,RMSE=np.nan,Q90=np.nan,Q95=np.nan)
 z=q.groupby('patient_id').apply(lambda g:pd.Series({'my':g[y].mean(),'my2':np.mean(g[y].to_numpy()**2),'mse':np.mean((g[y]-g[p])**2),'mae':np.mean(np.abs(g[y]-g[p]))}))
 mean=z.my.mean();den=np.mean(z.my2-2*mean*z.my+mean**2);r=float(1-z.mse.mean()/den) if den>1e-15 else np.nan
 ae=q.assign(ae=np.abs(q[y]-q[p])).groupby('patient_id').ae
 return dict(n_units=len(q),n_patients=q.patient_id.nunique(),R2=r,MAE=float(z.mae.mean()),RMSE=float(np.sqrt(z.mse.mean())),Q90=float(np.median([v.quantile(.9) for _,v in ae])),Q95=float(np.median([v.quantile(.95) for _,v in ae])))
def boot(q,y,p,seed=20261206,B=10000):
 q=q[[y,p,'patient_id']].dropna();ids=sorted(q.patient_id.unique())
 if len(ids)<2:return dict(bootstrap_B=B,ci_R2_low=np.nan,ci_R2_high=np.nan,ci_MAE_low=np.nan,ci_MAE_high=np.nan)
 st=[]
 for pid in ids:
  g=q[q.patient_id==pid];a=g[y].to_numpy(float);b=g[p].to_numpy(float);st.append([a.mean(),np.mean(a*a),np.mean((a-b)**2),np.mean(np.abs(a-b))])
 a=np.asarray(st);rng=np.random.default_rng(seed);ix=rng.integers(0,len(ids),(B,len(ids)));sy=a[ix,0].mean(1);sy2=a[ix,1].mean(1);se=a[ix,2].mean(1);ma=a[ix,3].mean(1);den=sy2-sy**2;r=np.where(den>1e-15,1-se/den,np.nan)
 return dict(bootstrap_B=B,ci_R2_low=float(np.nanquantile(r,.025)),ci_R2_high=float(np.nanquantile(r,.975)),ci_MAE_low=float(np.quantile(ma,.025)),ci_MAE_high=float(np.quantile(ma,.975)))

def main():
 OUT.mkdir(parents=True,exist_ok=True);cp=OUT/'patient_checkpoints';cp.mkdir(exist_ok=True);t0=time.time()
 log('Loading frozen W05, atlas, kernels and existing mapped dose assets')
 assets=obs.load_assets();wimg,W,roiids,dkt,pwm,tf,cats,shellcache,wids,trk,geo,weight,vmap=assets;atlas,tissue,subt=atlas_masks(wimg,dkt)
 w=pd.read_csv(W2/'W2_REGION_EXPOSURES.csv');w=w[(w.status=='PASS')&np.isfinite(w.N_lin_EQD2_Gy)];pids=sorted(w.patient_id.astype(int).unique())
 low,high,common,sens,envp=loadsets();log(f'fixed low={len(low)} common={len(common)} envelope-low={len(sens)} patients={len(pids)} W2 rows={len(w)} atlas support={int(atlas.sum())}')
 writejson(OUT/'DDL_run_manifest.json',dict(started=time.strftime('%Y-%m-%d %H:%M:%S'),spec_sha256=sha(OUT/'DDL_SPEC.md'),script_sha256=sha(__file__),patients=len(pids),w2_pass_cells=len(w),low_fixed=len(low),perturbation_common=len(common),envelope_low=len(sens),atlas_voxels=int(atlas.sum()),Y_accessed=False))
 for pid in pids:patient_do(pid,assets,atlas,low,high,common,sens,envp,cp)
 units=pd.concat([pd.read_csv(p) for p in sorted(cp.glob('p*_units.csv'))],ignore_index=True);bands=pd.concat([pd.read_csv(p) for p in sorted(cp.glob('p*_bands.csv'))],ignore_index=True);curves=pd.concat([pd.read_csv(p) for p in sorted(cp.glob('p*_curve.csv'))],ignore_index=True)
 unitkeys=list(zip(units.patient_id.astype(int),units.dkt_region.astype(int)))
 units['set_ALL_W2_4147']=True;units['set_LOW_1009']=[k in low for k in unitkeys];units['set_PRIMARY_1005']=[k in common and k[0] in envp for k in unitkeys];units['set_SENSITIVITY_982']=[k in sens for k in unitkeys];units['set_HIGH_TRK_36']=[k in high for k in unitkeys]
 units['three_kernel_DDL_valid']=units[['TRK585_status','GEO585_HIST_status','GISO585_status']].eq('OK').all(axis=1)
 for c in ['set_ALL_W2_4147','set_LOW_1009','set_PRIMARY_1005','set_SENSITIVITY_982','set_HIGH_TRK_36']:units[c]=units[c].astype(bool)&units.three_kernel_DDL_valid
 atomic_csv(OUT/'DDL_UNIT_RECONSTRUCTION.csv',units);atomic_csv(OUT/'DDL_UNIT_BAND_MASS_DOSE.csv',bands);atomic_csv(OUT/'DDL_PATIENT_DISTANCE_CURVES.csv',curves)
 # Mandatory numerical closure checks.
 checks=[]
 for kn in ['TRK585','GEO585_HIST','GEO585_VE','GISO585']:
  q=units[units[kn+'_status'].eq('OK')];me=q[kn+'_m_band_sum_error'].abs();er=(q[kn+'_N_EQD2_Gy']-q[kn+'_N_tilde_EQD2_Gy']-q[kn+'_epsilon_EQD2_Gy']).abs()
  checks.append(dict(kernel=kn,check='mass_closure',n=len(q),max_abs_error=float(me.max()) if len(me) else np.nan,pass_check=bool(len(me) and me.max()<1e-9)))
  checks.append(dict(kernel=kn,check='N_tilde_plus_epsilon',n=len(q),max_abs_error=float(er.max()) if len(er) else np.nan,pass_check=bool(len(er) and er.max()<1e-10)))
 q=units[units.TRK585_status.eq('OK')];er=(q.TRK585_N_EQD2_Gy-q.W2_N_lin_EQD2_Gy).abs()
 checks.append(dict(kernel='TRK585',check='reproduce_W2',n=len(q),max_abs_error=float(er.max()) if len(er) else np.nan,pass_check=bool(len(er) and er.max()<1e-5)))
 atomic_csv(OUT/'DDL_NUMERICAL_VALIDATION.csv',pd.DataFrame(checks))
 # Freeze analysis-set membership; no outcome-based re-selection.
 p1=[];p1s=[];p2=[];splits=[]
 sets=[('PRIMARY_1005','set_PRIMARY_1005'),('SENSITIVITY_982','set_SENSITIVITY_982'),('ALL_W2_4147','set_ALL_W2_4147'),('HIGH_TRK_36','set_HIGH_TRK_36')]
 pairs=[('TRK_GEO','TRK585','GEO585_HIST'),('TRK_GISO','TRK585','GISO585'),('TRK_GEO_VE','TRK585','GEO585_VE')]
 for sname,scol in sets:
  for pair,a,b in pairs:
   q=units[units[scol]&units[a+'_status'].eq('OK')&units[b+'_status'].eq('OK')].copy()
   q['deltaN']=q[a+'_N_EQD2_Gy']-q[b+'_N_EQD2_Gy'];q['deltaN_tilde']=q[a+'_N_tilde_EQD2_Gy']-q[b+'_N_tilde_EQD2_Gy'];q['deltaEpsilon']=q.deltaN-q.deltaN_tilde
   for y,pred,est in [(a+'_N_EQD2_Gy',a+'_N_tilde_EQD2_Gy',a),(b+'_N_EQD2_Gy',b+'_N_tilde_EQD2_Gy',b),('deltaN','deltaN_tilde','DELTA')]:
    m=metrics(q,y,pred);p1s.append(dict(set=sname,comparison=pair,estimand=est,**m,**boot(q,y,pred)))
   # Unit reconstruction table is already saved; P2 evaluates cumulative uncentered and centered contributions.
   qb=bands.merge(q[['patient_id','dkt_region','deltaN']],on=['patient_id','dkt_region'])
   pw=qb.pivot(index=['patient_id','dkt_region'],columns=['kernel','band_index'],values='kernel_mass')
   mw=qb[['patient_id','dkt_region','band_index','mu_EQD2_Gy']].drop_duplicates().pivot(index=['patient_id','dkt_region'],columns='band_index',values='mu_EQD2_Gy')
   if a not in pw.columns.get_level_values(0) or b not in pw.columns.get_level_values(0):continue
   cs=[];dms=[]
   for bi in range(len(BANDS)):
    ma=pw[(a,bi)].fillna(0).to_numpy() if (a,bi) in pw else np.zeros(len(pw));mb=pw[(b,bi)].fillna(0).to_numpy() if (b,bi) in pw else np.zeros(len(pw));mu=mw[bi].to_numpy() if bi in mw else np.full(len(pw),np.nan)
    cs.append((ma-mb)*mu);dms.append(ma-mb)
   C=np.asarray(cs).T;DM=np.asarray(dms).T;cum=np.cumsum(C,axis=1)
   y=q.set_index(['patient_id','dkt_region']).loc[pw.index,'deltaN'].to_numpy(float)
   cpreference=[]
   for pid,r in pw.index:
    z=curves[(curves.patient_id==pid)&curves.mu_EQD2_Gy.notna()].sort_values('band_index');cpreference.append(float(z.iloc[-1].mu_EQD2_Gy) if len(z) else np.nan)
   centered=np.cumsum(DM*(mw.to_numpy(float)-np.asarray(cpreference)[:,None]),axis=1)
   rr=[]
   for bi in range(len(BANDS)):
    pred=pd.DataFrame(dict(patient_id=[x[0] for x in pw.index],y=y,p=cum[:,bi],pc=centered[:,bi]))
    band_con=pd.DataFrame(dict(patient_id=pred.patient_id,c=C[:,bi],ac=np.abs(C[:,bi])))
    rr.append(dict(set=sname,comparison=pair,band_index=bi,band=BANDS[bi],signed_contribution_patient_equal=float(band_con.groupby('patient_id').c.mean().mean()),absolute_contribution_patient_equal=float(band_con.groupby('patient_id').ac.mean().mean()),R2_cumulative= r2_equal(pred,'y','p'),R2_cumulative_centered=r2_equal(pred,'y','pc'),n_units=len(pred),n_patients=pred.patient_id.nunique()))
   full=rr[-1]['R2_cumulative'];target=.8*full if np.isfinite(full) and full>0 else np.nan;star=next((x['band'] for x in rr if np.isfinite(target) and x['R2_cumulative']>=target),'NOT_IDENTIFIED')
   for j,x in enumerate(rr):x['d_star_80pct_full']=star;x['recross_below_after_dstar']=bool(star!='NOT_IDENTIFIED' and any(y['R2_cumulative']<target for y in rr[j+1:])) if star==x['band'] else False
   p2.extend(rr)
   if sname=='PRIMARY_1005':
    ids=np.array(sorted(q.patient_id.unique()));np.random.default_rng(20261206).shuffle(ids);h=len(ids)//2
    for label,keep in [('A',set(ids[:h])),('B',set(ids[h:]))]:
     z=q[q.patient_id.isin(keep)];splits.append(dict(split=label,comparison=pair,n_patients=z.patient_id.nunique(),n_units=len(z),R2_delta=r2_equal(z,'deltaN','deltaN_tilde'),MAE_delta=metrics(z,'deltaN','deltaN_tilde')['MAE']))
 atomic_csv(OUT/'DDL_P1_BOOTSTRAP.csv',pd.DataFrame(p1s));atomic_csv(OUT/'DDL_P2_DISTANCE_CONTRIBUTION.csv',pd.DataFrame(p2));atomic_csv(OUT/'DDL_SPLIT_HALF_INTERNAL_REPLICATION.csv',pd.DataFrame(splits))
 # Conditional leave-one-patient-out distance-curve migration.
 cv=curves.pivot(index='patient_id',columns='band_index',values='mu_EQD2_Gy');rx=curves[['patient_id','Rx_EQD2_ab2_Gy','whole_atlas_mean_EQD2_Gy']].drop_duplicates('patient_id').set_index('patient_id')
 mass=bands.pivot(index=['patient_id','dkt_region','band_index'],columns='kernel',values='kernel_mass').reset_index();lp=[]
 for pid in pids:
  train=[x for x in pids if x!=pid];R=float(rx.loc[pid,'Rx_EQD2_ab2_Gy']);norm=[]
  for x in train:
   Rq=float(rx.loc[x,'Rx_EQD2_ab2_Gy']);norm.append(cv.loc[x].to_numpy(float)/Rq if Rq>0 else np.full(len(BANDS),np.nan))
  norm=np.asarray(norm);support=np.isfinite(norm).sum(axis=0);mup=np.nanmedian(norm,axis=0)*R
  base=np.nanmedian([float(rx.loc[x,'whole_atlas_mean_EQD2_Gy'])/float(rx.loc[x,'Rx_EQD2_ab2_Gy']) for x in train if float(rx.loc[x,'Rx_EQD2_ab2_Gy'])>0])*R
  for (pp,r),g in mass[mass.patient_id.eq(pid)].groupby(['patient_id','dkt_region']):
   row=dict(patient_id=int(pp),dkt_region=int(r),n_training_patients=len(train),Rx_EQD2_test_Gy=R,baseline_constant_mu_EQD2_Gy=base)
   pv={}
   for kn in ['TRK585','GEO585_HIST','GEO585_VE','GISO585']:
    mm=np.zeros(len(BANDS));sub=g[g[kn].notna()];mm[sub.band_index.astype(int).to_numpy()]=sub[kn].to_numpy(float);miss=(mm>1e-12)&~np.isfinite(mup)
    pred=np.nan if miss.any() else float(np.dot(mm,np.nan_to_num(mup,nan=0)));pv[kn]=pred;row[kn+'_N_LOPO_EQD2_Gy']=pred;row[kn+'_N_baseline_constant_EQD2_Gy']=base*mm.sum() if np.isfinite(base) else np.nan;row[kn+'_missing_band_count']=int(miss.sum());row[kn+'_minimum_training_support']=int(support[mm>1e-12].min()) if np.any(mm>1e-12) else 0
   row['delta_LOPO_TRK_GEO_Gy']=pv['TRK585']-pv['GEO585_HIST'] if np.isfinite(pv['TRK585']) and np.isfinite(pv['GEO585_HIST']) else np.nan;row['delta_LOPO_TRK_GISO_Gy']=pv['TRK585']-pv['GISO585'] if np.isfinite(pv['TRK585']) and np.isfinite(pv['GISO585']) else np.nan;lp.append(row)
 lp=pd.DataFrame(lp).merge(units[['patient_id','dkt_region','set_PRIMARY_1005','set_SENSITIVITY_982','set_ALL_W2_4147','TRK585_N_EQD2_Gy','GEO585_HIST_N_EQD2_Gy','GISO585_N_EQD2_Gy']],on=['patient_id','dkt_region'],how='left')
 lp['delta_actual_TRK_GEO_Gy']=lp.TRK585_N_EQD2_Gy-lp.GEO585_HIST_N_EQD2_Gy;lp['delta_actual_TRK_GISO_Gy']=lp.TRK585_N_EQD2_Gy-lp.GISO585_N_EQD2_Gy
 atomic_csv(OUT/'DDL_P3_LOPO_PREDICTION.csv',lp)
 lps=[]
 for sn,sc in [('PRIMARY_1005','set_PRIMARY_1005'),('SENSITIVITY_982','set_SENSITIVITY_982'),('ALL_W2_4147','set_ALL_W2_4147')]:
  for typ,y,p in [('TRK','TRK585_N_EQD2_Gy','TRK585_N_LOPO_EQD2_Gy'),('GEO','GEO585_HIST_N_EQD2_Gy','GEO585_HIST_N_LOPO_EQD2_Gy'),('GISO','GISO585_N_EQD2_Gy','GISO585_N_LOPO_EQD2_Gy'),('DELTA_TRK_GEO','delta_actual_TRK_GEO_Gy','delta_LOPO_TRK_GEO_Gy'),('DELTA_TRK_GISO','delta_actual_TRK_GISO_Gy','delta_LOPO_TRK_GISO_Gy')]:
   q=lp[lp[sc].astype(bool)];m=metrics(q,y,p);lps.append(dict(set=sn,estimand=typ,**m,bootstrap_condition='resample generated patient-level LOPO predictions; conditional on fitted training curves'))
 atomic_csv(OUT/'DDL_P3_LOPO_SUMMARY.csv',pd.DataFrame(lps))
 counts=[]
 for sn,sc in [('LOW_LOCAL_1009','set_LOW_1009'),('PRIMARY_1005','set_PRIMARY_1005'),('SENSITIVITY_982','set_SENSITIVITY_982'),('HIGH_TRK_36','set_HIGH_TRK_36'),('ALL_W2_4147','set_ALL_W2_4147')]:
  q=units[units[sc].astype(bool)];counts.append(dict(set=sn,n_units=len(q),n_patients=q.patient_id.nunique(),n_three_kernel_ddl_valid=int(q.three_kernel_DDL_valid.sum())))
 atomic_csv(OUT/'DDL_POPULATION_COUNTS.csv',pd.DataFrame(counts))
 runt=[]
 for fp in cp.glob('p*_runtime.json'):runt.append(json.loads(fp.read_text(encoding='utf-8')))
 atomic_csv(OUT/'DDL_PATIENT_RUNTIME.csv',pd.DataFrame(runt))
 log(f'DDL P1-P3 production complete; elapsed={time.time()-t0:.1f}s, primary={counts[1]}')
if __name__=='__main__':main()
