from __future__ import annotations
import csv, json, math, hashlib, time, gc, sys
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import affine_transform, distance_transform_edt
from scipy.stats import spearmanr

ROOT=PATHS.archive_root
OUT=PATHS.rno_output
W2=PATHS.w2_root
FP=PATHS.fp_root
CD2=PATHS.core_dose_02_root
TEMPLATE=PATHS.template_root
REAL_KERNEL=PATHS.real_kernel
EDGE_WEIGHTS=PATHS.edge_weights
ATLAS=PATHS.atlas_root/'human_T1w_dkt62_dissolved.nii.gz'
SEED=20261201
NBOOT=10000

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()

def atomic_csv(path,df):
 path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); df.to_csv(tmp,index=False); tmp.replace(path)

def read_manifest(pid):
 return json.loads((W2/'patients'/f'{pid:03d}'/'patient_manifest.json').read_text(encoding='utf-8'))

def load_grid():
 wimg=nib.load(str(TEMPLATE/'W_05.nii.gz')); w=np.asarray(wimg.dataobj)>0
 dkt=nib.load(str(ATLAS)); labels=np.rint(np.asarray(resample_from_to(dkt,(wimg.shape,wimg.affine),order=0,mode='constant',cval=0).dataobj)).astype(np.int16)
 if labels.shape!=w.shape: raise RuntimeError('DKT label grid mismatch')
 labs=np.unique(labels); labs=labs[labs>0]
 if len(labs)!=62: raise RuntimeError(f'expected 62 DKT labels, got {len(labs)}: {labs.tolist()}')
 return wimg,w,labels,labs

def load_kernels():
 z=np.load(REAL_KERNEL,allow_pickle=False)
 out={}
 for key in z.files:
  if key.endswith('_ids'):
   i,j=key[2:-4].split('_'); ids=np.asarray(z[key],np.int32)
   vals=np.asarray(z[f'e_{i}_{j}_vals'],np.float64)
   if not np.isclose(vals.sum(),1,atol=1e-6): raise RuntimeError(f'kernel mass error {i}-{j}')
   out[(int(i),int(j))]=(ids,vals)
 return out

def build_region_kernels(pid,labels,labs,wflat,valid,lesion,kernels,weights):
 """Return each region's retained, edge-weighted composite kernel exactly as N_lin aggregation."""
 valid=valid.ravel(); lesion=lesion.ravel()
 use={e:(ids,kw) for e,(ids,kw) in kernels.items() if weights.get(e,0)>0}
 edge_stats={}; per={int(r):[] for r in labs}; region_full={int(r):0.0 for r in labs}
 for e,(ids,kw) in use.items():
  inw=wflat[ids]; keep=inw & (~lesion[ids]) & valid[ids]
  full=float(kw[inw].sum()); missing=float(kw[inw & (~lesion[ids]) & (~valid[ids])].sum())
  coverage=1-missing/full if full>0 else 0
  retained=float(kw[keep].sum())
  edge_stats[e]=(retained,coverage)
  # Match the authoritative W2 exposure_rows implementation: aggregate
  # weighted W05 kernel mass first, then restrict to Omega=W05∩valid\lesion.
  # Do not impose per-edge 0.99/0.20 gates and do not renormalize an edge
  # before combining it; the regional effective-mass gate is applied below.
  for r in e:
   region_full[int(r)] += float(weights[e])*full
   per[int(r)].append((e,ids[keep],kw[keep],weights[e]))
 region={}
 for r,items in per.items():
  if not items or region_full[r]<=0: continue
  # Accumulate duplicated voxel indices; one region at a time keeps memory bounded.
  all_ids=np.concatenate([it[1] for it in items]); all_w=np.concatenate([it[2]*it[3] for it in items])
  uniq,inv=np.unique(all_ids,return_inverse=True)
  vals=np.bincount(inv,weights=all_w,minlength=len(uniq))
  denom=float(vals.sum())
  if denom<=0 or denom/region_full[r] < .25-1e-12: continue
  vals/=denom
  region[r]=(uniq.astype(np.int32),vals.astype(np.float64),denom,items,denom/region_full[r])
 return region,edge_stats

def _sum_kernel(ids,kw): return float(np.sum(kw,dtype=np.float64))

def aggregate_region_values(regions,dose,shape,labels,labs,voxel_volume=1.0):
 out={};
 for r,(ids,kw,den,items,*_) in regions.items(): out[r]=float(np.dot(kw,dose.ravel()[ids]))
 return out

def eqd2(physical,n,ab):
 return physical*(physical/n+ab)/(ab+2.0) # alpha/beta=2 => divisor 4

def patient_dose(pid):
 p=W2/'patients'/f'{pid:03d}'
 phys_img=nib.load(str(p/'mapped_physical_dose.nii.gz'))
 phys=np.asarray(phys_img.dataobj,dtype=np.float32)
 eqimg=nib.load(str(p/'mapped_eqd2_planned_assumed.nii.gz'))
 eq=np.asarray(eqimg.dataobj,dtype=np.float32)
 gt=np.asarray(nib.load(str(p/'mapped_gtv.nii.gz')).dataobj)>0
 vp=p/'mapped_valid_support.nii.gz'; valid=np.asarray(nib.load(str(vp)).dataobj)>0 if vp.exists() else np.ones(phys.shape,bool)
 m=read_manifest(pid); n=int(m['dose_provenance']['nfx_planned']); rx=float(m['dose_provenance']['Rx_Gy'])
 return phys_img,phys,eq,gt,valid,n,rx

def shift_volume_world(arr,valid,affine,world_vec):
 lin=affine[:3,:3]; vox_shift=np.linalg.solve(lin,np.asarray(world_vec,float))
 # A positive world translation moves the sampled field in that direction.
 mat=np.eye(3); offset=-vox_shift
 shifted=affine_transform(arr,mat,offset=offset,order=1,mode='constant',cval=0.0,prefilter=False).astype(np.float32)
 vm=affine_transform(valid.astype(np.uint8),mat,offset=offset,order=0,mode='constant',cval=0,prefilter=False)>0
 # Exclude partial interpolation outside native sample-center bounds.
 coords=np.indices(arr.shape,dtype=np.float32)
 for ax in range(3): coords[ax]+=offset[ax]
 inbounds=np.ones(arr.shape,bool)
 for ax,n in enumerate(arr.shape): inbounds &= (coords[ax]>=0)&(coords[ax]<=n-1)
 del coords
 return shifted,vm&inbounds,vox_shift

def patient_shift_exposures(pid,labs,labels,wflat,kernels,weights,base_mask):
 img,phys,eq,lesion,valid,n,rx=patient_dose(pid)
 regions,edge_stats=build_region_kernels(pid,labels,labs,wflat,valid,lesion,kernels,weights)
 base=aggregate_region_values(regions,eq,None,labels,labs)
 # Recompute alpha/beta=3 without changing support or kernels.
 eq3=phys*(phys/n+3.0)/5.0
 ab3=aggregate_region_values(regions,eq3,None,labels,labs)
 shifts=[(ax,s) for ax in 'xyz' for s in (-1,1)]
 vals={r:[] for r in regions}; details=[]
 for axis,sign in shifts:
  v=np.zeros(3); v['xyz'.index(axis)]=sign*3.0
  shifted,svalid,sv=shift_volume_world(phys,valid,img.affine,v)
  shifted_eq=eqd2(shifted,n,2.0)
  sregions,_=build_region_kernels(pid,labels,labs,wflat,svalid,lesion,kernels,weights)
  sout=aggregate_region_values(sregions,shifted_eq,None,labels,labs)
  for r in regions:
   value=sout.get(r,np.nan); vals[r].append(value)
   baseok=bool(base_mask.get((pid,int(r)),False))
   details.append({'patient_id':pid,'dkt_region':int(r),'axis':axis,'sign':sign,'shift_mm':3.0*sign,'voxel_shift_x':sv[0],'voxel_shift_y':sv[1],'voxel_shift_z':sv[2],'shifted_N_lin_EQD2_Gy':value,'baseline_N_lin_EQD2_Gy':base.get(r,np.nan),'delta_EQD2_Gy':value-base.get(r,np.nan) if np.isfinite(value) else np.nan,'baseline_lowdose_common':baseok,'valid_shift':bool(np.isfinite(value))})
  del shifted,shifted_eq,svalid,sregions,sout
  gc.collect()
 out=[]
 for r,v in vals.items():
  a=np.asarray(v,float); ok=np.isfinite(a)
  out.append({'patient_id':pid,'dkt_region':int(r),'N_lin_baseline_recomputed_EQD2_Gy':base.get(r,np.nan),'N_lin_alpha_beta3_EQD2_Gy':ab3.get(r,np.nan),'shift_valid_count':int(ok.sum()),'six_shift_mean_EQD2_Gy':float(np.nanmean(a)) if ok.any() else np.nan,'six_shift_sd_EQD2_Gy':float(np.nanstd(a,ddof=1)) if ok.sum()>1 else np.nan,'six_shift_max_abs_delta_Gy':float(np.nanmax(np.abs(a-base.get(r,np.nan)))) if ok.any() else np.nan,'all_six_valid':bool(ok.all()),'lowdose_common':bool(base_mask.get((pid,int(r)),False))})
 del phys,eq,eq3,lesion,valid
 return out,details,regions,edge_stats,base,ab3

def bootstrap_mean_ci(x,nboot=NBOOT,seed=SEED):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 rng=np.random.default_rng(seed);n=len(x)
 if n==0:return [np.nan,np.nan],np.nan
 draws=rng.integers(0,n,size=(nboot,n)); means=np.mean(x[draws],axis=1)
 return [float(np.quantile(means,.025)),float(np.quantile(means,.975))],float(np.mean(x))

def ridge_fit_predict(Xtr,ytr,Xte,alpha):
 mu=Xtr.mean(axis=0);sd=Xtr.std(axis=0);sd[sd<1e-10]=1
 x=(Xtr-mu)/sd;xt=(Xte-mu)/sd
 ym=ytr.mean();yc=ytr-ym
 return xt@np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@yc)+ym

def linear_fit_predict(Xtr,ytr,Xte):
 mu=Xtr.mean(axis=0);sd=Xtr.std(axis=0);sd[sd<1e-10]=1
 x=(Xtr-mu)/sd;xt=(Xte-mu)/sd
 x=np.column_stack([np.ones(len(x)),x]);xt=np.column_stack([np.ones(len(xt)),xt])
 beta=np.linalg.lstsq(x,ytr,rcond=None)[0]
 return xt@beta

def grouped_folds(pids,k=5,seed=SEED):
 a=np.asarray(sorted(set(map(int,pids))))
 rng=np.random.default_rng(seed);rng.shuffle(a)
 return [set(a[i::k].tolist()) for i in range(k)]

def nested_ridge(X,y,groups,outer=5):
 preds=np.full(len(y),np.nan); alphas=[.01,.1,1.,10.,100.,1000.]
 for fi,testset in enumerate(grouped_folds(groups,outer,SEED)):
  test=np.isin(groups,list(testset));train=~test
  train_groups=np.unique(groups[train]); inner=grouped_folds(train_groups,min(4,len(train_groups)),SEED+fi+1)
  scores=[]
  for alpha in alphas:
   loss=[]
   for valset in inner:
    va=train & np.isin(groups,list(valset));tr=train&~np.isin(groups,list(valset))
    if va.sum()==0 or tr.sum()==0:continue
    p=ridge_fit_predict(X[tr],y[tr],X[va],alpha)
    pt=pd.DataFrame({'g':groups[va],'e':np.abs(y[va]-p)}).groupby('g').e.mean().mean();loss.append(pt)
   scores.append(np.mean(loss) if loss else np.inf)
  alpha=alphas[int(np.argmin(scores))]
  preds[test]=ridge_fit_predict(X[train],y[train],X[test],alpha)
 return preds

def main():
 for d in ['X1_INFORMATION_GAP','X3_SCALE_IDENTIFIABILITY','X4_SPATIAL_ATTRIBUTION','X6_ROBUSTNESS','X5_TPS_REOPTIMIZATION','X2_REFERENCE_CALIBRATION']:(OUT/d).mkdir(parents=True,exist_ok=True)
 wimg,w05,labels,labs=load_grid(); wflat=w05.ravel(); shape=w05.shape; voxvol=float(abs(np.linalg.det(wimg.affine[:3,:3])))
 pids=sorted(int(p.name) for p in (W2/'patients').iterdir() if p.is_dir() and (p/'mapped_eqd2_planned_assumed.nii.gz').exists())
 if len(pids)!=68: raise RuntimeError(f'expected 68 mapped patient dose assets, found {len(pids)}')
 start=int(sys.argv[1]) if len(sys.argv)>1 else 0; end=int(sys.argv[2]) if len(sys.argv)>2 else len(pids)
 if not 0<=start<end<=len(pids): raise ValueError('batch must be 0<=start<end<=68')
 run_pids=pids[start:end]
 exp_w2=pd.read_csv(W2/'W2_REGION_EXPOSURES.csv')
 exp_w2=exp_w2[exp_w2.patient_id.isin(pids)].copy().rename(columns={'status':'W2_status'})
 exp_fp=pd.read_csv(FP/'exposures_68_formal.csv'); exp_fp=exp_fp[exp_fp.dose_scale==1].copy()
 fpcols=['patient_id','dkt_region','G_R1_EQD2_Gy','G_status','ipsi','ipsi_status','d_GTV_only_mm','d_status']
 exp=exp_w2.merge(exp_fp[fpcols],on=['patient_id','dkt_region'],how='left',validate='one_to_one')
 cd=pd.read_csv(CD2/'01_common_support_exposures.csv')
 low=set((int(r.patient_id),int(r.dkt_region)) for r in cd[cd.common_lowdose_primary].itertuples())
 geo=pd.read_csv(CD2/'02_patient_geometry_effect.csv')
 weights_df=pd.read_csv(EDGE_WEIGHTS); weights={(int(r.roi_i),int(r.roi_j)):float(r.weight_count) for r in weights_df.itertuples()}
 kernels=load_kernels()
 if len(kernels)!=585:raise RuntimeError(f'expected 585 real edge kernels, got {len(kernels)}')
 # Frozen N_lin status is the common patient-region denominator.
 base_status={(int(r.patient_id),int(r.dkt_region)):str(r.W2_status) for r in exp.itertuples()}
 passcells={k for k,v in base_status.items() if v=='PASS'}
 base_mask={(p,r):base_status.get((p,r))=='PASS' for p in pids for r in range(1,63)}
 base_mask={k:(v and k in low) for k,v in base_mask.items()}
 # Load one mapped dose at a time for shifts and attribution; retain compact region summaries.
 shift_rows=[];shift_detail=[];x4_rows=[];x4_edges=[];hotspots=[];local_rows=[];lesion_m=[]
 baseline_recompute=[]; candidate_rows=[]; patient_arrays={}
 for pi,pid in enumerate(run_pids,1):
  print(f'patient {start+pi}/68: X4 attribution',flush=True)
  img,phys,eq,lesion,valid,n,rx=patient_dose(pid)
  # Independent region-average local EQD2 using voxelwise EQD2 then atlas aggregation.
  labflat=labels.ravel(); eqflat=eq.ravel(); within=(labflat>0)&wflat&valid.ravel()
  den=np.bincount(labflat[within],minlength=int(labs.max())+1)
  num=np.bincount(labflat[within],weights=eqflat[within],minlength=int(labs.max())+1)
  L_E={int(r):float(num[int(r)]/den[int(r)]) if den[int(r)] else np.nan for r in labs}
  local_rows.extend({'patient_id':pid,'dkt_region':r,'L_E_voxelwise_EQD2_Gy':L_E[r],'n_label_voxels':int(den[r]),'local_L_physical_Gy':float(exp.loc[(exp.patient_id==pid)&(exp.dkt_region==r),'L_physical_Gy'].iloc[0]),'local_lowdose_physical':bool(exp.loc[(exp.patient_id==pid)&(exp.dkt_region==r),'L_physical_Gy'].iloc[0]<10)} for r in L_E)
  regions,edge_stats=build_region_kernels(pid,labels,labs,wflat,valid,lesion,kernels,weights)
  exps=aggregate_region_values(regions,eq,None,labels,labs)
  for r,v in exps.items():
   ref=float(exp.loc[(exp.patient_id==pid)&(exp.dkt_region==r),'N_lin_EQD2_Gy'].iloc[0])
   baseline_recompute.append({'patient_id':pid,'dkt_region':r,'recomputed_N_lin_EQD2_Gy':v,'W2_N_lin_EQD2_Gy':ref,'abs_difference_Gy':abs(v-ref),'reproduction_pass_1e-4':abs(v-ref)<=1e-4})
  # X4: region Q_i(v)=composite retained normalized kernel * EQD2.
  flatdose=eq.ravel().astype(np.float64); flatles=lesion.ravel(); flatvalid=valid.ravel()
  high=(phys>=.95*rx)&w05
  margin=distance_transform_edt(~high,sampling=wimg.header.get_zooms()[:3])<=5.0
  M=w05&(~margin)
  lesion_m.append({'patient_id':pid,'Rx_Gy':rx,'high_dose_envelope_voxels':int(high.sum()),'high_dose_envelope_plus_5mm_voxels':int((high|margin).sum()),'W05_voxels':int(w05.sum()),'M_allowed_proxy_voxels':int(M.sum()),'M_definition':'W05 minus 5-mm expansion of physical dose >=0.95 Rx proxy; no true PTV/OAR used'})
  shared_sum=np.zeros(eq.size,dtype=np.float32); shared_count=np.zeros(eq.size,dtype=np.uint8)
  for r in sorted(regions):
   if (pid,int(r)) not in passcells: continue
   ids,kw,denom,items,mass_ratio=regions[r]
   q=kw*flatdose[ids]
   total=float(q.sum())
   if not np.isfinite(total) or total<=0:continue
   order=np.argsort(q)[::-1]; k80=int(np.searchsorted(np.cumsum(q[order]),.8*total,side='left')+1)
   inM=M.ravel()[ids]; contribution=float(q[inM].sum())/total
   edge_cont=[]
   for e,eids,ekw,ew in items:
    m=ew*float(np.dot(ekw,flatdose[eids]))
    edge_cont.append((e,m))
   etot=sum(x[1] for x in edge_cont)
   frac=np.asarray([x[1]/etot for x in edge_cont if etot>0])
   neff=float(1/np.sum(frac**2)) if len(frac) and np.sum(frac**2)>0 else np.nan
   x4_rows.append({'patient_id':pid,'dkt_region':r,'N_lin_reconstructed_EQD2_Gy':total,'top_voxel_volume_for_80pct_mm3':k80*voxvol,'effective_contributing_edges':neff,'alpha_allowed_M_contribution_fraction':contribution,'high_dose_proxy_contribution_fraction':float(q[~inM].sum()/total),'high_dose_envelope_proxy_contribution_fraction':float(q[margin.ravel()[ids]].sum()/total),'effective_voxel_count':int(len(ids)),'kernel_mass_ratio':mass_ratio,'common_lowdose_primary':(pid,r) in low})
   for e,val in edge_cont:
    x4_edges.append({'patient_id':pid,'dkt_region':r,'edge_id':f'{e[0]}-{e[1]}','edge_weight':weights[e],'edge_contribution_EQD2_Gy':val/denom,'fraction_of_N_lin':val/etot if etot else np.nan})
   # Accumulate only low-dose regional hotspots to limit intermediate memory.
   if (pid,r) in low:
    shared_sum[ids]+=q.astype(np.float32); shared_count[ids]+= (q>0).astype(np.uint8)
  top=np.argpartition(shared_sum,-min(50,int(np.count_nonzero(shared_sum))))[-min(50,int(np.count_nonzero(shared_sum))):]
  top=top[np.argsort(shared_sum[top])[::-1]]
  xyz=np.column_stack(np.unravel_index(top,shape))
  world=nib.affines.apply_affine(wimg.affine,xyz)
  for rank,(flat,vox,ww) in enumerate(zip(top,xyz,world),1):
   hotspots.append({'patient_id':pid,'rank':rank,'i':int(vox[0]),'j':int(vox[1]),'k':int(vox[2]),'R_mm':float(ww[0]),'A_mm':float(ww[1]),'S_mm':float(ww[2]),'summed_lowdose_Q':float(shared_sum[flat]),'contributing_lowdose_region_count':int(shared_count[flat])})
  del shared_sum,shared_count,phys,eq,lesion,valid,regions,edge_stats,flatdose,flatles,flatvalid,M,margin,high
  gc.collect()
 # Write non-X6 outputs early as checkpoint.
 batch=f'batch_{start:02d}_{end:02d}'
 atomic_csv(OUT/'X4_SPATIAL_ATTRIBUTION'/f'regional_spatial_attribution_{batch}.csv',pd.DataFrame(x4_rows))
 atomic_csv(OUT/'X4_SPATIAL_ATTRIBUTION'/f'edge_contribution_{batch}.csv',pd.DataFrame(x4_edges))
 atomic_csv(OUT/'X4_SPATIAL_ATTRIBUTION'/f'shared_hotspots_top50_per_patient_{batch}.csv',pd.DataFrame(hotspots))
 atomic_csv(OUT/'X4_SPATIAL_ATTRIBUTION'/f'dose_modification_space_proxy_{batch}.csv',pd.DataFrame(lesion_m))
 atomic_csv(OUT/'X1_INFORMATION_GAP'/f'local_EQD2_by_region_{batch}.csv',pd.DataFrame(local_rows))
 atomic_csv(OUT/'X6_ROBUSTNESS'/f'N_lin_reproduction_check_{batch}.csv',pd.DataFrame(baseline_recompute))
 # X6: six exact 3-mm world-axis shifts of physical dose, then voxelwise EQD2, then 585-edge N.
 for pi,pid in enumerate(run_pids,1):
  print(f'patient {start+pi}/68: X6 six 3-mm world shifts',flush=True)
  rows,details,regions,edge_stats,base,ab3=patient_shift_exposures(pid,labs,labels,wflat,kernels,weights,base_mask)
  shift_rows.extend(rows);shift_detail.extend(details)
  for r,v in base.items(): patient_arrays[(pid,r)]=v
  del regions,edge_stats,base,ab3;gc.collect()
  # checkpoint every patient
  atomic_csv(OUT/'X6_ROBUSTNESS'/f'shift_region_{batch}.csv',pd.DataFrame(shift_rows))
  atomic_csv(OUT/'X6_ROBUSTNESS'/f'shift_detail_{batch}.csv',pd.DataFrame(shift_detail))
 shifts=pd.DataFrame(shift_rows); sdetail=pd.DataFrame(shift_detail)
 atomic_csv(OUT/'X6_ROBUSTNESS'/f'six_direction_3mm_shift_region_{batch}.csv',shifts)
 atomic_csv(OUT/'X6_ROBUSTNESS'/f'six_direction_3mm_shift_detail_{batch}.csv',sdetail)
 # Geometry representation uncertainty on fixed 531 common-valid cells.
 c=cd[(cd.common_valid_A_B_all_C_draws)&cd.N_TRK_matched_EQD2_Gy.notna()&cd.N_GEO_matched_EQD2_Gy.notna()].copy()
 c['abs_A_minus_B']=np.abs(c.N_TRK_matched_EQD2_Gy-c.N_GEO_matched_EQD2_Gy)
 gmeans=c.groupby('patient_id').abs_A_minus_B.mean()
 # Spatial shift SD on low-dose baseline common set with all six valid shifts.
 common_low_keys=set((int(r.patient_id),int(r.dkt_region)) for r in cd[cd.common_lowdose_primary].itertuples())
 shifts['_common_low']= [(int(r.patient_id),int(r.dkt_region)) in common_low_keys for r in shifts.itertuples()]
 lowshift=shifts[shifts._common_low & shifts.all_six_valid].copy()
 pshift=lowshift.groupby('patient_id').six_shift_sd_EQD2_Gy.mean()
 geom_low=cd[cd.common_lowdose_primary].groupby('patient_id').apply(lambda x:float(np.mean(np.abs(x.N_TRK_matched_EQD2_Gy-x.N_GEO_matched_EQD2_Gy))))
 geom_all=c.groupby('patient_id').abs_A_minus_B.mean()
 U_low=max(float(geom_low.mean()),float(pshift.mean()))
 U_all=max(float(geom_all.mean()),float(shifts[shifts.all_six_valid].groupby('patient_id').six_shift_sd_EQD2_Gy.mean().mean()))
 rng=np.random.default_rng(SEED); shared=sorted(set(geom_low.index)&set(pshift.index)); diff=[]
 for _ in range(NBOOT):
  ix=rng.integers(0,len(shared),len(shared)); ma=float(np.mean(geom_low.loc[np.asarray(shared)[ix]])); sd=float(np.mean(pshift.loc[np.asarray(shared)[ix]])); U=max(ma,sd)
  # D4 errors are supplied after X1; here difference of geometry MAE and uncertainty is a provisional common-scale diagnostic.
  diff.append(ma-U)
 Uinfo={'lowdose':{'mean_abs_geometry_A_minus_B_Gy':float(geom_low.mean()),'patient_mean_3mm_shift_SD_Gy':float(pshift.mean()),'U_Gy':U_low,'patients_geometry':int(geom_low.size),'patients_shift':int(pshift.size),'patients_joint':len(shared),'bootstrap_MAE_minus_U_CI':[float(np.quantile(diff,.025)),float(np.quantile(diff,.975))]},'all_common':{'mean_abs_geometry_A_minus_B_Gy':float(geom_all.mean()),'patient_mean_3mm_shift_SD_Gy':float(shifts[shifts.all_six_valid].groupby('patient_id').six_shift_sd_EQD2_Gy.mean().mean()),'U_Gy':U_all}}
 if start==0 and end==len(pids): (OUT/'X6_ROBUSTNESS'/'uncertainty_floor_U.json').write_text(json.dumps(Uinfo,indent=2),encoding='utf-8')
 # Threshold sensitivity and alpha/beta 3 derived from actual full-585 integrations.
 ab3_rows=[]
 for pid in run_pids:
  _,phys,eq,les,valid,n,rx=patient_dose(pid); regions,es=build_region_kernels(pid,labels,labs,wflat,valid,les,kernels,weights)
  ab3map=aggregate_region_values(regions,phys*(phys/n+3)/5.0,None,labels,labs)
  for r,v in ab3map.items(): ab3_rows.append({'patient_id':pid,'dkt_region':r,'N_lin_EQD2_alphaBeta3_Gy':v,'N_lin_EQD2_alphaBeta2_Gy':float(exp.loc[(exp.patient_id==pid)&(exp.dkt_region==r),'N_lin_EQD2_Gy'].iloc[0]),'low_local_physical':float(exp.loc[(exp.patient_id==pid)&(exp.dkt_region==r),'L_physical_Gy'].iloc[0])<10})
  del phys,eq,les,valid,regions,es;gc.collect()
 ab3df=pd.DataFrame(ab3_rows); atomic_csv(OUT/'X6_ROBUSTNESS'/f'alpha_beta_3_N_lin_{batch}.csv',ab3df)
 if start!=0 or end!=len(pids):
  print(f'checkpointed batch {start}:{end}; downstream aggregation will run after all 68 patients are processed',flush=True); return
 thresholds=[20,25,30,35,40]; trows=[]
 for thr in thresholds:
  lowrows=cd[cd.common_lowdose_primary].copy()
  for rep,col in [('TRK','N_TRK_matched_EQD2_Gy'),('GEO','N_GEO_matched_EQD2_Gy')]:
   eligible=lowrows[np.isfinite(lowrows[col])]; n=int((eligible[col]>=thr).sum()); trows.append({'threshold_EQD2_Gy':thr,'representation':rep,'lowdose_cells':len(eligible),'cells_above_threshold':n,'fraction_above_threshold':n/len(eligible),'patients_with_candidate':int(eligible.loc[eligible[col]>=thr,'patient_id'].nunique())})
  alow=ab3df[(ab3df.low_local_physical)&(ab3df.N_lin_EQD2_alphaBeta3_Gy.notna())]
  trows.append({'threshold_EQD2_Gy':thr,'representation':'TRK_alpha_beta3','lowdose_cells':len(alow),'cells_above_threshold':int((alow.N_lin_EQD2_alphaBeta3_Gy>=thr).sum()),'fraction_above_threshold':float((alow.N_lin_EQD2_alphaBeta3_Gy>=thr).mean()),'patients_with_candidate':int(alow.loc[alow.N_lin_EQD2_alphaBeta3_Gy>=thr,'patient_id'].nunique())})
 atomic_csv(OUT/'X6_ROBUSTNESS'/'threshold_sensitivity.csv',pd.DataFrame(trows))
 # Deterministic 34/34 patient split (not external validation) and high-exposure candidate stability.
 rng=np.random.default_rng(SEED);shuf=np.asarray(pids);rng.shuffle(shuf);half=set(shuf[:34]); split=[]
 for name,ps in [('half1',half),('half2',set(pids)-half)]:
  arr=cd[cd.patient_id.isin(ps)&cd.common_lowdose_primary]
  for rep,col in [('TRK','N_TRK_matched_EQD2_Gy'),('GEO','N_GEO_matched_EQD2_Gy')]:
   top=arr[arr[col]>=30]
   split.append({'split':name,'representation':rep,'patients':len(ps),'lowdose_cells':len(arr),'candidate_cells_Nge30':len(top),'candidate_patients':top.patient_id.nunique(),'candidate_regions':top.dkt_region.nunique()})
 atomic_csv(OUT/'X6_ROBUSTNESS'/'patient_split_candidate_stability.csv',pd.DataFrame(split))
 # X1: local dose, d/ipsi/ROI FE, G/Giso, endpoint-dose surrogate, full 62-dimensional dose vector.
 le=pd.DataFrame(local_rows)
 base=exp.merge(le[['patient_id','dkt_region','L_E_voxelwise_EQD2_Gy']],on=['patient_id','dkt_region'],how='left')
 # endpoint dose S_i: edge-weighted mean of partner-region L_E.
 lemap={(int(r.patient_id),int(r.dkt_region)):float(r.L_E_voxelwise_EQD2_Gy) for r in le.itertuples()}
 si={}
 for pid in pids:
  for roi in range(1,63):
   vals=[]
   for e,w in weights.items():
    if roi in e:
     partner=e[1] if e[0]==roi else e[0]
     v=lemap.get((pid,partner),np.nan)
     if np.isfinite(v):vals.append((w,v))
   si[(pid,roi)]=sum(w*v for w,v in vals)/sum(w for w,v in vals) if vals else np.nan
 base['S_endpoint_EQD2_Gy']=[si.get((int(r.patient_id),int(r.dkt_region)),np.nan) for r in base.itertuples()]
 # Repeated regional feature vector for D4; each test patient uses its own observed 62-vector, not fitted to target.
 piv=le.pivot(index='patient_id',columns='dkt_region',values='L_E_voxelwise_EQD2_Gy').reindex(index=pids,columns=range(1,63))
 region_dummies=np.eye(62)[base.dkt_region.to_numpy(int)-1]
 model_specs={
  'D0_local_EQD2':['L_E_voxelwise_EQD2_Gy'],
  'D1_plus_d_ipsi_region_FE':['L_E_voxelwise_EQD2_Gy','d_GTV_only_mm','ipsi'],
  'D2_plus_G_Giso':['L_E_voxelwise_EQD2_Gy','d_GTV_only_mm','ipsi','G_R1_EQD2_Gy','G_iso_EQD2_Gy'],
  'D3_plus_endpoint_weighted_dose':['L_E_voxelwise_EQD2_Gy','d_GTV_only_mm','ipsi','G_R1_EQD2_Gy','G_iso_EQD2_Gy','S_endpoint_EQD2_Gy']}
 yall=base.N_lin_EQD2_Gy.to_numpy(float); groups=base.patient_id.to_numpy(int); roiix=base.dkt_region.to_numpy(int)-1
 fold_out=[];summary=[]
 for model,cols in model_specs.items():
  mat=base[cols].to_numpy(float)
  X=mat if model.startswith('D0_') else np.column_stack([mat,region_dummies])
  ok=np.isfinite(yall)&np.isfinite(X).all(axis=1)&(base.W2_status.to_numpy()=='PASS')
  pred=np.full(int(ok.sum()),np.nan)
  # D0-D3 are unpenalized linear estimators; all feature transforms are fitted within each patient-group fold.
  cursor=0
  for testset in grouped_folds(groups[ok],5,SEED):
   go=groups[ok];test=np.isin(go,list(testset));train=~test
   pred[test]=linear_fit_predict(X[ok][train],yall[ok][train],X[ok][test])
  sub=base.loc[ok,['patient_id','dkt_region','L_physical_Gy']].copy();sub['model']=model;sub['observed_N_lin']=yall[ok];sub['predicted_N_lin']=pred;sub['abs_error']=np.abs(pred-yall[ok]);sub['squared_error']=(pred-yall[ok])**2;fold_out.extend(sub.to_dict('records'))
  by=sub.groupby('patient_id').agg(mae=('abs_error','mean'),mse=('squared_error','mean'))
  summary.append({'model':model,'patients':len(by),'cells':len(sub),'patient_equal_MAE_Gy':float(by.mae.mean()),'patient_equal_RMSE_Gy':float(np.sqrt(by.mse.mean())),'patient_equal_MAE_minus_U_lowdose_Gy':np.nan,'status':'OOF_GROUPED_NESTED_RIDGE'})
 # D4 features: D2 plus all 62 patient local dose values; fit ridge with nested group folds.
 rows_idx=np.flatnonzero((base.W2_status.to_numpy()=='PASS')&np.isfinite(yall)&np.isfinite(base[['L_E_voxelwise_EQD2_Gy','d_GTV_only_mm','ipsi','G_R1_EQD2_Gy','G_iso_EQD2_Gy']].to_numpy(float)).all(axis=1))
 feats=[]
 for j in rows_idx:
  pid=int(groups[j]); feats.append(np.r_[base.loc[j,['L_E_voxelwise_EQD2_Gy','d_GTV_only_mm','ipsi','G_R1_EQD2_Gy','G_iso_EQD2_Gy']].to_numpy(float),region_dummies[j],piv.loc[pid].to_numpy(float)])
 X4=np.asarray(feats,float); y4=yall[rows_idx];g4=groups[rows_idx]
 p4=nested_ridge(X4,y4,g4)
 sub=base.loc[rows_idx,['patient_id','dkt_region','L_physical_Gy']].copy();sub['model']='D4_plus_full_62D_local_EQD2_vector';sub['observed_N_lin']=y4;sub['predicted_N_lin']=p4;sub['abs_error']=np.abs(p4-y4);sub['squared_error']=(p4-y4)**2;fold_out.extend(sub.to_dict('records'))
 by=sub.groupby('patient_id').agg(mae=('abs_error','mean'),mse=('squared_error','mean'))
 summary.append({'model':'D4_plus_full_62D_local_EQD2_vector','patients':len(by),'cells':len(sub),'patient_equal_MAE_Gy':float(by.mae.mean()),'patient_equal_RMSE_Gy':float(np.sqrt(by.mse.mean())),'patient_equal_MAE_minus_U_lowdose_Gy':np.nan,'status':'OOF_GROUPED_NESTED_RIDGE'})
 # Add common low-dose/all-cell summaries, candidate misses, ranks and uncertainty comparison.
 pred_df=pd.DataFrame(fold_out); commonmodels=pred_df.groupby('model').filter(lambda x: True)
 U=U_low
 for s in summary:
  model=s['model']; z=pred_df[pred_df.model==model]; pmae=z.groupby('patient_id').abs_error.mean();s['patient_equal_MAE_minus_U_lowdose_Gy']=float(pmae.mean()-U)
  lowz=z[z.L_physical_Gy<10];s['lowdose_cells']=len(lowz);s['lowdose_patients']=lowz.patient_id.nunique();s['lowdose_patient_equal_MAE_Gy']=float(lowz.groupby('patient_id').abs_error.mean().mean()) if len(lowz) else np.nan;s['lowdose_MAE_minus_U_Gy']=s['lowdose_patient_equal_MAE_Gy']-U if len(lowz) else np.nan
  # patient-internal rank error and high-N low-local-dose omissions at the descriptive 30-Gy cut.
  rhos=[]
  for _,g in z.groupby('patient_id'):
   if len(g)>2 and g.observed_N_lin.nunique()>1 and g.predicted_N_lin.nunique()>1:rhos.append(float(spearmanr(g.observed_N_lin,g.predicted_N_lin).statistic))
  s['median_patient_internal_Spearman']=float(np.nanmedian(rhos)) if rhos else np.nan
  cand=z[(z.L_physical_Gy<10)&(z.observed_N_lin>=30)]; miss=(cand.predicted_N_lin<30).sum(); s['Nge30_lowdose_cells']=len(cand);s['omitted_Nge30_fraction']=float(miss/len(cand)) if len(cand) else np.nan
  # joint patient bootstrap MAE-U, U fixed by paired bootstrap; use only available model cells and low-dose.
  gmae=(z[z.L_physical_Gy<10].groupby('patient_id').abs_error.mean())
  ci=[];pids_u=sorted(set(gmae.index)&set(geom_low.index)&set(pshift.index));rr=np.random.default_rng(SEED+7)
  for _ in range(NBOOT):
   ix=rr.integers(0,len(pids_u),len(pids_u)); sample=np.asarray(pids_u)[ix]
   mae=float(np.mean([gmae.loc[p] for p in sample]));gm=float(np.mean([geom_low.loc[p] for p in sample]));sh=float(np.mean([pshift.loc[p] for p in sample]));ci.append(mae-max(gm,sh))
  s['lowdose_MAE_minus_U_boot95_low']=float(np.quantile(ci,.025));s['lowdose_MAE_minus_U_boot95_high']=float(np.quantile(ci,.975));s['lowdose_MAE_minus_U_bootstrap_n']=len(pids_u)
 atomic_csv(OUT/'X1_INFORMATION_GAP'/'oof_predictions.csv',pred_df)
 atomic_csv(OUT/'X1_INFORMATION_GAP'/'model_metrics.csv',pd.DataFrame(summary))
 patient_metrics=pred_df.groupby(['model','patient_id']).agg(MAE=('abs_error','mean'),RMSE=('squared_error',lambda x:float(np.sqrt(np.mean(x))))).reset_index()
 atomic_csv(OUT/'X1_INFORMATION_GAP'/'patient_grouped_oof_metrics.csv',patient_metrics)
 atomic_csv(OUT/'X6_ROBUSTNESS'/'A_B_geometry_uncertainty_by_patient.csv',pd.DataFrame({'patient_id':gmeans.index,'mean_abs_A_minus_B_lowdose_Gy':gmeans.values}))
 # Six thresholds, alpha/beta results, split stability, component U diagnostics.
 (OUT/'X1_INFORMATION_GAP'/'model_fit_spec.json').write_text(json.dumps({'target':'N_lin full 585 true edge kernel EQD2 Gy; reconstruction only, not clinical outcome prediction','folds':'5 fixed patient-group outer folds; nested 4-fold patient-group ridge tuning','ridge_alphas':[.01,.1,1,10,100,1000],'D0':'local voxelwise-converted EQD2 brain-region mean','D1':'D0+d_GTV_only_mm provisional+ipsi+DKT region fixed effect','D2':'D1+G_R1+G_iso','D3':'D2+weighted partner-region L_E','D4':'D2+all 62 regional L_E patient vector','d_status':'GTV-only provisional; resection cavity unavailable','common_support':'W2 PASS cells; each model excludes missing covariates; same fold assignments by patient ID','U_lowdose_Gy':U_low,'U_all_Gy':U_all,'seed':SEED,'outcome_Y_accessed':False},indent=2),encoding='utf-8')
 # Compact result summary.
 summary_obj={'patients':68,'W2_pass_cells':int((exp.W2_status=='PASS').sum()),'lowdose_common_cells':int(cd.common_lowdose_primary.sum()),'lowdose_patients':int(cd.loc[cd.common_lowdose_primary,'patient_id'].nunique()),'L_E_definition':'mean of voxelwise EQD2 values within resampled DKT62 label, restricted to W05 and mapped valid support','X6_U':Uinfo,'X1_metrics':summary,'X4_regions':len(x4_rows),'X4_edge_contribution_rows':len(x4_edges),'X4_proxy_M_fraction_mean':float(pd.DataFrame(x4_rows).alpha_allowed_M_contribution_fraction.mean()),'X3_status':'NOT_RUN_BY_THIS_SCRIPT','X5':'See separate asset inventory','Y_read':False,'sealed_followup_data_read':False}
 (OUT/'RNO_FINAL_PARTIAL_SUMMARY.json').write_text(json.dumps(summary_obj,indent=2),encoding='utf-8')
 print(json.dumps({'done':'X1_X4_X6','U_low':U_low,'U_all':U_all,'x1':summary},indent=2),flush=True)

if __name__=='__main__': main()
