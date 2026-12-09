# -*- coding: utf-8 -*-
"""R1-R4 summaries and DDL-G using existing DDL kernels/dose mappings only."""
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import sys, json, time, hashlib, math
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import distance_transform_edt

ROOT=PATHS.archive_root
DDL=PATHS.ddl_final_output
C2=PATHS.closure_v2_root
W2=PATHS.w2_root
OUT=PATHS.ddl_g_output
OUT.mkdir(parents=True,exist_ok=True)
SRC=PATHS.source_tree_root/'results'/'bcr3'/'BCR_FINAL_13'
sys.path.insert(0,str(SRC))
import run_final13_observed as obs
sys.path.insert(0,str(DDL))
import run_ddl_production as ddlprod

SEED=20261206; B=10000; PRIMARY='set_PRIMARY_1005'
G_EDGES=np.array([2,4,6,8,10,15,20,25,30,35,40,50,60],float)
G_BANDS=['(0,2]','(2,4]','(4,6]','(6,8]','(8,10]','(10,15]','(15,20]','(20,25]','(25,30]','(30,35]','(35,40]','(40,50]','(50,60]','(60,+inf)']
K6=['ENVELOPE_INSIDE','OUTSIDE_0_5MM','OUTSIDE_5_10MM','OUTSIDE_10_20MM','OUTSIDE_20_40MM','OUTSIDE_GT40MM']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for z in iter(lambda:f.read(1<<20),b''):h.update(z)
 return h.hexdigest()

def within_pooled(y,p,groups):
 ys=[]; ps=[]; es=[]; ssts=[]
 for ix in groups:
  a=y[ix]; b=p[ix]
  if len(a)<2: continue
  ac=a-a.mean();bc=b-b.mean()
  ys.append((ac*ac).mean());ps.append(((ac-bc)**2).mean());es.append(((a-b)**2).mean());ssts.append((a-a.mean())**2)
 if not ys:return np.nan,np.nan,np.nan,np.nan
 r2w=1-float(np.mean(ps))/float(np.mean(ys)) if np.mean(ys)>1e-15 else np.nan
 grand=float(np.mean([y[ix].mean() for ix in groups]))
 r2=1-float(np.mean(es))/float(np.mean([np.mean((y[ix]-grand)**2) for ix in groups])) if np.mean([np.mean((y[ix]-grand)**2) for ix in groups])>1e-15 else np.nan
 return r2,r2w,float(np.mean(ys)),float(np.mean(ps))

def metric_sufficient(y,p,groups):
 # One row per patient; duplicate bootstrap draws are handled by repeated rows.
 out=[]
 for ix in groups:
  a=y[ix];b=p[ix];ac=a-a.mean();bc=b-b.mean()
  out.append((a.mean(),np.mean(a*a),np.mean((a-b)**2),np.mean((ac-bc)**2),np.mean(ac*ac),len(a)))
 return np.asarray(out,float)

def calc_pooled_from_suff(s):
 mu=s[:,0].mean();den=(s[:,1].mean()-mu*mu);mse=s[:,2].mean()
 return 1-mse/den if den>1e-15 else np.nan
def calc_within_from_suff(s):
 den=s[:,4].mean();mse=s[:,3].mean()
 return 1-mse/den if den>1e-15 else np.nan
def bootstrap_pair(y,p,groups,seed=SEED,B=B):
 suf=metric_sufficient(y,p,groups); rng=np.random.default_rng(seed);ix=rng.integers(0,len(suf),size=(B,len(suf)))
 po=np.array([calc_pooled_from_suff(suf[z]) for z in ix]); wi=np.array([calc_within_from_suff(suf[z]) for z in ix])
 return {'pooled_ci_low':float(np.nanquantile(po,.025)),'pooled_ci_high':float(np.nanquantile(po,.975)),
         'within_ci_low':float(np.nanquantile(wi,.025)),'within_ci_high':float(np.nanquantile(wi,.975)),
         'bootstrap_B':B,'seed':seed}

def weighted_quantile(x,w,q):
 x=np.asarray(x,float);w=np.asarray(w,float);m=np.isfinite(x)&np.isfinite(w)&(w>0);x=x[m];w=w[m]
 if not len(x):return np.nan
 ix=np.argsort(x);x=x[ix];w=w[ix];cw=np.cumsum(w)/w.sum()
 return float(np.interp(q,cw,x))

def read_primary():
 u=pd.read_csv(DDL/'DDL_UNIT_RECONSTRUCTION.csv')
 return u[u[PRIMARY].astype(bool)].copy()

def r1_r3():
 u=read_primary(); l=pd.read_csv(DDL/'DDL_P3_LOPO_PREDICTION.csv')
 l=l[l.set_PRIMARY_1005.astype(bool)].copy()
 pairs=[('TRK_GEO','delta_TRK_minus_GEO585_HIST_Gy','delta_tilde_TRK_minus_GEO585_HIST_Gy','delta_LOPO_TRK_GEO_Gy'),
        ('TRK_GISO','delta_TRK_minus_GISO585_Gy','delta_tilde_TRK_minus_GISO585_Gy','delta_LOPO_TRK_GISO_Gy')]
 r1=[];patients=[];r3=[]
 for j,(name,yc,pc,lc) in enumerate(pairs):
  q=u[['patient_id','dkt_region',yc,pc]].merge(l[['patient_id','dkt_region',lc]],on=['patient_id','dkt_region'],validate='one_to_one')
  for phase,predcol in [('P1',pc),('P3_LOPO',lc)]:
   z=q.dropna(subset=[yc,predcol]).copy();pids=sorted(z.patient_id.unique());groups=[np.flatnonzero(z.patient_id.to_numpy()==pid) for pid in pids]
   y=z[yc].to_numpy(float);p=z[predcol].to_numpy(float);po,wi,varw,ssew=within_pooled(y,p,groups);ci=bootstrap_pair(y,p,groups,SEED+j*100+B*(phase=='P3_LOPO'))
   r1.append({'comparison':name,'phase':phase,'n_units':len(z),'n_patients':len(pids),'pooled_R2':po,'within_R2':wi,'within_observed_variance_Gy2':varw,'within_residual_MSE_Gy2':ssew,**ci})
   for pid,ix in zip(pids,groups):
    a=y[ix];b=p[ix];ac=a-a.mean();bc=b-b.mean();den=float(np.mean(ac*ac));r2=1-float(np.mean((ac-bc)**2))/den if len(a)>=2 and den>1e-15 else np.nan
    patients.append({'comparison':name,'phase':phase,'patient_id':int(pid),'n_units':len(ix),'within_observed_variance_Gy2':den,'within_R2':r2,'status':'ESTIMABLE' if len(ix)>=2 and den>1e-15 else 'NOT_ESTIMABLE_LOW_N_OR_ZERO_WITHIN_VARIANCE','meets_n8_summary':bool(len(ix)>=8)})
  # Exact error-scale summaries: same 978 rows, patient equal.
  z=q.dropna(subset=[yc,pc]).copy();delta=z[yc].to_numpy(float);err=np.abs(delta-z[pc].to_numpy(float));groups=[np.flatnonzero(z.patient_id.to_numpy()==pid) for pid in sorted(z.patient_id.unique())]
  patient_abs=[];patient_sq=[];patient_q90=[];patient_q95=[];patient_over=[];ww=[]
  for ix in groups:
   patient_abs.append(np.mean(np.abs(delta[ix])));patient_sq.append(np.mean(delta[ix]**2));patient_q90.append(np.quantile(np.abs(delta[ix]-z[pc].to_numpy(float)[ix]),.9));patient_q95.append(np.quantile(np.abs(delta[ix]-z[pc].to_numpy(float)[ix]),.95));patient_over.append(np.mean(err[ix]>3));ww.extend([1/(len(groups)*len(ix))]*len(ix))
  r3.append({'comparison':name,'n_units':len(z),'n_patients':z.patient_id.nunique(),
   'actual_abs_delta_patient_equal_MAE_Gy':float(np.mean(patient_abs)),'actual_delta_patient_equal_RMSE_Gy':float(np.sqrt(np.mean(patient_sq))),
   'residual_abs_patient_equal_MAE_Gy':float(np.mean([np.mean(err[ix]) for ix in groups])),'residual_patient_equal_RMSE_Gy':float(np.sqrt(np.mean([np.mean(err[ix]**2) for ix in groups]))),
   'residual_patient_within_Q90_median_Gy':float(np.median(patient_q90)),'residual_patient_within_Q95_median_Gy':float(np.median(patient_q95)),
   'actual_abs_delta_patient_equal_Q90_Gy':weighted_quantile(np.abs(delta),ww,.9),'actual_abs_delta_patient_equal_Q95_Gy':weighted_quantile(np.abs(delta),ww,.95),
   'residual_abs_patient_equal_Q90_Gy':weighted_quantile(err,ww,.9),'residual_abs_patient_equal_Q95_Gy':weighted_quantile(err,ww,.95),
    'residual_gt3_units':int((err>3).sum()),'residual_gt3_unit_fraction':float(np.mean(err>3)),'patient_equal_residual_gt3_fraction':float(np.mean(patient_over))})
  # Per-patient DDL input error audit.
  ptab=pd.DataFrame({'patient_id':z.patient_id,'residual_abs_Gy':err})
  for pid,g in ptab.groupby('patient_id'):
   patients.append({'comparison':name,'phase':'P1_residual_distribution','patient_id':int(pid),'n_units':len(g),'within_observed_variance_Gy2':np.nan,'within_R2':np.nan,'status':'RESIDUAL_DISTRIBUTION','meets_n8_summary':bool(len(g)>=8),'residual_abs_MAE_Gy':float(g.residual_abs_Gy.mean()),'residual_abs_Q90_Gy':float(g.residual_abs_Gy.quantile(.9)),'residual_abs_Q95_Gy':float(g.residual_abs_Gy.quantile(.95)),'residual_gt3_fraction':float((g.residual_abs_Gy>3).mean())})
 pd.DataFrame(r1).to_csv(OUT/'DDL_R1_WITHIN.csv',index=False)
 pd.DataFrame(patients).to_csv(OUT/'DDL_R1_PATIENT_LEVEL.csv',index=False)
 pd.DataFrame(r3).to_csv(OUT/'DDL_R3_ERRORS.csv',index=False)
 return u,l

def lesion_sources(pids):
 pre=pd.read_csv(W2/'w2_72_input_preflight.csv',dtype={'patient_id':int}).set_index('patient_id')
 rows=[]
 att=ROOT/'results/bcr3/w2_three_case_real_20261124/attempt_20261124_05'
 for pid in pids:
  sid=f'{pid:03d}';p=W2/'patients'/sid
  pre_row=pre.loc[int(pid)] if int(pid) in pre.index else None
  recorded_raw=Path(str(pre_row.gtv_path)) if pre_row is not None and pd.notna(pre_row.gtv_path) else Path()
  raw_fallback=PATHS.raw_data_root/sid/'t0'/f'{pid}_t0_gtv.nii.gz'
  raw=recorded_raw if recorded_raw.is_file() else raw_fallback
  if (p/'mapped_gtv.nii.gz').is_file():
   mapped=p/'mapped_gtv.nii.gz';man=json.loads((p/'patient_manifest.json').read_text(encoding='utf-8'))
   transform=p/'template_to_patient_fixed_to_moving.h5';mapsha=man.get('transform_sha256');sourceclass='CFB t0 GTV NIfTI, aligned via W2 patient-to-template transform'
  else:
   mapped=att/'patient_to_template_transforms'/sid/'gtv_in_DKTgrid.nii.gz';transform=att/'patient_to_template_transforms'/sid/'template_to_patient_fixed_to_moving.h5';mapsha=sha(transform) if transform.is_file() else None;sourceclass='CFB t0 GTV NIfTI, existing ATTEMPT05 template mapping'
  rows.append({'patient_id':pid,'raw_t0_gtv_path':str(raw),'raw_exists':raw.is_file(),'raw_sha256':sha(raw) if raw.is_file() else None,
   'mapped_mask_path':str(mapped),'mapped_exists':mapped.is_file(),'mapped_sha256':sha(mapped) if mapped.is_file() else None,
   'transform_path':str(transform),'transform_exists':transform.is_file(),'transform_sha256':mapsha,
   'source_class':sourceclass,'source_origin':'official CFB-GBM t0 GTV segmentation based on t0 T1Gd; not RTSTRUCT in local assets',
   'dose_derived':'NO: source is T1Gd-based GTV segmentation, not dose/95%Rx envelope',
   'individual_preRT_date_verified':'NO; dataset labels t0/pre-treatment, individual calendar date not independently verified'})
 return pd.DataFrame(rows)

def write_lesion_report(src):
 src.to_csv(OUT/'LESION_PROVENANCE.csv',index=False)
 allok=bool(src.raw_exists.all() and src.mapped_exists.all() and src.transform_exists.all())
 report=f'''# LESION_PROVENANCE\n\n## 判定\n\n现有病灶锚点来自CFB-GBM的`t0` GTV NIfTI，官方数据构建代码注明该GTV分割基于T1Gd；本地映射掩膜通过既有W2或ATTEMPT05空间变换映射至剂量/模板网格。没有发现本地RTSTRUCT原件。掩膜不是由95%Rx包络或剂量场推导。逐患者输入、映射文件、变换、SHA-256见`LESION_PROVENANCE.csv`。\n\n- 目标分析患者：{len(src)}；原始t0 GTV可用：{int(src.raw_exists.sum())}；既有映射GTV可用：{int(src.mapped_exists.sum())}；映射变换可用：{int(src.transform_exists.sum())}。\n- 映射文件与对应患者剂量网格在计算时逐例校验shape及affine；核支持仍按原DDL `W05 ∩ valid dose ∩ non-lesion` 门槛裁剪和区域内归一化。\n- 数据集级官方材料将t0定义为治疗前影像；但本地不能独立证实每位患者的真实扫描日与首次放疗日期顺序。因此DDL-G解释为基线影像GTV锚定的回顾性距离约化，不称个体时间顺序已独立核实。\n- 来源条件：{ '满足基线T1Gd影像GTV、非剂量派生条件，可执行限定性DDL-G' if allok else '至少有患者缺少可追溯资产，DDL-G仅在可用共同集合执行并报告分母' }。\n\n## 溯源证据\n\n- 输入索引：`results/bcr3/w2_production_final/w2_72_input_preflight.csv`（t0 T1Gd与GTV路径、大小和哈希）。\n- 映射：`results/bcr3/w2_production_final/patients/{{PID}}/mapped_gtv.nii.gz`及`patient_manifest.json`；特殊复用病例记录在逐例CSV。\n- 官方源代码快照：`results/bcr3/cfb_provenance_aspera_20261122/official_source_code_snapshot/segmentation/generate_cfb-gbm_dataset_for_nnUNetv2.ipynb`，其文本说明GTV为基于T1Gd的分割，并将既有GTV NIfTI复制到数据集标签目录。\n- 本地原始DICOM清点未发现RTSTRUCT系列；本分析不把NIfTI称为RTSTRUCT。\n'''
 (OUT/'LESION_PROVENANCE.md').write_text(report,encoding='utf-8')
 return allok

def make_bins(distance,edges):
 out=np.searchsorted(edges,distance,side='left').astype(np.int8)
 return np.where((distance>0)&np.isfinite(distance),out,-1).astype(np.int8)

def load_six_masses(pairs):
 sh=pd.read_csv(C2/'full_shell_exact_mass_condition_dose_by_shell.csv')
 rows=[]
 for cmpn,pairname in [('TRK_minus_GEO','TRK_GEO_HIST'),('TRK_minus_GISO','TRK_GISO')]:
  q=sh[sh.comparison.eq(cmpn)]
  for (pid,rid),g in q.groupby(['patient_id','dkt_region']):
   if len(g)!=6:continue
   g=g.set_index('shell').reindex(K6)
   if g.m_T.isna().any() or g.m_G.isna().any():continue
   for j,s in enumerate(K6):rows.append({'patient_id':int(pid),'dkt_region':int(rid),'comparison':pairname,'shell_index':j,'mass_TRK':float(g.loc[s,'m_T']),'mass_comparator':float(g.loc[s,'m_G'])})
 return pd.DataFrame(rows)

def aggregate_metrics(df,yp,pp,comparison,K,common_keys=None):
 q=df.dropna(subset=[yp,pp]).copy()
 if common_keys is not None:q=q[q.set_index(['patient_id','dkt_region']).index.isin(common_keys)]
 groups=[np.flatnonzero(q.patient_id.to_numpy()==pid) for pid in sorted(q.patient_id.unique())]
 y=q[yp].to_numpy(float);p=q[pp].to_numpy(float)
 po,wi,_,_=within_pooled(y,p,groups);ci=bootstrap_pair(y,p,groups,SEED+K+sum(map(ord,comparison)))
 err=y-p
 return {'comparison':comparison,'K':K,'n_units':len(q),'n_patients':q.patient_id.nunique(),'pooled_R2':po,'within_R2':wi,
         'residual_MAE_Gy':float(np.mean([np.mean(np.abs(err[ix])) for ix in groups])),'residual_RMSE_Gy':float(np.sqrt(np.mean([np.mean(err[ix]**2) for ix in groups]))),**ci},q

def r2_nested(u,patient_curves):
 b=pd.read_csv(DDL/'DDL_UNIT_BAND_MASS_DOSE.csv')
 c=patient_curves.set_index(['patient_id','band_index'])
 primary_keys=set(map(tuple,u[['patient_id','dkt_region']].astype(int).to_numpy()))
 b=b[[tuple(x) in primary_keys for x in b[['patient_id','dkt_region']].astype(int).to_numpy()]].copy()
 specs={'K2':[list(range(0,4)),list(range(4,14))],
        'K3':[list(range(0,4)),list(range(4,9)),list(range(9,14))],
        'K14':[[i] for i in range(14)]}
 rows=[];per=[]
 for kn,groups in specs.items():
  for kernel,pairname,actualcol in [('GEO585_HIST','TRK_GEO_HIST','delta_TRK_minus_GEO585_HIST_Gy'),('GEO585_VE','TRK_GEO_VE','delta_TRK_minus_GEO585_VE_Gy'),('GISO585','TRK_GISO','delta_TRK_minus_GISO585_Gy')]:
   km=b[b.kernel.isin(['TRK585',kernel])].copy()
   # Convert the original 14 masses to this nested partition; recompute each shared mu
   # from patient atlas-support voxel volume, never average the original band means.
   mp={}
   for gidx,inds in enumerate(groups):
    for i in inds:mp[i]=gidx
   km['group']=km.band_index.astype(int).map(mp)
   mu_by={}
   pids=km.patient_id.unique()
   for pid in pids:
    for gi,inds in enumerate(groups):
     sub=c.loc[(pid,slice(min(inds),max(inds)))] if False else None
     ix=[(pid,i) for i in inds if (pid,i) in c.index]
     vv=c.loc[ix]
     # Recompute pooled spatial mean with band voxel volumes (volume weighted).
     valid=vv[(vv.brain_volume_mm3>0)&np.isfinite(vv.mu_EQD2_Gy)]
     vol=float(valid.brain_volume_mm3.sum());mu=float((valid.brain_volume_mm3*valid.mu_EQD2_Gy).sum()/vol) if vol>0 else np.nan
     mu_by[(int(pid),gi)]=mu
   for key,g in km.groupby(['patient_id','dkt_region']):
    pkey=(int(key[0]),int(key[1])); vals={}
    for kname in ['TRK585',kernel]:
     ss=g[g.kernel.eq(kname)].groupby('group').kernel_mass.sum()
     mass=np.zeros(len(groups),float)
     for gi,x in ss.items():mass[int(gi)]=float(x)
     miss=[gi for gi,m in enumerate(mass) if m>1e-12 and not np.isfinite(mu_by.get((pkey[0],gi),np.nan))]
     vals[kname]=(mass,miss)
    ok=not vals['TRK585'][1] and not vals[kernel][1]
    pred=np.nan
    if ok:pred=sum((vals['TRK585'][0][gi]-vals[kernel][0][gi])*mu_by[(pkey[0],gi)] for gi in range(len(groups)))
    actualrow=u[(u.patient_id==pkey[0])&(u.dkt_region==pkey[1])]
    actual=float(actualrow.iloc[0][actualcol]) if len(actualrow) else np.nan
    per.append({'patient_id':pkey[0],'dkt_region':pkey[1],'comparison':pairname,'K_scheme':kn,'delta_N':actual,'delta_N_hat':pred,'valid':ok,'missing_groups': '' if ok else '|'.join(map(str,vals['TRK585'][1]+vals[kernel][1]))})
  # output below uses per-unit reconstructions
 p=pd.DataFrame(per)
 # Maintain the same unit set across K for paired K14-K2 comparisons.
 for pair in p.comparison.unique():
  pp=p[p.comparison.eq(pair)]
  keysets={k:set(map(tuple,z[['patient_id','dkt_region']].astype(int).to_numpy())) for k,z in pp.groupby('K_scheme')}
  common=set.intersection(*keysets.values())
  for k,z in pp.groupby('K_scheme'):
   met,_=aggregate_metrics(z,'delta_N','delta_N_hat',pair,int(k[1:]),common)
   rows.append({'analysis':'NESTED_DISTANCE_BANDS','scheme':k,**met,'paired_K_all_valid_n':len(common),'status':'ESTIMABLE' if met['n_units'] else 'NOT_ESTIMABLE'})
  # Paired bootstrap for R2(K14)-R2(K2) on common cells and same patient draws.
  tab={k:z[z.set_index(['patient_id','dkt_region']).index.isin(common)].copy() for k,z in pp.groupby('K_scheme')}
  ids=sorted(set(tab['K2'].patient_id)&set(tab['K14'].patient_id));groups=[np.flatnonzero(tab['K2'].patient_id.to_numpy()==pid) for pid in ids]
  y=tab['K2'].delta_N.to_numpy(float);p2=tab['K2'].delta_N_hat.to_numpy(float);p14=tab['K14'].delta_N_hat.to_numpy(float)
  r2_2=within_pooled(y,p2,groups)[0];r2_14=within_pooled(y,p14,groups)[0]
  suf2=metric_sufficient(y,p2,groups);suf14=metric_sufficient(y,p14,groups);rng=np.random.default_rng(SEED+991+sum(map(ord,pair)));ix=rng.integers(0,len(ids),size=(B,len(ids)))
  dif=[]
  for zz in ix:dif.append(calc_pooled_from_suff(suf14[zz])-calc_pooled_from_suff(suf2[zz]))
  rows.append({'analysis':'PAIRED_INCREMENT_K14_MINUS_K2','scheme':'K14-K2','comparison':pair,'n_units':len(common),'n_patients':len(ids),'R2_K2':r2_2,'R2_K14':r2_14,'delta_R2':r2_14-r2_2,'delta_R2_CI_low':float(np.nanquantile(dif,.025)),'delta_R2_CI_high':float(np.nanquantile(dif,.975)),'bootstrap_B':B,'seed':SEED+991+sum(map(ord,pair)),'status':'ESTIMABLE'})
 p.to_csv(OUT/'DDL_R2_NESTED_UNIT_RESULTS.csv',index=False)
 pd.DataFrame(rows).to_csv(OUT/'DDL_R2_NESTED.csv',index=False)
 return p,pd.DataFrame(rows)

def compute_patient_aux(pid,assets,atlas,primary_regions):
 wimg,W,roiids,dkt,pwm,tf,cats,shell_cache,wids,trk,geo,weight,vmap=assets
 im,phys,eq,lesion,valid,nfx,rx,dosesrc=obs.load_dose(pid)
 if tuple(im.shape[:3])!=tuple(W.shape) or not np.allclose(im.affine,wimg.affine,atol=1e-5,rtol=0):raise RuntimeError('dose/template grid mismatch '+str(pid))
 sid=f'{pid:03d}'
 if dosesrc=='W2_FINAL': lesion_img=nib.load(str(W2/'patients'/sid/'mapped_gtv.nii.gz'))
 else: lesion_img=nib.load(str(ROOT/'results/bcr3/w2_three_case_real_20261124/attempt_20261124_05'/'patient_to_template_transforms'/sid/'gtv_in_DKTgrid.nii.gz'))
 if tuple(lesion_img.shape[:3])!=tuple(im.shape[:3]) or not np.allclose(lesion_img.affine,im.affine,atol=1e-5,rtol=0):
  raise RuntimeError(f'mapped GTV/dose grid mismatch patient={pid}')
 del lesion_img
 lesion=np.asarray(lesion,bool);valid=np.asarray(valid,bool)&np.isfinite(phys)&np.isfinite(eq)
 spacing=tuple(map(float,im.header.get_zooms()[:3]));voxelvol=float(abs(np.linalg.det(im.affine[:3,:3])))
 env=valid&(phys>=.95*rx)
 if env.any():
  sdout=distance_transform_edt(~env,sampling=spacing)-.5*min(spacing);sdin=-(distance_transform_edt(env,sampling=spacing)-.5*min(spacing));sdenv=np.where(env,sdin,sdout).astype(np.float32);del sdout,sdin
 else:sdenv=np.full(phys.shape,np.nan,np.float32)
 # External distance to the mapped T1Gd-based GTV boundary; exclude lesion voxels.
 if lesion.any():sdl=distance_transform_edt(~lesion,sampling=spacing)-.5*min(spacing);sdl[lesion]=np.nan;sdl=sdl.astype(np.float32)
 else:sdl=np.full(phys.shape,np.nan,np.float32)
 idx6=np.full(phys.shape,5,np.int8);idx6[sdenv<=0]=0;idx6[(sdenv>0)&(sdenv<=5)]=1;idx6[(sdenv>5)&(sdenv<=10)]=2;idx6[(sdenv>10)&(sdenv<=20)]=3;idx6[(sdenv>20)&(sdenv<=40)]=4;idx6[~np.isfinite(sdenv)]=-1
 gm=make_bins(sdl,G_EDGES)
 support=atlas&valid&(~lesion)&np.isfinite(eq)
 # Exact independent distance-band means, weighted by physical voxel volume.
 def band_curve(bi,nb,mask):
  ids=np.flatnonzero(mask.ravel()&(bi.ravel()>=0));bb=bi.ravel()[ids];dd=eq.ravel()[ids].astype(np.float64)
  vol=np.bincount(bb,weights=np.full(len(ids),voxelvol),minlength=nb);dose=np.bincount(bb,weights=dd*voxelvol,minlength=nb)
  return np.divide(dose,vol,out=np.full(nb,np.nan),where=vol>0),vol
 mu6,v6=band_curve(idx6,6,support);mug,vg=band_curve(gm,14,support)
 omega=(W&valid&(~lesion)).ravel()
 trkreg,_=obs.composite(trk,weight,W.ravel(),omega,omega.size)
 georeg,_=obs.composite(geo,weight,W.ravel(),omega,omega.size)
 iso=obs.make_iso(trkreg,dkt,roiids,W.ravel(),omega,shell_cache,wids,None)
 maps={'TRK585':trkreg,'GEO585_HIST':georeg,'GISO585':iso}
 out=[];curves=[]
 for j,name in enumerate(G_BANDS):curves.append({'patient_id':pid,'band_index':j,'distance_band':name,'mu_EQD2_Gy':mug[j] if np.isfinite(mug[j]) else np.nan,'brain_volume_mm3':vg[j]})
 for r in primary_regions:
  mm={}; actual={}
  for kn in maps:
   if r not in maps[kn]:continue
   ids,kw,den,ratio=maps[kn][r];ids=np.asarray(ids,int);kw=np.asarray(kw,float);actual[kn]=float(np.dot(kw,eq.ravel()[ids].astype(np.float64)))
   binix=gm.ravel()[ids];bad=binix<0
   if bad.any():mm[kn]=None;continue
   mass=np.bincount(binix,weights=kw,minlength=14).astype(float);miss=[b for b in range(14) if mass[b]>1e-12 and not np.isfinite(mug[b])]
   if miss:mm[kn]=None;continue
   mm[kn]=(mass,float(np.dot(mass,np.nan_to_num(mug,nan=0))),float(kw.sum()),float(ratio))
  row={'patient_id':pid,'dkt_region':int(r),'lesion_voxels':int(lesion.sum()),'envelope_voxels':int(env.sum()),'dose_source':dosesrc,'nfx_planned':nfx,'Rx_Gy':rx,'voxel_volume_mm3':voxelvol}
  for kn in ['TRK585','GEO585_HIST','GISO585']:
   row[kn+'_N_actual']=actual.get(kn,np.nan);row[kn+'_N_tilde_G']=mm[kn][1] if mm.get(kn) is not None else np.nan;row[kn+'_epsilon_G']=row[kn+'_N_actual']-row[kn+'_N_tilde_G'] if np.isfinite(row[kn+'_N_tilde_G']) else np.nan;row[kn+'_kernel_mass_G']=mm[kn][2] if mm.get(kn) is not None else np.nan;row[kn+'_valid_support_ratio']=mm[kn][3] if mm.get(kn) is not None else np.nan
   if mm.get(kn) is not None:
    for b,x in enumerate(mm[kn][0]):row[kn+'_mass_b'+str(b)]=float(x)
  out.append(row)
 del im,phys,eq,lesion,valid,sdenv,sdl,idx6,gm,support,omega,maps,trkreg,georeg,iso
 return out,curves,mu6,v6

def do_ddl_g(u,src,run=True):
 if not run:
  (OUT/'DDL_G_CANCELLED.md').write_text('DDL-G canceled by frozen source rule; see LESION_PROVENANCE.md.\n',encoding='utf-8');return None
 spec='''# DDL-G frozen analysis spec\n\nAnchor: existing CFB baseline t0 T1Gd-derived GTV NIfTI, mapped by the already frozen patient-to-template transform. The GTV is not derived from dose or the 95%-Rx envelope. The analysis is described as baseline-imaging-GTV anchored; patient-specific calendar timing is not independently verified.\n\nPopulation: fixed DDL primary set (original 978 patient×region units, 61 patients), restricted only to source/mapping and DDL-G support validity. All envelope-anchored comparisons are re-extracted on the exact same valid units. No Y, follow-up volumes, follow-up labels, registration, new segmentation, or new kernel generation.\n\nDistance: exterior physical Euclidean distance to mapped lesion mask boundary, using existing half-minimum-voxel boundary convention; lesion voxels excluded. Bands are (0,2], (2,4], (4,6], (6,8], (8,10], (10,15], (15,20], (20,25], (25,30], (30,35], (35,40], (40,50], (50,60], (60,+∞) mm. Atlas brain support, valid dose, lesion exclusion, and kernel normalization exactly follow DDL_SPEC.\n\nEstimands: G1 same patient-equal pooled and patient-within R² for TRK−GEO, TRK−G_iso; G2 LOPO curves using training-only median μ/Rx_EQD2 per band, including N_TRK; G3 paired patient-bootstrap ΔR²=R²_envelope−R²_G on the identical units. Bootstrap B=10,000, seed=20261206.\n\nValidation: |N−Nhat−epsilon|<1e-9 Gy; band mass sums to existing legal kernel mass; original N agrees with DDL unit values within 1e-5 Gy. Empty band μ is never imputed.\n'''
 (OUT/'DDL_G_SPEC.md').write_text(spec,encoding='utf-8');(OUT/'DDL_G_SPEC.sha256').write_text(sha(OUT/'DDL_G_SPEC.md')+'  DDL_G_SPEC.md\n',encoding='utf-8')
 pids=sorted(u.patient_id.unique().astype(int));regions={int(pid):sorted(u[u.patient_id.eq(pid)].dkt_region.astype(int).tolist()) for pid in pids}
 assets=obs.load_assets();wimg,W,roiids,dkt,pwm,tf,cats,shell_cache,wids,trk,geo,weight,vmap=assets;atlas,_,_=ddlprod.atlas_masks(wimg,dkt)
 allsrc=lesion_sources(sorted(u.patient_id.unique().astype(int)));write_lesion_report(allsrc)
 # Restrict to actually provenance-qualified and mapped masks.
 eligible=set(allsrc.loc[allsrc.raw_exists&allsrc.mapped_exists&allsrc.transform_exists,'patient_id'].astype(int))
 full_units=OUT/'DDL_G_UNIT_RECONSTRUCTION.csv';full_curves=OUT/'DDL_G_PATIENT_CURVES.csv';full_runtime=OUT/'DDL_G_RUNTIME.csv'
 expected_units=int(u[u.patient_id.isin(eligible)].shape[0])
 if full_units.is_file() and full_curves.is_file() and pd.read_csv(full_units).shape[0]==expected_units:
  g_units=pd.read_csv(full_units).to_dict('records');curves=pd.read_csv(full_curves).to_dict('records')
  runtime=pd.read_csv(full_runtime).to_dict('records') if full_runtime.is_file() else []
  print('DDL-G patient kernels loaded from completed checkpoints',len(runtime),'/',len(pids),flush=True)
 else:
  g_units=[];curves=[];runtime=[]
  partial_units=OUT/'DDL_G_UNIT_RECONSTRUCTION.partial.csv';partial_curves=OUT/'DDL_G_PATIENT_CURVES.partial.csv';partial_runtime=OUT/'DDL_G_RUNTIME.partial.csv'
  if partial_units.is_file() and partial_curves.is_file() and partial_runtime.is_file():
   g_units=pd.read_csv(partial_units).to_dict('records');curves=pd.read_csv(partial_curves).to_dict('records');runtime=pd.read_csv(partial_runtime).to_dict('records')
  done=set(int(x['patient_id']) for x in runtime if x.get('status')=='COMPLETED')
  for k,pid in enumerate(pids,1):
   if pid not in eligible or pid in done:continue
   t=time.time();rows,cr,mu6,v6=compute_patient_aux(pid,assets,atlas,regions[pid]);g_units.extend(rows);curves.extend(cr)
   runtime.append({'patient_id':pid,'elapsed_seconds':time.time()-t,'n_regions':len(rows),'status':'COMPLETED'});print('DDL-G',k,'/',len(pids),'patient',pid,'sec',round(time.time()-t,2),flush=True)
   pd.DataFrame(g_units).to_csv(partial_units,index=False)
   pd.DataFrame(curves).to_csv(partial_curves,index=False)
   pd.DataFrame(runtime).to_csv(partial_runtime,index=False)
 gu=pd.DataFrame(g_units);gc=pd.DataFrame(curves);pd.DataFrame(runtime).to_csv(OUT/'DDL_G_RUNTIME.csv',index=False)
 gu.to_csv(OUT/'DDL_G_UNIT_RECONSTRUCTION.csv',index=False);gc.to_csv(OUT/'DDL_G_PATIENT_CURVES.csv',index=False)
 # G1 envelope versus lesion-anchor same valid units.
 merged=gu.merge(u[['patient_id','dkt_region','delta_TRK_minus_GEO585_HIST_Gy','delta_TRK_minus_GEO585_VE_Gy','delta_TRK_minus_GISO585_Gy','delta_tilde_TRK_minus_GEO585_HIST_Gy','delta_tilde_TRK_minus_GEO585_VE_Gy','delta_tilde_TRK_minus_GISO585_Gy']],on=['patient_id','dkt_region'],validate='one_to_one')
 gsum=[];g1pred={}
 for comp,a,b,envpred in [('TRK_GEO','TRK585_N_actual','GEO585_HIST_N_actual','delta_tilde_TRK_minus_GEO585_HIST_Gy'),('TRK_GISO','TRK585_N_actual','GISO585_N_actual','delta_tilde_TRK_minus_GISO585_Gy')]:
  z=merged.dropna(subset=[a,b,'TRK585_N_tilde_G','GEO585_HIST_N_tilde_G' if comp=='TRK_GEO' else 'GISO585_N_tilde_G']).copy()
  compcol='delta_TRK_minus_GEO585_HIST_Gy' if comp=='TRK_GEO' else 'delta_TRK_minus_GISO585_Gy'
  gpredcol='delta_G_TRK_minus_GEO585_HIST' if comp=='TRK_GEO' else 'delta_G_TRK_minus_GISO585'
  z[gpredcol]=z['TRK585_N_tilde_G']-(z['GEO585_HIST_N_tilde_G'] if comp=='TRK_GEO' else z['GISO585_N_tilde_G'])
  pids2=sorted(z.patient_id.unique());groups=[np.flatnonzero(z.patient_id.to_numpy()==p) for p in pids2];y=z[compcol].to_numpy(float)
  for label,predcol in [('ENVELOPE',envpred),('LESION_GTV',gpredcol)]:
   yy=z[compcol].to_numpy(float);pp=z[predcol].to_numpy(float);po,wi,_,_=within_pooled(yy,pp,groups);ci=bootstrap_pair(yy,pp,groups,SEED+13+len(gsum))
   gsum.append({'estimand':'G1','comparison':comp,'anchor':label,'n_units':len(z),'n_patients':len(pids2),'pooled_R2':po,'within_R2':wi,**ci})
  g1pred[comp]=z[['patient_id','dkt_region',compcol,envpred,gpredcol]].copy()
 # G2 LOPO: use lesion μ/Rx-EQD2 curve from training patients only.
 rx=pd.read_csv(DDL/'DDL_PATIENT_DISTANCE_CURVES.csv')[['patient_id','Rx_EQD2_ab2_Gy','whole_atlas_mean_EQD2_Gy']].drop_duplicates('patient_id').set_index('patient_id')
 predrows=[]
 for pid in pids:
  if pid not in eligible:continue
  train=[x for x in pids if x!=pid and x in eligible];zcurve=gc[gc.patient_id.eq(pid)].set_index('band_index');mpid=gu[gu.patient_id.eq(pid)]
  rxt=float(rx.loc[pid,'Rx_EQD2_ab2_Gy']); norms=[]
  for qpid in train:
   qcurve=gc[gc.patient_id.eq(qpid)].set_index('band_index').mu_EQD2_Gy.to_numpy(float);rq=float(rx.loc[qpid,'Rx_EQD2_ab2_Gy']);norms.append(qcurve/rq if rq>0 else np.full(14,np.nan))
  norms=np.asarray(norms);support=np.isfinite(norms).sum(axis=0);mup=np.nanmedian(norms,axis=0)*rxt
  for rr in mpid.itertuples():
   rec={'patient_id':pid,'dkt_region':int(rr.dkt_region),'n_training_patients':len(train),'Rx_EQD2_test_Gy':rxt,'min_training_band_support':int(support.min())}
   for kn in ['TRK585','GEO585_HIST','GISO585']:
    masses=np.array([getattr(rr,kn+'_mass_b'+str(b),np.nan) for b in range(14)],float)
    invalid=bool(np.any(~np.isfinite(masses)) or np.any((masses>1e-12)&~np.isfinite(mup)))
    rec[kn+'_N_LOPO_G_Gy']=np.nan if invalid else float(np.dot(masses,np.nan_to_num(mup,nan=0)))
   rec['delta_LOPO_G_TRK_GEO_Gy']=rec['TRK585_N_LOPO_G_Gy']-rec['GEO585_HIST_N_LOPO_G_Gy'] if np.isfinite(rec['TRK585_N_LOPO_G_Gy']) and np.isfinite(rec['GEO585_HIST_N_LOPO_G_Gy']) else np.nan
   rec['delta_LOPO_G_TRK_GISO_Gy']=rec['TRK585_N_LOPO_G_Gy']-rec['GISO585_N_LOPO_G_Gy'] if np.isfinite(rec['TRK585_N_LOPO_G_Gy']) and np.isfinite(rec['GISO585_N_LOPO_G_Gy']) else np.nan
   # Matched envelope predictions copied only for the exact common units.
   envmatch=pd.read_csv(DDL/'DDL_P3_LOPO_PREDICTION.csv')
   ee=envmatch[(envmatch.patient_id.eq(pid))&(envmatch.dkt_region.eq(int(rr.dkt_region)))].iloc[0]
   rec['TRK585_N_LOPO_ENV_Gy']=ee.TRK585_N_LOPO_EQD2_Gy;rec['GEO585_HIST_N_LOPO_ENV_Gy']=ee.GEO585_HIST_N_LOPO_EQD2_Gy;rec['GISO585_N_LOPO_ENV_Gy']=ee.GISO585_N_LOPO_EQD2_Gy
   rec['delta_LOPO_ENV_TRK_GEO_Gy']=ee.delta_LOPO_TRK_GEO_Gy;rec['delta_LOPO_ENV_TRK_GISO_Gy']=ee.delta_LOPO_TRK_GISO_Gy
   rec['TRK585_N_actual']=rr.TRK585_N_actual;rec['GEO585_HIST_N_actual']=rr.GEO585_HIST_N_actual;rec['GISO585_N_actual']=rr.GISO585_N_actual
   rec['delta_actual_TRK_GEO_Gy']=rr.TRK585_N_actual-rr.GEO585_HIST_N_actual;rec['delta_actual_TRK_GISO_Gy']=rr.TRK585_N_actual-rr.GISO585_N_actual
   predrows.append(rec)
 lp=pd.DataFrame(predrows);lp.to_csv(OUT/'DDL_G_LOPO_PREDICTIONS.csv',index=False)
 for cmpn,yt,pg,pe in [('TRK_GEO','delta_actual_TRK_GEO_Gy','delta_LOPO_G_TRK_GEO_Gy','delta_LOPO_ENV_TRK_GEO_Gy'),('TRK_GISO','delta_actual_TRK_GISO_Gy','delta_LOPO_G_TRK_GISO_Gy','delta_LOPO_ENV_TRK_GISO_Gy')]:
  z=lp.dropna(subset=[yt,pg,pe]);ids=sorted(z.patient_id.unique());groups=[np.flatnonzero(z.patient_id.to_numpy()==p) for p in ids]
  for anchor,predcol in [('LESION_GTV',pg),('ENVELOPE',pe)]:
   y=z[yt].to_numpy(float);p=z[predcol].to_numpy(float);po,wi,_,_=within_pooled(y,p,groups);ci=bootstrap_pair(y,p,groups,SEED+222+len(gsum));gsum.append({'estimand':'G2_DELTA_LOPO','comparison':cmpn,'anchor':anchor,'n_units':len(z),'n_patients':len(ids),'pooled_R2':po,'within_R2':wi,**ci,'MAE_Gy':float(np.mean([np.mean(np.abs(y[ix]-p[ix])) for ix in groups])),'RMSE_Gy':float(np.sqrt(np.mean([np.mean((y[ix]-p[ix])**2) for ix in groups])))} )
  # N_TRK LOPO actual R2 and MAE
  zz=lp.dropna(subset=['TRK585_N_actual','TRK585_N_LOPO_G_Gy','TRK585_N_LOPO_ENV_Gy']);
  for anchor,predcol in [('LESION_GTV','TRK585_N_LOPO_G_Gy'),('ENVELOPE','TRK585_N_LOPO_ENV_Gy')]:
   yy=zz.TRK585_N_actual.to_numpy(float);pp=zz[predcol].to_numpy(float);gr=[np.flatnonzero(zz.patient_id.to_numpy()==p) for p in sorted(zz.patient_id.unique())];po,wi,_,_=within_pooled(yy,pp,gr);ci=bootstrap_pair(yy,pp,gr,SEED+501+len(gsum));gsum.append({'estimand':'G2_N_TRK_LOPO','comparison':'N_TRK','anchor':anchor,'n_units':len(zz),'n_patients':zz.patient_id.nunique(),'pooled_R2':po,'within_R2':wi,**ci,'MAE_Gy':float(np.mean([np.mean(np.abs(yy[ix]-pp[ix])) for ix in gr])),'RMSE_Gy':float(np.sqrt(np.mean([np.mean((yy[ix]-pp[ix])**2) for ix in gr])))} )
 # G3 paired difference in pooled R2, same units/patient resamples for each anchor.
 for cmpn in ['TRK_GEO','TRK_GISO']:
  z=g1pred[cmpn].dropna();envcol='delta_tilde_TRK_minus_GEO585_HIST_Gy' if cmpn=='TRK_GEO' else 'delta_tilde_TRK_minus_GISO585_Gy';gcol='delta_G_TRK_minus_GEO585_HIST' if cmpn=='TRK_GEO' else 'delta_G_TRK_minus_GISO585'
  z=z.dropna(subset=[envcol,gcol]);ids=sorted(z.patient_id.unique());groups=[np.flatnonzero(z.patient_id.to_numpy()==p) for p in ids];y=z[z.columns[2]].to_numpy(float);pe=z[envcol].to_numpy(float);pg=z[gcol].to_numpy(float)
  ree=within_pooled(y,pe,groups)[0];reg=within_pooled(y,pg,groups)[0];rng=np.random.default_rng(SEED+899+len(gsum));sE=metric_sufficient(y,pe,groups);sG=metric_sufficient(y,pg,groups);ix=rng.integers(0,len(ids),size=(B,len(ids)));dif=np.array([calc_pooled_from_suff(sE[a])-calc_pooled_from_suff(sG[a]) for a in ix])
  gsum.append({'estimand':'G3_DELTA_R2_ENV_MINUS_LESION','comparison':cmpn,'n_units':len(z),'n_patients':len(ids),'R2_envelope':ree,'R2_lesion_GTV':reg,'delta_R2_env_minus_G':ree-reg,'delta_R2_CI_low':float(np.nanquantile(dif,.025)),'delta_R2_CI_high':float(np.nanquantile(dif,.975)),'bootstrap_B':B,'seed':SEED+899+len(gsum)})
 pd.DataFrame(gsum).to_csv(OUT/'DDL_G_SUMMARY.csv',index=False)
 pd.DataFrame(runtime).to_csv(OUT/'DDL_G_RUNTIME.csv',index=False)
 return gu,gc,lp,pd.DataFrame(gsum)

def r2_six_shell(u,pids,assets,atlas):
 sh=load_six_masses(set());cur=[];per=[]
 # Use actual physical dose and the existing envelope-distance rule to recompute shared shell means.
 for i,pid in enumerate(pids,1):
  im,phys,eq,lesion,valid,nfx,rx,src=obs.load_dose(pid);valid=np.asarray(valid,bool)&np.isfinite(phys)&np.isfinite(eq);lesion=np.asarray(lesion,bool);spacing=tuple(map(float,im.header.get_zooms()[:3]));vm=float(abs(im.affine[0,0]*im.affine[1,1]*im.affine[2,2]))
  env=valid&(phys>=.95*rx)
  if env.any():
   d=distance_transform_edt(~env,sampling=spacing)-.5*min(spacing);di=-(distance_transform_edt(env,sampling=spacing)-.5*min(spacing));sd=np.where(env,di,d);del d,di
   b=np.full(phys.shape,5,np.int8);b[sd<=0]=0;b[(sd>0)&(sd<=5)]=1;b[(sd>5)&(sd<=10)]=2;b[(sd>10)&(sd<=20)]=3;b[(sd>20)&(sd<=40)]=4
   mask=atlas&valid&(~lesion)&np.isfinite(eq);bb=b[mask];dd=eq[mask].astype(float);vol=np.bincount(bb,weights=np.full(len(bb),vm),minlength=6);summ=np.bincount(bb,weights=dd*vm,minlength=6);mu=np.divide(summ,vol,out=np.full(6,np.nan),where=vol>0)
  else:mu=np.full(6,np.nan)
  cur.extend([{'patient_id':pid,'shell_index':j,'shell':K6[j],'mu_EQD2_Gy':mu[j]} for j in range(6)])
  del im,phys,eq,lesion,valid
  if i%10==0:print('K6 mu',i,'/',len(pids),flush=True)
 c=pd.DataFrame(cur);c.to_csv(OUT/'DDL_R2_K6_PATIENT_MU.csv',index=False)
 # Pair using exact existing 6-shell kernel masses and this kernel-independent mu.
 rows=[]
 for cmpn in ['TRK_GEO_VE','TRK_GISO']:
  q=sh[sh.comparison.eq(cmpn)]
  for (pid,rid),g in q.groupby(['patient_id','dkt_region']):
   if (pid,rid) not in set(map(tuple,u[['patient_id','dkt_region']].astype(int).to_numpy())):continue
   muv=c[c.patient_id.eq(pid)].set_index('shell_index').mu_EQD2_Gy
   g=g.sort_values('shell_index');miss=np.any((g.mass_TRK.to_numpy()>1e-12)&~np.isfinite(muv.to_numpy())) or np.any((g.mass_comparator.to_numpy()>1e-12)&~np.isfinite(muv.to_numpy()))
   dhat=np.nan if miss else float(np.dot(g.mass_TRK.to_numpy()-g.mass_comparator.to_numpy(),muv.to_numpy()))
   actualcol='delta_TRK_minus_GEO585_HIST_Gy' if cmpn=='TRK_GEO_HIST' else 'delta_TRK_minus_GISO585_Gy';actual=float(u[(u.patient_id==pid)&(u.dkt_region==rid)].iloc[0][actualcol])
   rows.append({'patient_id':pid,'dkt_region':rid,'comparison':cmpn,'K_scheme':'K6','delta_N':actual,'delta_N_hat':dhat,'valid':not miss})
 q=pd.DataFrame(rows);return q

def do_r2(u):
 # Existing DDL 14-band μ/volumes.
 curves=pd.read_csv(DDL/'DDL_PATIENT_DISTANCE_CURVES.csv')
 q,p2=r2_nested(u,curves)
 # Exact K6 from source physical dose; re-use existing frozen kernel-mass asset.
 pid=sorted(u.patient_id.unique().astype(int)); assets=obs.load_assets();wimg,W,roiids,dkt,pwm,tf,cats,shell_cache,wids,trk,geo,weight,vmap=assets;atlas,_,_=ddlprod.atlas_masks(wimg,dkt)
 k6=r2_six_shell(u,pid,assets,atlas)
 result=[]
 for comp in k6.comparison.unique():
  z=k6[k6.comparison.eq(comp)];met,_=aggregate_metrics(z,'delta_N','delta_N_hat',comp,6);result.append({'analysis':'NESTED_DISTANCE_BANDS','scheme':'K6','comparison':comp,**met,'status':'ESTIMABLE'})
 if result:
  old=pd.read_csv(OUT/'DDL_R2_NESTED.csv');pd.concat([old,pd.DataFrame(result)],ignore_index=True,sort=False).to_csv(OUT/'DDL_R2_NESTED.csv',index=False)
 return p2

def r4(u):
 p2=pd.read_csv(DDL/'DDL_P2_DISTANCE_CONTRIBUTION.csv')
 # Preserve all meaningful rows, removing exact duplicate state/comparison/band rows only.
 key=['set','comparison','band_index','band'];n0=len(p2);clean=p2.drop_duplicates(key,keep='first').copy();clean.to_csv(OUT/'DDL_R4_P2_CLEAN.csv',index=False)
 rob=pd.read_csv(DDL/'DDL_ROBUSTNESS_P1_SUMMARY.csv');n1=len(rob)
 rob=rob.drop_duplicates(['scenario','estimand'],keep='first').copy();rob['comparison']=rob.estimand.map(lambda x:x.replace('deltaN_vs_deltaNtilde_TRK_GEO','TRK_GEO').replace('deltaN_vs_deltaNtilde_TRK_GISO','TRK_GISO').replace('kernel_N_vs_distance_reduced_','KERNEL_N_'))
 rob.to_csv(OUT/'DDL_R4_ROBUSTNESS_CLEAN.csv',index=False)
 pd.DataFrame([{'table':'P2','rows_before':n0,'rows_after':len(clean),'duplicates_removed':n0-len(clean),'key':'set, comparison, band_index, band'},
               {'table':'ROBUSTNESS_P1','rows_before':n1,'rows_after':len(rob),'duplicates_removed':n1-len(rob),'key':'scenario, estimand'}]).to_csv(OUT/'DDL_R4_DEDUP_AUDIT.csv',index=False)
 return clean,rob

def main():
 t0=time.time();u,l=r1_r3();src=lesion_sources(sorted(u.patient_id.unique().astype(int)));write_lesion_report(src)
 print('R1/R3 done',len(u),u.patient_id.nunique(),'sec',round(time.time()-t0,1),flush=True)
 r4(u);print('R4 done',flush=True)
 r2_nested(u,pd.read_csv(DDL/'DDL_PATIENT_DISTANCE_CURVES.csv'))
 gu,gc,lp,gs=do_ddl_g(u,src,run=True)
 # Source-compatible report and machine-readable writing branch follow in finalizer.
 print('ALL COMPLETE elapsed',round(time.time()-t0,1),'G summary rows',len(gs),flush=True)

if __name__=='__main__':main()
