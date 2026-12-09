from __future__ import annotations
import os,shutil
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
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=PATHS.archive_root;O=PATHS.ddl_final_output;C=PATHS.closure_v2_root
BANDS=['(-inf,-10]','(-10,-5]','(-5,-2]','(-2,0]','(0,2]','(2,4]','(4,6]','(6,8]','(8,10]','(10,15]','(15,20]','(20,30]','(30,40]','(40,+inf)']
def r2(q,y,p):
 q=q[[y,p,'patient_id']].dropna()
 if q.empty:return np.nan
 z=q.groupby('patient_id').apply(lambda g:pd.Series([g[y].mean(),np.mean(g[y].to_numpy()**2),np.mean((g[y]-g[p])**2)]))
 sy=z[0].to_numpy();sy2=z[1].to_numpy();se=z[2].to_numpy();m=sy.mean();den=np.mean(sy2-2*m*sy+m*m)
 return float(1-se.mean()/den) if den>1e-15 else np.nan
def mstats(q,y,p):
 q=q[[y,p,'patient_id']].dropna().copy()
 if q.empty:return {}
 q['ae']=np.abs(q[y]-q[p]);q['se']=(q[y]-q[p])**2
 z=q.groupby('patient_id').agg(my=(y,'mean'),my2=(y,lambda x:np.mean(x.to_numpy()**2)),mae=('ae','mean'),mse=('se','mean'))
 m=z.my.mean();den=np.mean(z.my2-2*m*z.my+m*m)
 return {'n_units':len(q),'n_patients':q.patient_id.nunique(),'R2':float(1-z.mse.mean()/den) if den>1e-15 else np.nan,'MAE':float(z.mae.mean()),'RMSE':float(np.sqrt(z.mse.mean())),
         'Q90_abs_error_patient_median':float(np.median([g.ae.quantile(.90) for _,g in q.groupby('patient_id')])),
         'Q95_abs_error_patient_median':float(np.median([g.ae.quantile(.95) for _,g in q.groupby('patient_id')]))}
def bootstrap(q,y,p,B=10000,seed=20261206):
 q=q[[y,p,'patient_id']].dropna();ids=np.array(sorted(q.patient_id.unique()))
 if len(ids)<2:return {}
 s=[]
 for pid in ids:
  g=q[q.patient_id==pid];a=g[y].to_numpy(float);b=g[p].to_numpy(float);s.append([a.mean(),np.mean(a*a),np.mean((a-b)**2),np.mean(np.abs(a-b))])
 s=np.asarray(s);ix=np.random.default_rng(seed).integers(0,len(ids),size=(B,len(ids)));my=s[ix,0].mean(1);my2=s[ix,1].mean(1);mse=s[ix,2].mean(1);mae=s[ix,3].mean(1);den=my2-my*my;rr=np.where(den>1e-15,1-mse/den,np.nan)
 return {'bootstrap_B':B,'seed':seed,'R2_CI_low':float(np.nanquantile(rr,.025)),'R2_CI_high':float(np.nanquantile(rr,.975)),'MAE_CI_low':float(np.quantile(mae,.025)),'MAE_CI_high':float(np.quantile(mae,.975)),'RMSE_CI_low':float(np.quantile(np.sqrt(mse),.025)),'RMSE_CI_high':float(np.quantile(np.sqrt(mse),.975))}
def main():
 u=pd.read_csv(O/'DDL_UNIT_RECONSTRUCTION.csv');b=pd.read_csv(O/'DDL_UNIT_BAND_MASS_DOSE.csv');cur=pd.read_csv(O/'DDL_PATIENT_DISTANCE_CURVES.csv');lp=pd.read_csv(O/'DDL_P3_LOPO_PREDICTION.csv')
 primary=u[u.set_PRIMARY_1005.astype(bool)].copy(); sensitiv=u[u.set_SENSITIVITY_982.astype(bool)].copy()
 # P1: recalculated pair metrics, plus the magnitude of the observed disagreement.
 p1=[]; pairs=[('TRK_GEO','TRK585','GEO585_HIST'),('TRK_GISO','TRK585','GISO585'),('TRK_GEO_VE','TRK585','GEO585_VE')]
 for sn,q0 in [('PRIMARY_1005_INTERSECTION',primary),('LEGAL_ENVELOPE_LOW_982',sensitiv),('ALL_W2_VALID',u[u.set_ALL_W2_4147.astype(bool)])]:
  for pair,a,z in pairs:
   q=q0[q0[a+'_status'].eq('OK')&q0[z+'_status'].eq('OK')].copy()
   q['dN']=q[a+'_N_EQD2_Gy']-q[z+'_N_EQD2_Gy'];q['dNt']=q[a+'_N_tilde_EQD2_Gy']-q[z+'_N_tilde_EQD2_Gy']
   for name,y,p in [('N_'+a,a+'_N_EQD2_Gy',a+'_N_tilde_EQD2_Gy'),('N_'+z,z+'_N_EQD2_Gy',z+'_N_tilde_EQD2_Gy'),('DELTA','dN','dNt')]:
    st=mstats(q,y,p);boot=bootstrap(q,y,p)
    absobs=q.assign(absd=np.abs(q[y] if name!='DELTA' else q.dN))
    pat_abs=absobs.groupby('patient_id').absd.mean()
    p1.append({'set':sn,'comparison':pair,'estimand':name,**st,**boot,
               'observed_deltaN_MAE_patient_equal':float(pat_abs.mean()) if name=='DELTA' else np.nan,
               'deltaN_signed_patient_equal':float(q.groupby('patient_id').dN.mean().mean()) if name=='DELTA' else np.nan,
               'epsilon_MAE_patient_equal':float(st.get('MAE',np.nan)) if name=='DELTA' else np.nan})
 p1=pd.DataFrame(p1);p1.to_csv(O/'DDL_P1_SUMMARY.csv',index=False)
 # Per-patient P1 metrics.
 pp=[]
 q=primary
 for pair,a,z in pairs:
  qq=q[q[a+'_status'].eq('OK')&q[z+'_status'].eq('OK')].copy();qq['dN']=qq[a+'_N_EQD2_Gy']-qq[z+'_N_EQD2_Gy'];qq['dNt']=qq[a+'_N_tilde_EQD2_Gy']-qq[z+'_N_tilde_EQD2_Gy']
  for pid,g in qq.groupby('patient_id'):
   for est,y,p in [(a,a+'_N_EQD2_Gy',a+'_N_tilde_EQD2_Gy'),(z,z+'_N_EQD2_Gy',z+'_N_tilde_EQD2_Gy'),('DELTA','dN','dNt')]:
    h=g[[y,p]].dropna(); den=np.sum((h[y]-h[y].mean())**2); r=float(1-np.sum((h[y]-h[p])**2)/den) if len(h)>1 and den>1e-12 else np.nan
    pp.append({'comparison':pair,'estimand':est,'patient_id':int(pid),'n_units':len(h),'MAE_Gy':float(np.mean(np.abs(h[y]-h[p]))) if len(h) else np.nan,'R2_within_patient':r})
 pd.DataFrame(pp).to_csv(O/'DDL_P1_PATIENT_DISTRIBUTION.csv',index=False)
 # P2 patient-block bootstrap d* distribution for original cumulative curve.
 dstarrows=[]
 for pair,a,z in pairs[:2]:
  q=primary[primary[a+'_status'].eq('OK')&primary[z+'_status'].eq('OK')].copy()
  q['dN']=q[a+'_N_EQD2_Gy']-q[z+'_N_EQD2_Gy']
  band=b.merge(q[['patient_id','dkt_region','dN']],on=['patient_id','dkt_region'])
  pv=band.pivot(index=['patient_id','dkt_region'],columns=['kernel','band_index'],values='kernel_mass')
  muv=band[['patient_id','dkt_region','band_index','mu_EQD2_Gy']].drop_duplicates().pivot(index=['patient_id','dkt_region'],columns='band_index',values='mu_EQD2_Gy')
  if a not in pv.columns.get_level_values(0) or z not in pv.columns.get_level_values(0):continue
  contr=[]
  for j in range(14):
   ma=pv[(a,j)].fillna(0).to_numpy(float) if (a,j) in pv else np.zeros(len(pv));mz=pv[(z,j)].fillna(0).to_numpy(float) if (z,j) in pv else np.zeros(len(pv));mu=muv[j].to_numpy(float)
   contr.append((ma-mz)*mu)
  Cc=np.asarray(contr).T;yy=q.set_index(['patient_id','dkt_region']).loc[pv.index,'dN'].to_numpy(float);pids=sorted({int(x[0]) for x in pv.index})
  # Patient-level sufficient statistics per boundary.
  st=np.zeros((len(pids),14,3),float);pidx={pid:i for i,pid in enumerate(pids)}
  for row,(pid,r) in enumerate(pv.index):
   i=pidx[int(pid)]
   for j in range(14):
    pr=np.sum(Cc[row,:j+1]);yval=yy[row]
    # Accumulate within-patient means after counts are applied below.
    st[i,j,0]+=yval;st[i,j,1]+=yval*yval;st[i,j,2]+=(yval-pr)**2
  counts=np.array([sum(1 for pid,r in pv.index if int(pid)==x) for x in pids],float)
  st[:,:,0]/=counts[:,None];st[:,:,1]/=counts[:,None];st[:,:,2]/=counts[:,None]
  rng=np.random.default_rng(20261206);draw=rng.integers(0,len(pids),size=(10000,len(pids)));mys=st[draw,:,0].mean(1);my2=st[draw,:,1].mean(1);mse=st[draw,:,2].mean(1);den=my2-mys**2;R=np.where(den>1e-15,1-mse/den,np.nan)
  ds=[]
  for rr in R:
   full=rr[-1]
   if not np.isfinite(full) or full<=0:ds.append(-1);continue
   hit=np.where(rr>=.8*full)[0];ds.append(int(hit[0]) if len(hit) else -1)
  valid=np.asarray(ds)>=0;vals=np.asarray(ds)[valid]
  pred_full=np.sum(Cc,axis=1); patient_summ=[]
  for pid in pids:
   ix=np.array([int(x)==pid for x,y in pv.index]);
   if ix.any(): patient_summ.append((yy[ix],pred_full[ix]))
  ybar=float(np.mean([a.mean() for a,p in patient_summ])); den=float(np.mean([np.mean((a-ybar)**2) for a,p in patient_summ])); mse=float(np.mean([np.mean((a-p)**2) for a,p in patient_summ])); full_r2=float(1-mse/den) if den>1e-15 else np.nan
  dstarrows.append({'comparison':pair,'n_patients':len(pids),'bootstrap_B':10000,'seed':20261206,'dstar_identified_fraction':float(valid.mean()),'dstar_band_median':BANDS[int(np.median(vals))] if len(vals) else 'NOT_IDENTIFIED','dstar_band_q025':BANDS[int(np.quantile(vals,.025,method='lower'))] if len(vals) else 'NOT_IDENTIFIED','dstar_band_q975':BANDS[int(np.quantile(vals,.975,method='higher'))] if len(vals) else 'NOT_IDENTIFIED','full_R2_point_patient_equal':full_r2})
 pd.DataFrame(dstarrows).to_csv(O/'DDL_P2_DSTAR_BOOTSTRAP.csv',index=False)
 # P3 metrics, including absolute-disagreement Spearman and descriptive 30-Gy ROC/PR.
 lps=[]
 for sn,sc in [('PRIMARY_1005','set_PRIMARY_1005'),('LEGAL_ENVELOPE_LOW_982','set_SENSITIVITY_982'),('ALL_W2_VALID','set_ALL_W2_4147')]:
  qq=lp[lp[sc].fillna(False).astype(bool)].copy()
  for est,y,p,base in [('TRK','TRK585_N_EQD2_Gy','TRK585_N_LOPO_EQD2_Gy','TRK585_N_baseline_constant_EQD2_Gy'),
                       ('GEO','GEO585_HIST_N_EQD2_Gy','GEO585_HIST_N_LOPO_EQD2_Gy','GEO585_HIST_N_baseline_constant_EQD2_Gy'),
                       ('GISO','GISO585_N_EQD2_Gy','GISO585_N_LOPO_EQD2_Gy','GISO585_N_baseline_constant_EQD2_Gy')]:
   z=qq.dropna(subset=[y,p]);row={'set':sn,'estimand':est,**mstats(z,y,p),**bootstrap(z,y,p)}
   if z[y].ge(30).nunique()==2:
    row['ROC_AUC_30Gy']=float(roc_auc_score(z[y].ge(30),z[p]));row['PR_AUC_30Gy']=float(average_precision_score(z[y].ge(30),z[p]))
   else:row['ROC_AUC_30Gy']=np.nan;row['PR_AUC_30Gy']=np.nan
   row['baseline_constant_MAE_Gy']=mstats(z,y,base).get('MAE',np.nan)
   lps.append(row)
  for est,y,p in [('DELTA_TRK_GEO','delta_actual_TRK_GEO_Gy','delta_LOPO_TRK_GEO_Gy'),('DELTA_TRK_GISO','delta_actual_TRK_GISO_Gy','delta_LOPO_TRK_GISO_Gy')]:
   z=qq.dropna(subset=[y,p]);row={'set':sn,'estimand':est,**mstats(z,y,p),**bootstrap(z,y,p)}
   row['abs_delta_spearman_pooled']=float(spearmanr(np.abs(z[y]),np.abs(z[p])).statistic) if len(z)>2 else np.nan
   patientrho=[spearmanr(np.abs(g[y]),np.abs(g[p])).statistic for _,g in z.groupby('patient_id') if len(g)>2 and np.std(np.abs(g[y]))>0 and np.std(np.abs(g[p]))>0]
   row['abs_delta_spearman_patient_mean']=float(np.nanmean(patientrho)) if patientrho else np.nan;row['baseline_constant_MAE_Gy']=np.nan;row['ROC_AUC_30Gy']=np.nan;row['PR_AUC_30Gy']=np.nan;lps.append(row)
 pd.DataFrame(lps).to_csv(O/'DDL_P3_LOPO_SUMMARY_FINAL.csv',index=False)
 # Prespecified 34/34 split is made over the full 68-patient roster; report actual eligible counts per half.
 ids=np.array(sorted(u.patient_id.unique()));rng=np.random.default_rng(20261206);rng.shuffle(ids);halfmap={int(p):('A' if j<34 else 'B') for j,p in enumerate(ids)}
 lp['half']=[halfmap.get(int(p),'EXCLUDED') for p in lp.patient_id]
 halfrows=[]
 for h in ['A','B']:
  q=lp[(lp.half==h)&lp.set_PRIMARY_1005.fillna(False).astype(bool)]
  for est,y,p in [('TRK','TRK585_N_EQD2_Gy','TRK585_N_LOPO_EQD2_Gy'),('DELTA_TRK_GEO','delta_actual_TRK_GEO_Gy','delta_LOPO_TRK_GEO_Gy'),('DELTA_TRK_GISO','delta_actual_TRK_GISO_Gy','delta_LOPO_TRK_GISO_Gy')]:
   halfrows.append({'half':h,'estimand':est,**mstats(q,y,p)})
 pd.DataFrame(halfrows).to_csv(O/'DDL_P3_SPLIT_HALF.csv',index=False)
 # Figures: copy historical Fig 2, plus DDL plots.
 figdir=O/'figures';figdir.mkdir(exist_ok=True)
 for ext in ('png','pdf'):
  shutil.copy2(C/f'figures/Figure2_exposure_and_prevalence.{ext}',figdir/f'Figure2_exposure_and_prevalence.{ext}')
 # Figure 1 conceptual workflow.
 fig,ax=plt.subplots(figsize=(11,4.6));ax.axis('off')
 boxes=[(.04,.35,.23,.35,'Pathway kernel'+chr(10)+r'voxel weights $w_{iv}$'+chr(10)+'to distance-band mass $m_{ib}'),(.38,.35,.23,.35,'Patient dose field'+chr(10)+'independent atlas voxels'+chr(10)+r'to curve $\mu_{pb}$'),(.73,.35,.23,.35,'Distance reduction'+chr(10)+r'$\tilde N_i=\sum_b m_{ib}\mu_{pb}$'+chr(10)+r'residual $\epsilon_i=N_i-\tilde N_i$')]
 for x,y,wid,hei,txt in boxes:
  ax.add_patch(plt.Rectangle((x,y),wid,hei,facecolor='#edf3f8',edgecolor='#24557a',lw=1.5,transform=ax.transAxes));ax.text(x+wid/2,y+hei/2,txt,ha='center',va='center',fontsize=11,transform=ax.transAxes)
 ax.annotate('',xy=(.36,.52),xytext=(.28,.52),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2));ax.annotate('',xy=(.71,.52),xytext=(.62,.52),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=2))
 ax.text(.5,.13,'Between-kernel dose differences are predicted by band-mass differences under a shared patient dose-distance curve; residuals test within-band spatial anisotropy.',ha='center',fontsize=10,transform=ax.transAxes)
 fig.tight_layout();fig.savefig(figdir/'Figure1_DDL_concept.pdf');fig.savefig(figdir/'Figure1_DDL_concept.png',dpi=300);plt.close(fig)
 # Figure 3: three kernel N tilde vs N; pairwise difference and residual panels.
 fig,axs=plt.subplots(2,3,figsize=(14,8))
 for j,(kn,col) in enumerate([('TRK','TRK585'),('GEO','GEO585_HIST'),('G_iso','GISO585')]):
  q=primary[primary[col+'_status'].eq('OK')];axs[0,j].scatter(q[col+'_N_tilde_EQD2_Gy'],q[col+'_N_EQD2_Gy'],s=9,alpha=.35);lims=[min(q[col+'_N_tilde_EQD2_Gy'].min(),q[col+'_N_EQD2_Gy'].min()),max(q[col+'_N_tilde_EQD2_Gy'].max(),q[col+'_N_EQD2_Gy'].max())];axs[0,j].plot(lims,lims,'k--',lw=1);axs[0,j].set(title=kn,xlabel='Distance-reduced exposure (Gy)',ylabel='Actual exposure (Gy)')
 for j,(pair,z) in enumerate([('TRK-GEO','GEO585_HIST'),('TRK-G_iso','GISO585')]):
  q=primary[primary.TRK585_status.eq('OK')&primary[z+'_status'].eq('OK')];x=q.TRK585_N_tilde_EQD2_Gy-q[z+'_N_tilde_EQD2_Gy'];y=q.TRK585_N_EQD2_Gy-q[z+'_N_EQD2_Gy'];axs[1,j].scatter(x,y,s=9,alpha=.35);lo=min(x.min(),y.min());hi=max(x.max(),y.max());axs[1,j].plot([lo,hi],[lo,hi],'k--',lw=1);axs[1,j].set(title=pair+' disagreement',xlabel='Reduced ΔN (Gy)',ylabel='Actual ΔN (Gy)')
 q=primary;res=(q.TRK585_N_EQD2_Gy-q.TRK585_N_tilde_EQD2_Gy);axs[1,2].hist(res.dropna(),bins=35,color='#567b9d',alpha=.85);axs[1,2].set(title='TRK distance residual ε',xlabel='N−Ñ (Gy)',ylabel='Units')
 fig.tight_layout();fig.savefig(figdir/'Figure3_DDL_reconstruction.pdf');fig.savefig(figdir/'Figure3_DDL_reconstruction.png',dpi=300);plt.close(fig)
 # Figure 4 cumulative R2.
 p2=pd.read_csv(O/'DDL_P2_DISTANCE_CONTRIBUTION.csv');q=p2[(p2.set=='PRIMARY_1005')&(p2.comparison.isin(['TRK_GEO','TRK_GISO']))]
 fig,ax=plt.subplots(figsize=(9,5))
 for comp,g in q.groupby('comparison'):
  ax.plot(g.band_index,g.R2_cumulative,marker='o',label=comp.replace('_','–'))
  full=float(g.iloc[-1].R2_cumulative)
  if full>0:ax.axhline(.8*full,ls=':',lw=.8)
 ax.axvline(0,color='gray',ls='--',lw=1,label='Envelope interior begins')
 # Historical Gamma_free TRK half-value scale is 5.46 mm; the x-axis is band-indexed,
 # so map 5.46 mm linearly within the (4,6] interval (band index 5 to 6).
 ax.axvline(5+(5.46-4)/2,color='#7b4c9a',ls='-.',lw=1.2,label='TRK $\\Gamma_{free}$ half-value 5.46 mm')
 ax.axvline(5,color='#c35a3a',ls=':',lw=1,label='TRK–GEO $d^*$ upper boundary: 4 mm')
 ax.axvline(3,color='#388a67',ls=':',lw=1,label='TRK–G$_{iso}$ $d^*$ upper boundary: 0 mm')
 ax.set_xticks(range(14),['≤−10','−5','−2','0','2','4','6','8','10','15','20','30','40','>40'],rotation=45);ax.set(xlabel='Cumulative signed distance upper boundary (mm)',ylabel='Patient-equal cumulative $R^2_Δ$',title='P2: cumulative distance contribution (not forced monotone)');ax.legend();fig.tight_layout();fig.savefig(figdir/'Figure4_DDL_distance_range.pdf');fig.savefig(figdir/'Figure4_DDL_distance_range.png',dpi=300);plt.close(fig)
 # Figure 5 LOPO, primary.
 q=lp[lp.set_PRIMARY_1005.fillna(False).astype(bool)]
 fig,axs=plt.subplots(2,3,figsize=(14,8))
 for ax,y,p,title in [(axs[0,0],'TRK585_N_EQD2_Gy','TRK585_N_LOPO_EQD2_Gy','TRK LOPO'),(axs[0,1],'delta_actual_TRK_GEO_Gy','delta_LOPO_TRK_GEO_Gy','TRK−GEO LOPO'),(axs[0,2],'delta_actual_TRK_GISO_Gy','delta_LOPO_TRK_GISO_Gy','TRK−G_iso LOPO')]:
  z=q[[y,p]].dropna();ax.scatter(z[p],z[y],s=9,alpha=.35);lo=min(z[p].min(),z[y].min());hi=max(z[p].max(),z[y].max());ax.plot([lo,hi],[lo,hi],'k--',lw=1);ax.set(title=title,xlabel='LOPO predicted (Gy)',ylabel='Actual (Gy)')
  # Optional representative panels use locally configured keys; no patient keys are embedded in this public copy.
  _examples=os.environ.get('BCR_FIGURE_EXAMPLE_KEYS','')
  _keys=[]
  for _item in _examples.split(','):
   if ':' in _item:
    _pid,_region=_item.split(':',1)
    if _pid.strip().isdigit() and _region.strip().isdigit(): _keys.append((int(_pid),int(_region)))
  _axes=[axs[1,0],axs[1,1],axs[1,2]]
  for _ax,_key in zip(_axes,_keys[:3]):
   _pid,_region=_key; z=b[(b.patient_id==_pid)&(b.dkt_region==_region)&b.kernel.isin(['TRK585','GEO585_HIST','GISO585'])]
   if len(z):
    piv=z.pivot(index='band_index',columns='kernel',values='kernel_mass').reindex(range(14)).fillna(0)
    piv.rename(columns={'TRK585':'TRK','GEO585_HIST':'GEO','GISO585':'G_iso'}).plot(kind='bar',stacked=False,ax=_ax,width=.8)
    _ax.set(title='Configured example / region '+str(_region),xlabel='Distance band index',ylabel='Kernel mass');_ax.legend(fontsize=8)
  for _ax in _axes[len(_keys[:3]):]:
   _ax.text(.5,.5,'Example key not configured',ha='center',va='center',transform=_ax.transAxes);_ax.set_axis_off()
 fig.suptitle('LOPO uses the held-out completed-plan 95% Rx envelope; it is not a pre-plan prediction',fontsize=10,y=1.01)
 fig.tight_layout();fig.savefig(figdir/'Figure5_DDL_LOPO.pdf',bbox_inches='tight');fig.savefig(figdir/'Figure5_DDL_LOPO.png',dpi=300,bbox_inches='tight');plt.close(fig)
 # Reuse existing representative phenomenon figure as Figure 2; export source table.
 pd.read_csv(C/'Table2_exposure_classification_and_thresholds.csv').to_csv(O/'DDL_Figure2_reused_source.csv',index=False)
 print('Final analysis and figures written.')
if __name__=='__main__':main()
