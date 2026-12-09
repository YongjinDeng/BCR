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
ROOT=PATHS.archive_root;O=PATHS.ddl_final_output

def weighted_stats(q,y,p,B=10000,seed=20261206):
    z=q[['patient_id',y,p]].dropna()
    if z.empty:return {'n_units':0,'n_patients':0,'R2':np.nan,'MAE':np.nan,'RMSE':np.nan,'R2_CI_low':np.nan,'R2_CI_high':np.nan}
    arr=[]
    for pid,g in z.groupby('patient_id'):
        a=g[y].to_numpy(float);b=g[p].to_numpy(float);arr.append([a.mean(),np.mean(a*a),np.mean((a-b)**2),np.mean(np.abs(a-b))])
    s=np.asarray(arr);mu=s[:,0].mean();den=np.mean(s[:,1]-2*mu*s[:,0]+mu*mu);mse=s[:,2].mean();r2=1-mse/den if den>1e-15 else np.nan
    rng=np.random.default_rng(seed);ix=rng.integers(0,len(s),size=(B,len(s)));ym=s[ix,0].mean(1);yy2=s[ix,1].mean(1);se=s[ix,2].mean(1);d=yy2-ym*ym;rb=np.where(d>1e-15,1-se/d,np.nan)
    return {'n_units':len(z),'n_patients':z.patient_id.nunique(),'R2':r2,'MAE':s[:,3].mean(),'RMSE':np.sqrt(mse),'R2_CI_low':float(np.nanquantile(rb,.025)),'R2_CI_high':float(np.nanquantile(rb,.975)),'bootstrap_B':B,'seed':seed}

def main():
    u=pd.read_csv(O/'DDL_UNIT_RECONSTRUCTION.csv');fixed=u[u.set_PRIMARY_1005.astype(bool)][['patient_id','dkt_region']].drop_duplicates();fixedset=set(map(tuple,fixed.astype(int).to_numpy()))
    r=pd.read_csv(O/'DDL_ROBUSTNESS_UNIT_RESULTS.csv');out=[]
    scenarios=sorted(r.scenario.unique())
    for sc in scenarios:
        q=r[r.scenario.eq(sc)].copy();q=q[[ (int(p),int(i)) in fixedset for p,i in zip(q.patient_id,q.dkt_region) ]]
        for k in ['TRK','GEO','GEO_VE','GISO']:
            y=k+'_N';p=k+'_NT'
            if y in q and p in q:
                out.append({'scenario':sc,'estimand':'kernel_N_vs_distance_reduced_'+k,**weighted_stats(q,y,p)})
        for comp,k in [('TRK_GEO','GEO'),('TRK_GISO','GISO'),('TRK_GEO_VE','GEO_VE')]:
            a=q.TRK_N-q[k+'_N'];b=q.TRK_NT-q[k+'_NT'];q['_actual_delta']=a;q['_reduced_delta']=b
            out.append({'scenario':sc,'estimand':'deltaN_vs_deltaNtilde_'+comp,**weighted_stats(q,'_actual_delta','_reduced_delta')})
    pd.DataFrame(out).to_csv(O/'DDL_ROBUSTNESS_P1_SUMMARY.csv',index=False)

    # Translated P2 uses the stored shifted dose/distance band masses, with fixed primary units.
    files=sorted((O/'robustness_checkpoints').glob('shift_bands_*.csv'))
    if files:
        b=pd.concat([pd.read_csv(f) for f in files],ignore_index=True); b=b[b.kernel.isin(['TRK','GEO','GISO'])]
        ur=r[r.scenario.str.startswith('SHIFT_')].copy(); p2=[]
        for state in sorted(ur.scenario.unique()):
            q=ur[ur.scenario.eq(state)];q=q[[ (int(p),int(i)) in fixedset for p,i in zip(q.patient_id,q.dkt_region) ]]
            for comp,ka,kb in [('TRK_GEO','TRK','GEO'),('TRK_GISO','TRK','GISO')]:
                usable=q.dropna(subset=[ka+'_N',kb+'_N']); pairs=list(zip(usable.patient_id.astype(int),usable.dkt_region.astype(int)))
                z=b[(b.state.eq(state.replace('SHIFT_','')))&(b.kernel.isin([ka,kb]))]
                pv=z.pivot_table(index=['patient_id','dkt_region'],columns=['kernel','band_index'],values='kernel_mass',aggfunc='first')
                muv=z[['patient_id','dkt_region','band_index','mu_EQD2_Gy']].drop_duplicates().pivot(index=['patient_id','dkt_region'],columns='band_index',values='mu_EQD2_Gy')
                idx=pd.MultiIndex.from_tuples(pairs,names=['patient_id','dkt_region']); actual=(usable[ka+'_N']-usable[kb+'_N']).to_numpy(float); cum=np.zeros(len(pairs));curve=[]
                for j in range(14):
                    ma=pv[(ka,j)].reindex(idx).fillna(0).to_numpy(float) if (ka,j) in pv else np.zeros(len(idx));mb=pv[(kb,j)].reindex(idx).fillna(0).to_numpy(float) if (kb,j) in pv else np.zeros(len(idx));mu=muv[j].reindex(idx).to_numpy(float)
                    cum+=(ma-mb)*mu;temp=pd.DataFrame({'patient_id':idx.get_level_values(0),'y':actual,'pred':cum});curve.append(weighted_stats(temp,'y','pred',B=1)['R2'])
                full=curve[-1];target=.8*full if np.isfinite(full) and full>0 else np.nan;hit=next((j for j,x in enumerate(curve) if np.isfinite(target) and x>=target),None)
                p2.append({'state':state,'comparison':comp,'n_primary_complete':len(usable),'n_patients':usable.patient_id.nunique(),'full_R2_delta':full,'dstar_band_index':hit,'dstar_upper_boundary_mm':[-10,-5,-2,0,2,4,6,8,10,15,20,30,40,np.inf][hit] if hit is not None else np.nan,'R2_curve':'|'.join('NA' if not np.isfinite(x) else f'{x:.6f}' for x in curve)})
        pd.DataFrame(p2).to_csv(O/'DDL_ROBUSTNESS_P2_TRANSLATION.csv',index=False)
    print(pd.DataFrame(out).groupby(['scenario','estimand']).first().reset_index().to_string(index=False))

if __name__=='__main__':main()
