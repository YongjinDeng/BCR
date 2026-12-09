from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import numpy as np, pandas as pd

ROOT=PATHS.archive_root; O=PATHS.ddl_final_output

def eq_r2(g,y,p):
    q=g[['patient_id',y,p]].dropna(); s=q.groupby('patient_id').apply(lambda x: pd.Series({'ym':x[y].mean(),'y2':np.mean(x[y].to_numpy()**2),'se':np.mean((x[y]-x[p])**2)}))
    if len(s)<2:return np.nan,len(q),len(s)
    den=float(np.mean(s.y2.to_numpy()-2*s.ym.to_numpy()*s.ym.mean()+s.ym.mean()**2));return float(1-s.se.mean()/den) if den>1e-15 else np.nan,len(q),len(s)

def main():
    u=pd.read_csv(O/'DDL_UNIT_RECONSTRUCTION.csv'); b=pd.read_csv(O/'DDL_UNIT_BAND_MASS_DOSE.csv'); c=pd.read_csv(O/'DDL_PATIENT_DISTANCE_CURVES.csv')
    roster=np.array(sorted(u.patient_id.unique().astype(int))); rng=np.random.default_rng(20261206);rng.shuffle(roster); halves={int(p):('A' if i<34 else 'B') for i,p in enumerate(roster)}
    u['half']=u.patient_id.astype(int).map(halves); c['half']=c.patient_id.astype(int).map(halves)
    main=u[u.set_PRIMARY_1005.astype(bool)].copy(); rows=[]
    for h in ['A','B']:
        q=main[main.half.eq(h)]
        for k,coln in [('TRK','TRK585'),('GEO','GEO585_HIST'),('GISO','GISO585')]:
            r,n,pp=eq_r2(q,'{}_N_EQD2_Gy'.format(coln),'{}_N_tilde_EQD2_Gy'.format(coln)); rows.append({'half':h,'phase':'P1_kernel','comparison':k,'R2_patient_equal':r,'n_units':n,'n_patients':pp})
        for k,z in [('TRK-GEO','GEO585_HIST'),('TRK-Giso','GISO585')]:
            x=q[q.TRK585_status.eq('OK')&q[z+'_status'].eq('OK')].copy();x['actual_delta']=x.TRK585_N_EQD2_Gy-x[z+'_N_EQD2_Gy'];x['reduced_delta']=x.TRK585_N_tilde_EQD2_Gy-x[z+'_N_tilde_EQD2_Gy'];r,n,pp=eq_r2(x,'actual_delta','reduced_delta');rows.append({'half':h,'phase':'P1_delta','comparison':k,'R2_patient_equal':r,'n_units':n,'n_patients':pp})
    # P2 within each half: patient-specific μ, cumulative signed-distance contribution.
    for h in ['A','B']:
        q=main[main.half.eq(h)].set_index(['patient_id','dkt_region'])
        for comp,ka,kb in [('TRK-GEO','TRK585','GEO585_HIST'),('TRK-Giso','TRK585','GISO585')]:
            z=b[b.patient_id.astype(int).map(halves).eq(h)&b.kernel.isin([ka,kb])]
            piv=z.pivot_table(index=['patient_id','dkt_region'],columns=['kernel','band_index'],values='kernel_mass',aggfunc='first')
            mu=z[['patient_id','dkt_region','band_index','mu_EQD2_Gy']].drop_duplicates().pivot(index=['patient_id','dkt_region'],columns='band_index',values='mu_EQD2_Gy')
            ids=piv.index.intersection(q.index); y=(q.loc[ids,ka+'_N_EQD2_Gy']-q.loc[ids,kb+'_N_EQD2_Gy']).to_numpy(float); cum=np.zeros(len(ids)); curve=[]
            for j in range(14):
                ma=piv[(ka,j)].reindex(ids).fillna(0).to_numpy(float) if (ka,j) in piv else np.zeros(len(ids)); mb=piv[(kb,j)].reindex(ids).fillna(0).to_numpy(float) if (kb,j) in piv else np.zeros(len(ids));muj=mu[j].reindex(ids).to_numpy(float)
                inc=(ma-mb)*muj;cum+=inc;tmp=pd.DataFrame({'patient_id':[int(x[0]) for x in ids],'y':y,'p':cum});r,n,pp=eq_r2(tmp,'y','p');curve.append(r)
            full=curve[-1]; target=.8*full if np.isfinite(full) and full>0 else np.nan; hits=[j for j,v in enumerate(curve) if np.isfinite(target) and v>=target];dstar=hits[0] if hits else None
            rows.append({'half':h,'phase':'P2','comparison':comp,'R2_patient_equal':full,'dstar_band_index':dstar,'dstar_upper_boundary_mm':[ -10,-5,-2,0,2,4,6,8,10,15,20,30,40,np.inf][dstar] if dstar is not None else np.nan,'n_units':len(ids),'n_patients':len({int(x[0]) for x in ids}),'R2_curve':'|'.join('NA' if not np.isfinite(v) else f'{v:.6f}' for v in curve)})
    # P3 cross-half prediction: training-only per-band median of μ/RxEQD2, then scale to held-out RxEQD2.
    mass=b.pivot_table(index=['patient_id','dkt_region'],columns=['kernel','band_index'],values='kernel_mass',aggfunc='first')
    for test in ['A','B']:
        train='B' if test=='A' else 'A'; trainc=c[c.half.eq(train)].copy(); testc=c[c.half.eq(test)].copy()
        norm=trainc.assign(norm=trainc.mu_EQD2_Gy/trainc.Rx_EQD2_ab2_Gy).groupby('band_index').norm.median()
        q=main[main.half.eq(test)].copy(); predrows=[]
        for row in q.itertuples():
            key=(int(row.patient_id),int(row.dkt_region)); rx=float(c.loc[c.patient_id.eq(key[0]),'Rx_EQD2_ab2_Gy'].iloc[0]); pr={}
            for k in ['TRK585','GEO585_HIST','GISO585']:
                vals=[]; missing=False
                for j in range(14):
                    m=float(mass.loc[key,(k,j)]) if key in mass.index and (k,j) in mass.columns and pd.notna(mass.loc[key,(k,j)]) else 0.0
                    mu=float(norm.get(j,np.nan))
                    if m>1e-12 and not np.isfinite(mu): missing=True
                    vals.append(m*mu if np.isfinite(mu) else 0.0)
                pr[k]=rx*sum(vals) if not missing else np.nan
            predrows.append({'patient_id':key[0],'dkt_region':key[1],**{k+'_pred':v for k,v in pr.items()},'TRK-GEO_pred':pr['TRK585']-pr['GEO585_HIST'] if np.isfinite(pr['TRK585']) and np.isfinite(pr['GEO585_HIST']) else np.nan,'TRK-Giso_pred':pr['TRK585']-pr['GISO585'] if np.isfinite(pr['TRK585']) and np.isfinite(pr['GISO585']) else np.nan})
        pr=pd.DataFrame(predrows); z=q.merge(pr,on=['patient_id','dkt_region'])
        for comp,y,p in [('TRK','TRK585_N_EQD2_Gy','TRK585_pred'),('GEO','GEO585_HIST_N_EQD2_Gy','GEO585_HIST_pred'),('GISO','GISO585_N_EQD2_Gy','GISO585_pred')]:
            r,n,pp=eq_r2(z,y,p);rows.append({'half':test,'phase':'P3_cross_half_train_'+train,'comparison':comp,'R2_patient_equal':r,'n_units':n,'n_patients':pp})
        for comp,y,p in [('TRK-GEO','TRK585_N_EQD2_Gy','GEO585_HIST_N_EQD2_Gy'),('TRK-Giso','TRK585_N_EQD2_Gy','GISO585_N_EQD2_Gy')]:
            z['actual_delta']=z[y]-z[p]; predcol='TRK-GEO_pred' if comp=='TRK-GEO' else 'TRK-Giso_pred';r,n,pp=eq_r2(z,'actual_delta',predcol);rows.append({'half':test,'phase':'P3_cross_half_train_'+train,'comparison':comp,'R2_patient_equal':r,'n_units':n,'n_patients':pp})
    pd.DataFrame(rows).to_csv(O/'DDL_P1_P2_P3_SPLIT_HALF_FINAL.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
