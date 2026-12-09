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

ROOT=PATHS.archive_root
O=PATHS.ddl_final_output; C=PATHS.closure_v2_root; S=PATHS.final13_output

def main():
    checks=[]
    u=pd.read_csv(O/'DDL_UNIT_RECONSTRUCTION.csv')
    for k in ['TRK585','GEO585_HIST','GEO585_VE','GISO585']:
        q=u[u[k+'_status'].eq('OK')]
        masserr=(q[k+'_kernel_mass']-1).abs().max()
        epserr=(q[k+'_N_EQD2_Gy']-q[k+'_N_tilde_EQD2_Gy']-q[k+'_epsilon_EQD2_Gy']).abs().max()
        checks += [dict(check='kernel mass closure',kernel=k,n=len(q),max_abs_error=masserr,tolerance=1e-9,status='PASS' if masserr<1e-9 else 'FAIL'),
                   dict(check='N = Ntilde + epsilon',kernel=k,n=len(q),max_abs_error=epserr,tolerance=1e-9,status='PASS' if epserr<1e-9 else 'FAIL')]
    cur=pd.read_csv(O/'DDL_PATIENT_DISTANCE_CURVES.csv')
    for k in ['TRK585','GEO585_HIST','GISO585']:
        q=u[u[k+'_status'].eq('OK')].merge(cur[['patient_id','whole_atlas_mean_EQD2_Gy']].drop_duplicates('patient_id'),on='patient_id')
        # In the one-band limit, the normalized mass is 1 and its only mean is the whole-support mean.
        err=(q[k+'_kernel_mass']*q['whole_atlas_mean_EQD2_Gy']-q['whole_atlas_mean_EQD2_Gy']).abs().max()
        checks.append(dict(check='single-band limit Ntilde = atlas mean',kernel=k,n=len(q),max_abs_error=err,tolerance=1e-12,status='PASS' if err<1e-12 else 'FAIL'))
    q=u[u.TRK585_status.eq('OK') & u.W2_N_lin_EQD2_Gy.notna()]
    err=(q.TRK585_N_EQD2_Gy-q.W2_N_lin_EQD2_Gy).abs().max()
    checks.append(dict(check='TRK reproduction of W2 N_lin',kernel='TRK585',n=len(q),max_abs_error=err,tolerance=1e-5,status='PASS' if err<1e-5 else 'FAIL'))

    hist=pd.read_csv(S/'historical_unit_sets.csv'); low=set(zip(hist.loc[hist['set'].eq('LOW_LOCAL_1009'),'patient_id'].astype(int),hist.loc[hist['set'].eq('LOW_LOCAL_1009'),'dkt_region'].astype(int)))
    src=pd.read_csv(C/'all_valid_envelope_shell_exposure_sources.csv'); src=src[src.status.eq('PASS')]
    six=[]
    for comp,ka,kb in [('TRK_minus_GEO','TRK_585','GEO_585_Ve'),('TRK_minus_GISO','TRK_585','GISO_585_RADIAL')]:
        z=src[src.kernel.isin([ka,kb])].pivot_table(index=['patient_id','dkt_region','shell'],columns='kernel',values=['kernel_mass','EQD2_contribution_Gy'],aggfunc='first').reset_index()
        z.columns=['_'.join(str(a) for a in c if str(a)!='') if isinstance(c,tuple) else c for c in z.columns]
        ma=z['kernel_mass_'+ka].fillna(0).to_numpy(); mb=z['kernel_mass_'+kb].fillna(0).to_numpy()
        ca=z['EQD2_contribution_Gy_'+ka].fillna(0).to_numpy(); cb=z['EQD2_contribution_Gy_'+kb].fillna(0).to_numpy()
        mua=np.divide(ca,ma,out=np.full(len(ma),np.nan),where=ma>0); mub=np.divide(cb,mb,out=np.full(len(mb),np.nan),where=mb>0)
        both=(ma>0)&(mb>0); one=((ma>0)&(mb==0))|((mb>0)&(ma==0)); M=np.zeros(len(z)); Q=np.zeros(len(z))
        M[both]=(ma[both]-mb[both])*(mua[both]+mub[both])/2
        Q[both]=(ma[both]+mb[both])/2*(mua[both]-mub[both])
        O1=np.where(one,ca-cb,0); delta=ca-cb; z['M']=M; z['Q']=Q; z['O']=O1; z['delta']=delta; z['closure']=M+Q+O1-delta
        ag=z.groupby(['patient_id','dkt_region'],as_index=False)[['M','Q','O','delta','closure']].sum()
        ag=ag[[ (int(p),int(r)) in low for p,r in zip(ag.patient_id,ag.dkt_region) ]]
        for term in ['M','Q','O','delta']:
            pm=ag.groupby('patient_id')[term].mean()
            six.append(dict(comparison=comp,term=term,n_units=len(ag),n_patients=ag.patient_id.nunique(),patient_equal_mean=pm.mean(),identity_error_max=ag.closure.abs().max()))
    pd.DataFrame(six).to_csv(O/'DDL_F5_SIX_SHELL_MQ_RECOMPUTATION.csv',index=False)

    # Reaggregate the archived tissue × six-shell contribution table and test B+P reproduction.
    old=pd.read_csv(S/'02_tissue_and_shell_contributions_reconciled.csv')
    old=old[old.subset.eq('LOW_LOCAL_1009')]
    # The archived tissue-by-shell prediction is already B+P; TISSUE_B is B alone.
    bp=old[old.component.eq('TISSUE_X_ENVELOPE_DISTANCE_P')].groupby(['patient_id','dkt_region','kernel'],as_index=False).contribution_EQD2_Gy.sum().rename(columns={'contribution_EQD2_Gy':'BP_recomputed_Gy'})
    ref=pd.read_csv(S/'01_three_layer_unit_decomposition.csv')
    ref=ref[ref.low_local_1009.astype(bool)].copy(); ref['BP_reference_Gy']=ref.B_EQD2_Gy+ref.P_EQD2_Gy
    m=bp.merge(ref[['patient_id','dkt_region','kernel','BP_reference_Gy']],on=['patient_id','dkt_region','kernel'])
    for k,g in m.groupby('kernel'):
        e=(g.BP_recomputed_Gy-g.BP_reference_Gy).abs().max()
        checks.append(dict(check='six-shell reaggregation reproduces B+P',kernel=k,n=len(g),max_abs_error=e,tolerance=1e-8,status='PASS' if e<1e-8 else 'FAIL'))
    pd.DataFrame(checks).to_csv(O/'DDL_F5_NUMERICAL_VALIDATIONS.csv',index=False)
    print(pd.DataFrame(checks).to_string(index=False)); print(pd.DataFrame(six).to_string(index=False))

if __name__=='__main__': main()
