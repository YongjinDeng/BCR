from __future__ import annotations
import os,time,gc,sys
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
from scipy.ndimage import distance_transform_edt
import run_ddl_production as d
O=d.OUT; CP=O/'robustness_checkpoints'; CP.mkdir(exist_ok=True)

def eq_at_ab(phys,nfx,ab):
    return np.asarray(phys,float)*(np.asarray(phys,float)/float(nfx)+ab)/(2.+ab)

def build_maps(assets,valid,lesion):
    wimg,W,roiids,dkt,pwm,tf,cats,shcache,wids,trk,geo,weight,vmap=assets
    Wf=W.ravel(); omega=Wf&valid.ravel()&(~lesion.ravel())
    trkreg,_=d.obs.composite(trk,weight,Wf,omega,omega.size)
    georeg,_=d.obs.composite(geo,weight,Wf,omega,omega.size)
    iso=d.obs.make_iso(trkreg,dkt,roiids,Wf,omega,shcache,wids,None)
    vew={e:weight[e]*vmap[e] for e in weight if e in vmap}
    geove,_=d.obs.composite(geo,vew,Wf,omega,omega.size)
    return {'TRK':trkreg,'GEO':georeg,'GEO_VE':geove,'GISO':iso}

def band_mu(eq,ok,les,atlas,sd,vm,edges):
    if not np.isfinite(sd).any(): return np.full(eq.size,-1,np.int8),np.full(len(edges)+1,np.nan)
    idx=np.searchsorted(edges,sd.ravel(),side='left').astype(np.int8)
    mask=atlas&ok&(~les)&np.isfinite(eq); ii=np.flatnonzero(mask.ravel())
    sums=np.bincount(idx[ii],weights=eq.ravel()[ii].astype(float)*vm,minlength=len(edges)+1)
    vols=np.bincount(idx[ii],minlength=len(edges)+1)*vm
    mu=np.divide(sums,vols,out=np.full(len(edges)+1,np.nan),where=vols>0)
    return idx,mu

def one_scenario(pid,scenario,eq,phys,valid,les,atlas,sd,vm,edges,maps,wr):
    idx,mu=band_mu(eq,valid,les,atlas,sd,vm,edges); rows=[]
    for rr in wr.itertuples():
        reg=int(rr.dkt_region); row={'patient_id':int(pid),'dkt_region':reg,'scenario':scenario}
        for name,kmap in maps.items():
            if reg not in kmap: row[name+'_N']=np.nan;row[name+'_NT']=np.nan;continue
            ids,kw,den,ratio=kmap[reg];ids=np.asarray(ids,int);kw=np.asarray(kw,float)
            actual=float(np.dot(kw,eq.ravel()[ids].astype(float)))
            mass=np.bincount(idx[ids],weights=kw,minlength=len(edges)+1) if np.all(idx[ids]>=0) else np.zeros(len(edges)+1)
            miss=(mass>1e-12)&~np.isfinite(mu); reduced=np.nan if miss.any() else float(np.dot(mass,np.nan_to_num(mu,nan=0)))
            if not np.isfinite(sd).any(): reduced=np.nan
            row[name+'_N']=actual;row[name+'_NT']=reduced;row[name+'_mass_unassigned']=float(kw.sum()-mass.sum())
        rows.append(row)
    return rows

def main():
    t0=time.time(); assets=d.obs.load_assets(); wimg,W,roiids,dkt,pwm,tf,cats,shcache,wids,trk,geo,weight,vmap=assets
    shape=W.shape; n1,n2,n3=shape
    atlas,tissue,subt=d.atlas_masks(wimg,dkt); wm=np.asarray(pwm,float); vm=float(abs(np.linalg.det(wimg.affine[:3,:3]))); spacing=tuple(map(float,wimg.header.get_zooms()[:3]))
    w=pd.read_csv(d.W2/'W2_REGION_EXPOSURES.csv');w=w[(w.status=='PASS')&np.isfinite(w.N_lin_EQD2_Gy)];pids=sorted(w.patient_id.astype(int).unique()); outrows=[]
    low,high,common,sens,envp=d.loadsets()
    for pid in pids:
        f=CP/f'robust_{int(pid):03d}.csv'
        if f.exists():outrows.extend(pd.read_csv(f).to_dict('records'));continue
        im,phys,eq,les,valid,nfx,rx,src=d.obs.load_dose(int(pid))
        valid=np.asarray(valid,bool)&np.isfinite(phys)&np.isfinite(eq);les=np.asarray(les,bool);env=valid&(phys>=.95*rx)
        if env.any():
            dout=distance_transform_edt(~env,sampling=spacing)-.5*min(spacing);din=-(distance_transform_edt(env,sampling=spacing)-.5*min(spacing));sd=np.where(env,din,dout).astype(np.float32);del dout,din
        else:sd=np.full(phys.shape,np.nan,np.float32)
        maps=build_maps(assets,valid,les);wr=w[w.patient_id.eq(pid)]; rows=[]
        rows+=one_scenario(pid,'WIDTH_X0.5',eq,phys,valid,les,atlas,sd,vm,d.EDGES*.5,maps,wr)
        rows+=one_scenario(pid,'WIDTH_X2',eq,phys,valid,les,atlas,sd,vm,d.EDGES*2,maps,wr)
        eq3=eq_at_ab(phys,nfx,3)
        rows+=one_scenario(pid,'ALPHA_BETA_3',eq3,phys,valid,les,atlas,sd,vm,d.EDGES,maps,wr)
        # Within-distance tissue increment: white matter probability >=0.5 versus other atlas-covered tissue.
        idx,mu=band_mu(eq,valid,les,atlas,sd,vm,d.EDGES);white=(wm>=.5)&atlas;other=(~(wm>=.5))&atlas;atlas_flat=atlas.ravel();whitef=white.ravel();otherf=other.ravel();wmf=wm.ravel()
        mu_groups=[]
        for gm in [white,other]:
            use=gm&valid&(~les)&np.isfinite(eq)&np.isfinite(sd)
            ii=np.flatnonzero(use.ravel());bb=idx[ii];ss=np.bincount(bb,weights=eq.ravel()[ii].astype(float)*vm,minlength=14);vv=np.bincount(bb,minlength=14)*vm
            mu_groups.append(np.divide(ss,vv,out=np.full(14,np.nan),where=vv>0))
        tissue_rows=[]
        for rr in wr.itertuples():
            reg=int(rr.dkt_region);u={'patient_id':int(pid),'dkt_region':reg,'scenario':'TISSUE_SPLIT'}
            for name,kmap in maps.items():
                if reg not in kmap:u[name+'_N']=np.nan;u[name+'_NT']=np.nan;continue
                ids,kw,den,ratio=kmap[reg];ids=np.asarray(ids,int);kw=np.asarray(kw,float);u[name+'_N']=float(np.dot(kw,eq.ravel()[ids].astype(float)))
                bid=idx[ids]
                if np.all(bid>=0):
                    massw=np.bincount(bid,weights=kw*whitef[ids],minlength=14)
                    masso=np.bincount(bid,weights=kw*otherf[ids],minlength=14)
                    massu=np.bincount(bid,weights=kw*(~atlas_flat[ids]),minlength=14)
                    u[name+'_mass_distance_unassigned']=0.0
                    bad=np.any(massu>1e-12) or np.any((massw>1e-12)&~np.isfinite(mu_groups[0])) or np.any((masso>1e-12)&~np.isfinite(mu_groups[1]))
                    u[name+'_NT']=np.nan if bad else float(np.dot(massw,np.nan_to_num(mu_groups[0]))+np.dot(masso,np.nan_to_num(mu_groups[1])))
                    u[name+'_mass_outside_atlas']=float(massu.sum())
                else:
                    u[name+'_NT']=np.nan;u[name+'_mass_outside_atlas']=float(kw[~atlas_flat[ids]].sum());u[name+'_mass_distance_unassigned']=float(kw.sum())
            tissue_rows.append(u)
        rows+=tissue_rows
        # Common translations: shift dose, physical envelope distance and its sampling together.
        # Existing signed-distance image is sampled at the exact integer-voxel displacement; no new EDT is run.
        n1,n2,n3=shape;A=wimg.affine[:3,:3];brainids=np.flatnonzero(atlas.ravel()&(~les.ravel()))
        brainijk=np.column_stack((brainids//(n2*n3),(brainids//n3)%n3,brainids%n3))
        shift_states=[(f'{amp}mm_{ax}{sgn}',tuple(sgn*amp if j==axid else 0 for j in range(3))) for amp in (3,5) for axid,ax in enumerate('XYZ') for sgn in (1,-1)]
        shift_band_rows=[]
        lowkeys=low
        for state,delta in (shift_states if env.any() else []):
            off=np.rint(-np.linalg.solve(A,np.asarray(delta,float))).astype(int);qb=brainijk+off;inside=np.all((qb>=0)&(qb<np.asarray(shape)),axis=1)
            bflat=qb[inside,0]*(n2*n3)+qb[inside,1]*n3+qb[inside,2];good=valid.ravel()[bflat];bflat=bflat[good]
            bdist=sd.ravel()[bflat];binb=np.searchsorted(d.EDGES,bdist,side='left');bdose=eq.ravel()[bflat].astype(float)
            sums=np.bincount(binb,weights=bdose*vm,minlength=14);vol=np.bincount(binb,minlength=14)*vm
            mush=np.divide(sums,vol,out=np.full(14,np.nan),where=vol>0)
            for rr in wr.itertuples():
                reg=int(rr.dkt_region);key=(int(pid),reg)
                if key not in lowkeys:continue
                u={'patient_id':int(pid),'dkt_region':reg,'scenario':'SHIFT_'+state,'shift_brain_voxels':len(bflat)}
                for name,kmap in maps.items():
                    if reg not in kmap:u[name+'_N']=np.nan;u[name+'_NT']=np.nan;u[name+'_kernel_valid_mass']=0;continue
                    ids,kw,den,ratio=kmap[reg];ids=np.asarray(ids,int);kw=np.asarray(kw,float)
                    ik=ids//(n2*n3);jk=(ids//n3)%n2;kk=ids%n3;qk=np.column_stack((ik,jk,kk))+off;insidek=np.all((qk>=0)&(qk<np.asarray(shape)),axis=1)
                    kflat=np.zeros(len(ids),np.int64);kflat[insidek]=qk[insidek,0]*(n2*n3)+qk[insidek,1]*n3+qk[insidek,2];insidek &= valid.ravel()[kflat]
                    cov=float(kw[insidek].sum());u[name+'_kernel_valid_mass']=cov
                    if cov<1-1e-8:u[name+'_N']=np.nan;u[name+'_NT']=np.nan;continue
                    distk=sd.ravel()[kflat];kb=np.searchsorted(d.EDGES,distk,side='left');mass=np.bincount(kb,weights=kw,minlength=14);dosek=eq.ravel()[kflat].astype(float);N=float(np.dot(kw,dosek));miss=(mass>1e-12)&~np.isfinite(mush);NT=np.nan if miss.any() else float(np.dot(mass,np.nan_to_num(mush)))
                    u[name+'_N']=N;u[name+'_NT']=NT
                    if key in common or key in sens:
                        for bandid in range(14):shift_band_rows.append({'patient_id':int(pid),'dkt_region':reg,'state':state,'kernel':name,'band_index':bandid,'kernel_mass':float(mass[bandid]),'mu_EQD2_Gy':float(mush[bandid]) if np.isfinite(mush[bandid]) else np.nan,'contribution_EQD2_Gy':float(mass[bandid]*mush[bandid]) if mass[bandid]>0 and np.isfinite(mush[bandid]) else np.nan,'kernel_valid_mass':cov})
                rows.append(u)
        if shift_band_rows:pd.DataFrame(shift_band_rows).to_csv(CP/f'shift_bands_{int(pid):03d}.csv',index=False)
        out=pd.DataFrame(rows);out.to_csv(f,index=False);outrows.extend(rows)
        print(f'patient {pid}: base robustness sec={time.time()-t0:.1f}',flush=True)
        del phys,eq,eq3,les,valid,sd,maps,rows;gc.collect()
    pd.DataFrame(outrows).to_csv(O/'DDL_ROBUSTNESS_UNIT_RESULTS.csv',index=False)

if __name__=='__main__': main()
