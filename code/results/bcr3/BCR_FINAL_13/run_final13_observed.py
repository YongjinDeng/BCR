from __future__ import annotations
import os
os.environ.setdefault('OMP_NUM_THREADS','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1')
import sys, json, csv, hashlib, time, gc, re
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import numpy as np, pandas as pd, nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import distance_transform_edt

ROOT=PATHS.archive_root
OUT=PATHS.final13_output
OUT.mkdir(parents=True,exist_ok=True)
LOG=OUT/'observed_production.log'
TEMPLATE=PATHS.template_root
W2=PATHS.w2_root
FP=PATHS.fp_root
CD1=PATHS.core_dose_01_root
CD2=PATHS.core_dose_02_root
VTR_DIR=ROOT/'results'/'bcr3'/'G_kernel_Vtr_realization_20261130'
ATT=PATHS.attempt_root
sys.path.insert(0,str(PATHS.rno_code_root))
import run_core_x1_x4_x6 as core

def log(s):
    line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {s}'
    print(line,flush=True)
    with LOG.open('a',encoding='utf-8') as f:f.write(line+'\n')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic_csv(p,df):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');df.to_csv(tmp,index=False);tmp.replace(p)
def load_dose(pid):
    p=W2/'patients'/f'{pid:03d}'
    if (p/'mapped_physical_dose.nii.gz').exists():
        im=nib.load(str(p/'mapped_physical_dose.nii.gz'));phys=np.asarray(im.dataobj,dtype=np.float32)
        eq=np.asarray(nib.load(str(p/'mapped_eqd2_planned_assumed.nii.gz')).dataobj,dtype=np.float32)
        lesion=np.asarray(nib.load(str(p/'mapped_gtv.nii.gz')).dataobj)>0
        vp=p/'mapped_valid_support.nii.gz';valid=np.asarray(nib.load(str(vp)).dataobj)>0 if vp.exists() else np.ones(phys.shape,bool)
        m=json.loads((p/'patient_manifest.json').read_text(encoding='utf-8'))['dose_provenance']
        return im,phys,eq,lesion,valid,int(m['nfx_planned']),float(m['Rx_Gy']),'W2_FINAL'
    if pid in (31,68,199):
        d=ATT/'dose_and_eqd2_results'/f'{pid:03d}_dose_Gy_DKTgrid.nii.gz';e=ATT/'dose_and_eqd2_results'/f'{pid:03d}_EQD2_planned_assumed_DKTgrid.nii.gz';g=ATT/'patient_to_template_transforms'/f'{pid:03d}'/'gtv_in_DKTgrid.nii.gz'
        if not d.exists(): d=ATT/'dose_and_eqd2_results'/f'{pid:03d}_physical_dose_Gy_DKTgrid.nii.gz'
        im=nib.load(str(d));phys=np.asarray(im.dataobj,dtype=np.float32);eq=np.asarray(nib.load(str(e)).dataobj,dtype=np.float32);lesion=np.asarray(nib.load(str(g)).dataobj)>0
        return im,phys,eq,lesion,np.ones(phys.shape,bool),{31:30,68:30,199:15}[pid],{31:60.,68:60.,199:40.05}[pid],'ATTEMPT05_REUSED'
    raise FileNotFoundError(f'no dose asset for patient {pid}')

def load_assets():
    wimg=nib.load(str(TEMPLATE/'W_05.nii.gz'));shape=wimg.shape[:3];aff=wimg.affine;W=np.asarray(wimg.dataobj)>0;wf=W.ravel();nvox=wf.size;vv=float(abs(np.linalg.det(aff[:3,:3])))
    atlas=ROOT/'external'/'SynthSeg'/'human_T1w_gate_template_20261114'/'human_T1w_dkt62_dissolved.nii.gz'
    dkt=np.rint(np.asarray(resample_from_to(nib.load(str(atlas)),(shape,aff),order=0,mode='constant',cval=0).dataobj)).astype(np.int16)
    roi_ids=np.unique(dkt);roi_ids=roi_ids[roi_ids>0]
    if len(roi_ids)!=62:raise RuntimeError(f'DKT labels {len(roi_ids)} != 62')
    pwm=np.asarray(nib.load(str(TEMPLATE/'P_WM_DKT_GRID.nii.gz')).dataobj,dtype=np.float32)
    if pwm.shape!=shape:raise RuntimeError('P_WM grid differs from W05')
    tissue_img=nib.load(str(ROOT/'atlas'/'dsi_studio'/'dsi_studio_win'/'atlas'/'human'/'FreeSurferDKT_Tissue.nii.gz'))
    subt_img=nib.load(str(ROOT/'atlas'/'dsi_studio'/'dsi_studio_win'/'atlas'/'human'/'FreeSurferDKT_Subcortical.nii.gz'))
    tissue=np.rint(np.asarray(resample_from_to(tissue_img,(shape,aff),order=0,mode='constant',cval=0).dataobj)).astype(np.int16)
    subt=np.rint(np.asarray(resample_from_to(subt_img,(shape,aff),order=0,mode='constant',cval=0).dataobj)).astype(np.int16)
    # Tissue partition: direct DKT cortex; source DSI CSF/subcortical labels; WM>=0.5 from the frozen W05 probability map;
    # WM lobe is a deterministic nearest-cortical-parcel extension, with the DKT parcel-to-lobe mapping frozen below.
    cortical=(dkt>0)&W
    _,near_idx=distance_transform_edt(~cortical,return_indices=True)
    near_lab=dkt[tuple(near_idx)].astype(np.int16)
    del near_idx
    names={}
    f=ROOT/'atlas'/'dsi_studio'/'dsi_studio_win'/'atlas'/'human'/'FreeSurferDKT_Cortical.txt'
    for line in f.read_text(encoding='utf-8').splitlines():
        m=re.match(r'\s*(\d+)\s+([A-Za-z0-9_\-]+)',line)
        if m:names[int(m.group(1))]=m.group(2).lower()
    def lobe(n):
        # Based only on the standardized DKT parcel name; non-lobar insular/cingulate parcels remain other tissue.
        if any(x in n for x in ('frontal','orbitofrontal','pars_opercularis','pars_orbitalis','pars_triangularis','precentral','paracentral')):return 'FRONTAL'
        if any(x in n for x in ('parietal','supramarginal','postcentral','precuneus')):return 'PARIETAL'
        if any(x in n for x in ('temporal','fusiform','entorhinal','parahippocampal')):return 'TEMPORAL'
        if any(x in n for x in ('occipital','cuneus','lingual','pericalcarine')):return 'OCCIPITAL'
        return None
    cats=[f'DKT_{int(x):02d}' for x in roi_ids]+['WM_L_FRONTAL','WM_L_PARIETAL','WM_L_TEMPORAL','WM_L_OCCIPITAL','WM_R_FRONTAL','WM_R_PARIETAL','WM_R_TEMPORAL','WM_R_OCCIPITAL','SUBCORTICAL_GM_L','SUBCORTICAL_GM_R','CSF_VENTRICULAR','OTHER_VALID']
    labmap={int(x):i for i,x in enumerate(roi_ids)};catmap={c:i for i,c in enumerate(cats)}
    tf=np.full(nvox,-1,np.int16);df=dkt.ravel();wfprob=pwm.ravel();tif=tissue.ravel();suf=subt.ravel();near=near_lab.ravel()
    # Disjoint priority: DKT cortex > CSF > subcortical GM > lobar WM > other.
    for lab,ix in labmap.items():tf[(df==lab)&wf.ravel()]=ix
    csf_ids={2,3,6,7,10,11}
    m=(tf<0)&wf.ravel()&np.isin(tif,list(csf_ids));tf[m]=catmap['CSF_VENTRICULAR']
    left_sg={1,2,3,4,5,6,7,8};right_sg={10,11,12,13,14,15,16,17}
    m=(tf<0)&wf.ravel()&np.isin(suf,list(left_sg));tf[m]=catmap['SUBCORTICAL_GM_L']
    m=(tf<0)&wf.ravel()&np.isin(suf,list(right_sg));tf[m]=catmap['SUBCORTICAL_GM_R']
    for idx,lab in enumerate(roi_ids):
        n=names.get(int(lab),'');lo=lobe(n)
        if lo:
            side='L' if n.startswith('left_') else 'R'
            cname=f'WM_{side}_{lo}';m=(tf<0)&wf.ravel()&(wfprob>=.5)&(near==lab);tf[m]=catmap[cname]
    tf[(tf<0)&wf.ravel()]=catmap['OTHER_VALID']
    if np.any(tf[wf.ravel()]<0):raise RuntimeError('tissue labels fail to cover W05')
    # Exact grid distance-squared shells for radial Giso; cached per DKT ROI as uint16 over W05 voxels.
    iso_dir=OUT/'cache'/'iso_shell_ids';iso_dir.mkdir(parents=True,exist_ok=True);wids=np.flatnonzero(wf)
    shell_cache={}
    for lab in roi_ids:
        pp=iso_dir/f'roi_{int(lab):02d}.npy'
        if pp.exists():sid=np.load(pp,mmap_mode='r')
        else:
            dist=distance_transform_edt(df.reshape(shape)!=int(lab))
            sid=np.rint(dist.ravel()[wids]**2).astype(np.uint16);np.save(pp,sid);del dist
        shell_cache[int(lab)]=sid
    # 585 edge weights and exact real TRK kernels.
    ew=pd.read_csv(ROOT/'BCR2'/'001'/'results'/'BCR2_001_EDGE_COVERAGE_STATES.csv')
    weight={tuple(sorted((int(r.roi_i),int(r.roi_j)))):float(r.weight_count) for r in ew.itertuples() if float(r.weight_count)>0}
    trk=core.load_kernels()
    vsrc=pd.read_csv(VTR_DIR/'Vtr_source_585_edges.csv');vmap={tuple(sorted((int(r.region_i),int(r.region_j)))):float(r.Vsupport_mm3) for r in vsrc.itertuples()}
    if len(trk)!=585 or len(vmap)!=585:raise RuntimeError(f'edge count mismatch trk={len(trk)} V={len(vmap)}')
    gm=pd.read_csv(FP/'G_kernel_1890_manifest.csv').set_index('edge_id')
    geo={}
    for e in sorted(trk):
        eid=f'{e[0]}-{e[1]}';row=gm.loc[eid];idxfile=FP/str(row.path_index_file)
        z=np.load(idxfile,allow_pickle=False);V=vmap[e];cum=np.asarray(z['shell_cumvol'],float);ends=np.asarray(z['shell_end'],int);counts=np.asarray(z['shell_count'],int)
        b=int(np.searchsorted(cum,V,side='left'))
        if b>=len(cum):raise RuntimeError(f'geo V exceeds path cache {e}')
        end=int(ends[b]);start=0 if b==0 else int(ends[b-1]);prev=0. if b==0 else float(cum[b-1]);frac=(V-prev)/(int(counts[b])*vv)
        ids=np.asarray(z['sorted_flat'][:end],np.int32);kw=np.ones(end,np.float64);kw[start:end]=np.clip(frac,0,1)*vv;kw/=V
        if not np.isclose(kw.sum(),1,atol=1e-6):raise RuntimeError(f'GEO mass error {e}')
        geo[e]=(ids,kw)
    return wimg,W,roi_ids,dkt,pwm,tf,cats,shell_cache,wids,trk,geo,weight,vmap

def composite(kernels,weight,Wflat,omega,nvox):
    parts={int(r):([],[]) for r in range(1,63)};full=np.zeros(63,float)
    for e,(ids,kw) in kernels.items():
        wt=weight.get(e,0.)
        if wt<=0:continue
        inside=Wflat[ids];mass=float(kw[inside].sum())
        if mass<=0:continue
        for r in e:full[r]+=wt*mass
        keep=omega[ids]
        if keep.any():
            for r in e:parts[r][0].append(ids[keep]);parts[r][1].append(kw[keep]*wt)
    out={}
    for r,(ip,wp) in parts.items():
        if not ip or full[r]<=0:continue
        ids=np.concatenate(ip);ww=np.concatenate(wp);u,inv=np.unique(ids,return_inverse=True);v=np.bincount(inv,weights=ww,minlength=len(u));den=float(v.sum())
        ratio=den/full[r]
        if den>0 and ratio>=.25-1e-12:
            out[r]=(u.astype(np.int32),(v/den).astype(np.float64),den,ratio)
    return out,full

def make_iso(trkreg,labels,roi_ids,Wflat,omega,shell_cache,wids,full_ref):
    out={};wpos=np.full(Wflat.size,-1,np.int32);wpos[np.flatnonzero(Wflat)]=np.arange(int(Wflat.sum()),dtype=np.int32)
    for r,(ids,kw,den,ratio) in trkreg.items():
        sid=shell_cache[r];ix=wpos[ids]
        sm=np.bincount(sid[ix],weights=kw,minlength=int(sid.max())+1)
        cnt=np.bincount(sid,minlength=len(sm))
        allw=np.divide(sm[sid],cnt[sid],out=np.zeros(len(sid),np.float64),where=cnt[sid]>0)
        vals=np.zeros(Wflat.size,np.float64);vals[wids]=allw
        # The isotropic radial kernel is constructed as a unit-mass regional kernel over W05;
        # its retained-mass gate is therefore relative to 1, not to the unnormalised sum of
        # incident edge counts used while building the TRK composite.
        om=omega[wids];ret=vals[wids][om];mass=float(ret.sum());gate=mass
        if mass>0 and gate>=.25-1e-12:
            kept=wids[om];out[r]=(kept.astype(np.int32),(ret/mass).astype(np.float64),mass,gate)
    return out

def signed_shell(phys,rx,W,spacing):
    env=(phys>=.95*rx)
    if not env.any():
        # Preserve tissue-only and N calculations, but leave all envelope-distance terms undefined.
        return env,np.full(phys.shape,np.nan,np.float32),np.full(phys.shape,-1,np.int8)
    outside=distance_transform_edt(~env,sampling=spacing)-.5*min(spacing)
    inside=-(distance_transform_edt(env,sampling=spacing)-.5*min(spacing))
    sd=np.where(env,inside,outside).astype(np.float32)
    # boundaries are unique: <=0, (0,5], (5,10], (10,20], (20,40], >40.
    sh=np.full(sd.shape,5,np.int8);sh[sd<=0]=0;sh[(sd>0)&(sd<=5)]=1;sh[(sd>5)&(sd<=10)]=2;sh[(sd>10)&(sd<=20)]=3;sh[(sd>20)&(sd<=40)]=4
    return env,sd,sh

def decompose(ids,kw,dose,tf,sh,omega,voxel_volume):
    n=float(np.dot(kw,dose.ravel()[ids].astype(np.float64)))
    t=tf[ids];s=sh.ravel()[ids];m_t=np.bincount(t,weights=kw,minlength=int(tf.max())+1)
    # Anatomical Dbar uses physical voxel-volume weights over the patient-valid nonlesion support.
    of=np.flatnonzero(omega);ot=tf[of];os=sh.ravel()[of];od=dose.ravel()[of].astype(np.float64)
    cnt_t=np.bincount(ot,minlength=len(m_t))*voxel_volume;sum_t=np.bincount(ot,weights=od*voxel_volume,minlength=len(m_t))
    db_t=np.divide(sum_t,cnt_t,out=np.zeros_like(sum_t),where=cnt_t>0)
    B=float(np.dot(m_t,db_t))
    if np.any(s<0):
        # The physical 95%-Rx envelope is absent; do not fabricate distance bins.
        m_tr=np.zeros(len(m_t)*6,float);db_tr=np.full(len(m_tr),np.nan);B2=P=C=np.nan;err=np.nan
    else:
        m_tr=np.bincount(t*6+s,weights=kw,minlength=(int(tf.max())+1)*6)
        tid=ot*6+os;cnt_tr=np.bincount(tid,minlength=len(m_tr))*voxel_volume;sum_tr=np.bincount(tid,weights=od*voxel_volume,minlength=len(m_tr));db_tr=np.divide(sum_tr,cnt_tr,out=np.zeros_like(sum_tr),where=cnt_tr>0)
        B2=float(np.dot(m_tr,db_tr));P=B2-B;C=n-B2;err=n-(B+P+C)
    return {'N_EQD2_Gy':n,'B_tissue_Gy':B,'P_envelope_distance_Gy':P,'C_within_tissue_shell_Gy':C,'B2_tissue_shell_Gy':B2,'identity_error_Gy':err,'kernel_mass':float(kw.sum()),'DKT_kernel_mass':float(m_t[:62].sum()),'non_DKT_kernel_mass':float(m_t[62:].sum())},m_t,m_tr,db_t,db_tr

def main():
    started=time.time();log('load frozen grids/kernels/tissue sources')
    wimg,W,roi_ids,dkt,pwm,tf,cats,shell_cache,wids,trk,geo,weight,vmap=load_assets();shape=W.shape;Wf=W.ravel();spacing=tuple(map(float,wimg.header.get_zooms()[:3]));vv=float(abs(np.linalg.det(wimg.affine[:3,:3])))
    log(f'assets loaded shape={shape} W05={int(W.sum())} TRK={len(trk)} GEO={len(geo)} tissue_categories={len(cats)}')
    exposure=pd.read_csv(W2/'W2_REGION_EXPOSURES.csv');exposure=exposure[(exposure.status=='PASS')&np.isfinite(exposure.N_lin_EQD2_Gy)].copy();exposure['patient_id']=exposure.patient_id.astype(int);exposure['dkt_region']=exposure.dkt_region.astype(int)
    common=pd.read_csv(CD2/'01_common_support_exposures.csv');lowset=set(map(tuple,common.loc[common.common_lowdose_primary,['patient_id','dkt_region']].astype(int).to_numpy()))
    d1=pd.read_csv(CD1/'03_directional_exposure_results.csv');high=d1[(d1.low_local_flag.astype(bool))&(d1.N_lin_EQD2_Gy>=30)].copy();highset=set(zip(high.patient_id.astype(int),high.dkt_region.astype(int)))
    if len(lowset)!=1009 or len(highset)!=36:raise RuntimeError(f'historical unit sets differ low={len(lowset)} high={len(highset)}')
    atomic_csv(OUT/'historical_unit_sets.csv',pd.concat([pd.DataFrame([{'patient_id':p,'dkt_region':r,'set':'LOW_LOCAL_1009'} for p,r in sorted(lowset)]),pd.DataFrame([{'patient_id':p,'dkt_region':r,'set':'HIGH_EXPOSURE_36'} for p,r in sorted(highset)])],ignore_index=True))
    # Provenance and asset fingerprint; no Y, longitudinal volume, or follow-up labels are opened.
    source_paths=[TEMPLATE/'W_05.nii.gz',TEMPLATE/'P_WM_DKT_GRID.nii.gz',TEMPLATE/'BCR2_001_REAL_EDGE_KERNELS_V2.npz',ROOT/'atlas/dsi_studio/dsi_studio_win/atlas/human/FreeSurferDKT_Cortical.nii.gz',ROOT/'atlas/dsi_studio/dsi_studio_win/atlas/human/FreeSurferDKT_Tissue.nii.gz',ROOT/'atlas/dsi_studio/dsi_studio_win/atlas/human/FreeSurferDKT_Subcortical.nii.gz',VTR_DIR/'Vtr_source_585_edges.csv',FP/'G_kernel_1890_manifest.csv',CD1/'03_directional_exposure_results.csv',CD2/'01_common_support_exposures.csv',W2/'W2_REGION_EXPOSURES.csv']
    assetrows=[{'path':str(p),'exists':p.exists(),'sha256':sha(p) if p.exists() else ''} for p in source_paths]
    atomic_csv(OUT/'input_asset_manifest.csv',pd.DataFrame(assetrows))
    tissue_rows=[]
    for i,c in enumerate(cats):tissue_rows.append({'tissue_id':i,'tissue_label':c,'source_or_rule':'DKT atlas' if i<62 else ('P_WM_DKT_GRID>=0.5 plus nearest sourced DKT cortical parcel-to-lobe map' if c.startswith('WM_') else 'FreeSurferDKT_Tissue/Subcortical sourced labels' if 'CSF' in c or 'SUBCORTICAL' in c else 'residual within W05 after source-defined categories')})
    atomic_csv(OUT/'tissue_partition_manifest.csv',pd.DataFrame(tissue_rows))
    w2map=exposure.set_index(['patient_id','dkt_region'])['N_lin_EQD2_Gy'].to_dict()
    allunit=[];layer_detail=[];dkt_only=[];env_rows=[];shell_source=[];high_edge=[];patient_perf=[]
    completed=set()
    cpdir=OUT/'observed_checkpoints';cpdir.mkdir(exist_ok=True)
    for pth in cpdir.glob('patient_*.csv'):
        m=re.fullmatch(r'patient_(\d{3})',pth.stem)
        if not m:continue
        try:
            prior=pd.read_csv(pth)
            # Checkpoint is accepted only if the corrected isotropic layer was actually produced.
            if (prior.kernel=='GISO_585_RADIAL').any():completed.add(int(m.group(1)))
        except Exception:pass
    pids=sorted(exposure.patient_id.unique().astype(int).tolist())
    for pid in pids:
        if pid in completed:
            log(f'patient {pid}: checkpoint present, skip');continue
        t0=time.time();im,phys,eq,lesion,valid,nfx,rx,dosesrc=load_dose(pid)
        if phys.shape!=shape or eq.shape!=shape:raise RuntimeError(f'patient {pid} dose grid mismatch {phys.shape}')
        omega=W&valid&(~lesion);omf=omega.ravel();env,sd,sh=signed_shell(phys,rx,W,spacing)
        envmask=env&W;env_mm3=float(envmask.sum()*vv);brain_env=float(envmask.sum()/max(int(env.sum()),1));vol=envmask.sum()*vv
        if envmask.any():
            world=np.argwhere(envmask)@wimg.affine[:3,:3].T+wimg.affine[:3,3];ctr=world.mean(axis=0);cov=np.cov(world.T);evals,evecs=np.linalg.eigh(cov);ordr=np.argsort(evals)[::-1];ev=evals[ordr];e1=evecs[:,ordr[0]];elong=float(1-ev[-1]/ev[0]) if ev[0]>0 else np.nan;axisvals=[float(x) for x in e1]
        else:ctr=np.full(3,np.nan);ev=np.full(3,np.nan);elong=np.nan;axisvals=[np.nan]*3
        wmfrac=float(np.sum(envmask&(pwm>=.5))/max(envmask.sum(),1))
        env_rows.append({'patient_id':pid,'envelope_threshold_physical_Gy':.95*rx,'Rx_physical_Gy':rx,'envelope_status':'PRESENT' if env.any() else 'NO_95PCT_RX_VOXELS','envelope_voxels':int(env.sum()),'envelope_in_W05_voxels':int(envmask.sum()),'W05_envelope_fraction':brain_env,'envelope_volume_W05_mm3':env_mm3,'centroid_x_mm':ctr[0],'centroid_y_mm':ctr[1],'centroid_z_mm':ctr[2],'pca_lambda1':ev[0],'pca_lambda2':ev[1],'pca_lambda3':ev[2],'elongation_1_minus_l3_l1':elong,'principal_axis_x':axisvals[0],'principal_axis_y':axisvals[1],'principal_axis_z':axisvals[2],'wm_fraction_in_envelope':wmfrac,'dose_source':dosesrc})
        tregs,full_trk=composite(trk,weight,Wf,omf,omf.size);gregs,full_geo=composite(geo,weight,Wf,omf,omf.size)
        iregs=make_iso(tregs,dkt,roi_ids,Wf,omf,sh_cache=shell_cache,wids=wids,full_ref=full_trk) if False else make_iso(tregs,dkt,roi_ids,Wf,omf,shell_cache,wids,full_trk)
        regmaps={'TRK_585':tregs,'GEO_585_Ve':gregs,'GISO_585_RADIAL':iregs}
        local_exp=exposure[exposure.patient_id==pid].set_index('dkt_region')
        for r,row in local_exp.iterrows():
            r=int(r);key=(pid,r);haslow=key in lowset;hashigh=key in highset
            for kname,kmap in regmaps.items():
                if r not in kmap:continue
                ids,kw,den,ratio=kmap[r];comp,mt,mtr,dbt,dbtr=decompose(ids,kw,eq,tf,sh,omf,vv)
                old=w2map.get(key,np.nan)
                allunit.append({'patient_id':pid,'dkt_region':r,'kernel':kname,'W2_status':'PASS','low_local_1009':haslow,'high_exposure_36':hashigh,'N_W2_reference_EQD2_Gy':old,'N_recomputed_EQD2_Gy':comp['N_EQD2_Gy'],'recomputed_minus_W2_Gy':comp['N_EQD2_Gy']-old,'B_EQD2_Gy':comp['B_tissue_Gy'],'P_EQD2_Gy':comp['P_envelope_distance_Gy'],'C_EQD2_Gy':comp['C_within_tissue_shell_Gy'],'identity_error_Gy':comp['identity_error_Gy'],'kernel_mass':comp['kernel_mass'],'DKT_kernel_mass':comp['DKT_kernel_mass'],'non_DKT_kernel_mass':comp['non_DKT_kernel_mass'],'retained_kernel_mass_before_normalization':den,'mass_ratio':ratio,'L_physical_Gy':float(row.L_physical_Gy),'dose_source':dosesrc})
                if haslow or hashigh:
                    for ti,c in enumerate(cats):
                        if mt[ti]>0:layer_detail.append({'patient_id':pid,'dkt_region':r,'kernel':kname,'subset':'LOW_LOCAL_1009' if haslow else 'HIGH_EXPOSURE_36','component':'TISSUE_B','tissue':c,'distance_shell':'ALL','kernel_mass':float(mt[ti]),'volume_weighted_mean_EQD2_Gy':float(dbt[ti]),'contribution_EQD2_Gy':float(mt[ti]*dbt[ti])})
                    for ti,c in enumerate(cats):
                        for si,sname in enumerate(['SIGNED_LE_0','(0,5]','(5,10]','(10,20]','(20,40]','GT_40']):
                            j=ti*6+si
                            if mtr[j]>0:layer_detail.append({'patient_id':pid,'dkt_region':r,'kernel':kname,'subset':'LOW_LOCAL_1009' if haslow else 'HIGH_EXPOSURE_36','component':'TISSUE_X_ENVELOPE_DISTANCE_P','tissue':c,'distance_shell':sname,'kernel_mass':float(mtr[j]),'volume_weighted_mean_EQD2_Gy':float(dbtr[j]),'contribution_EQD2_Gy':float(mtr[j]*dbtr[j])})
                if kname=='TRK_585':
                    bdk=float(np.sum(mt[:62]*dbt[:62]));covered=float(mt[:62].sum());
                    dkt_only.append({'patient_id':pid,'dkt_region':r,'low_local_1009':haslow,'high_exposure_36':hashigh,'N_TRK_EQD2_Gy':comp['N_EQD2_Gy'],'B_DKT62_partial_EQD2_Gy':bdk,'DKT_kernel_mass':covered,'DKT_mass_uncovered':1-covered,'DKT_only_N_approx_error_Gy':bdk-comp['N_EQD2_Gy']})
        # Persist a complete per-patient checkpoint before moving on.
        ck=pd.DataFrame([x for x in allunit if x['patient_id']==pid]);atomic_csv(cpdir/f'patient_{pid:03d}.csv',ck)
        atomic_csv(cpdir/f'patient_{pid:03d}_layers.csv',pd.DataFrame([x for x in layer_detail if x['patient_id']==pid]))
        atomic_csv(cpdir/f'patient_{pid:03d}_dkt.csv',pd.DataFrame([x for x in dkt_only if x['patient_id']==pid]))
        envrow=env_rows[-1];(cpdir/f'patient_{pid:03d}_envelope.json').write_text(json.dumps(envrow,indent=2),encoding='utf-8')
        perf={'patient_id':pid,'elapsed_seconds':time.time()-t0,'valid_support_voxels':int(omega.sum()),'dose_source':dosesrc,'n_regions_with_W2_pass':len(local_exp),'n_TRK_regions':len(tregs),'n_GEO_regions':len(gregs),'n_GISO_regions':len(iregs)}
        patient_perf.append(perf);(cpdir/f'patient_{pid:03d}_perf.json').write_text(json.dumps(perf,indent=2),encoding='utf-8')
        log(f'patient {pid}: units={len(local_exp)} TRK/GEO/Giso={len(tregs)}/{len(gregs)}/{len(iregs)} elapsed={time.time()-t0:.1f}s')
        del im,phys,eq,lesion,valid,omega,env,sd,sh,tregs,gregs,iregs,regmaps;gc.collect()
    # Resume-aware: per-patient checkpoints are authoritative for all phases.
    cpframes=[pd.read_csv(p) for p in sorted(cpdir.glob('patient_*.csv')) if re.fullmatch(r'patient_(\d{3})',p.stem)]
    if cpframes:allunit=cpframes
    layer_files=sorted(cpdir.glob('patient_*_layers.csv'));dkt_files=sorted(cpdir.glob('patient_*_dkt.csv'))
    layer_detail=[pd.read_csv(p).to_dict('records') for p in layer_files if p.stat().st_size>20]
    dkt_only=[pd.read_csv(p).to_dict('records') for p in dkt_files if p.stat().st_size>20]
    layer_detail=[x for batch in layer_detail for x in batch];dkt_only=[x for batch in dkt_only for x in batch]
    env_rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(cpdir.glob('patient_*_envelope.json'))]
    patient_perf=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(cpdir.glob('patient_*_perf.json'))]
    unit=pd.concat(allunit,ignore_index=True) if allunit else pd.DataFrame()
    atomic_csv(OUT/'01_three_layer_unit_decomposition.csv',unit)
    if layer_detail:atomic_csv(OUT/'02_tissue_and_shell_contributions.csv',pd.DataFrame(layer_detail))
    if dkt_only:atomic_csv(OUT/'03_DKT62_simplified_tool.csv',pd.DataFrame(dkt_only))
    atomic_csv(OUT/'04_patient_envelope_geometry.csv',pd.DataFrame(env_rows))
    atomic_csv(OUT/'05_patient_runtime.csv',pd.DataFrame(patient_perf))
    # Exact historical calibration and patient-equal summaries.
    cal=unit[unit.kernel=='TRK_585'].copy();cal['abs_error']=cal.recomputed_minus_W2_Gy.abs();cal.to_csv(OUT/'TRK_vs_W2_reproduction.csv',index=False)
    sums=[]
    for subset,keys in [('ALL_VALID',set(zip(unit.patient_id.astype(int),unit.dkt_region.astype(int)))),('LOW_LOCAL_1009',lowset),('HIGH_EXPOSURE_36',highset)]:
        for k,g0 in unit.groupby('kernel'):
            gg=g0[[ (int(p),int(r)) in keys for p,r in zip(g0.patient_id,g0.dkt_region) ]]
            if gg.empty:continue
            patient=gg.groupby('patient_id')[['N_recomputed_EQD2_Gy','B_EQD2_Gy','P_EQD2_Gy','C_EQD2_Gy']].mean()
            sums.append({'subset':subset,'kernel':k,'n_cells':len(gg),'n_patients':gg.patient_id.nunique(),'N_patient_equal_mean':patient.N_recomputed_EQD2_Gy.mean(),'B_patient_equal_mean':patient.B_EQD2_Gy.mean(),'P_patient_equal_mean':patient.P_EQD2_Gy.mean(),'C_patient_equal_mean':patient.C_EQD2_Gy.mean(),'mean_identity_error_abs':gg.identity_error_Gy.abs().mean(),'max_identity_error_abs':gg.identity_error_Gy.abs().max()})
    atomic_csv(OUT/'06_patient_equal_summary.csv',pd.DataFrame(sums))
    # A concise execution-level JSON, inputs remain hashed in manifest.
    report={'status':'OBSERVED_DOSE_PRODUCTION_COMPLETE' if unit.patient_id.nunique()==68 else 'OBSERVED_DOSE_PARTIAL','patients':int(unit.patient_id.nunique()) if len(unit) else 0,'unit_kernel_rows':int(len(unit)),'historical_lowdose_units':len(lowset),'historical_high_exposure_units':len(highset),'tissue_categories':cats,'tissue_partition_note':'White-matter lobe categories are deterministic nearest-DKT-parcel extensions of source P_WM>=0.5 and DKT cortical labels; remaining WM/noncortex is OTHER_VALID.','kernel_normalization':'Each regional composite is normalized after the frozen W05∩valid∩nonlesion restriction; edge weights are applied before region aggregation. Kernel voxel weights already represent normalized voxel mass; voxel volume is used once in anatomical Dbar only.','layers':'N=B+P+C; B uses tissue-level kernel mass times full Omega volume-weighted mean EQD2; P is the tissue×signed-envelope-shell level minus B; C is exact residual N-B2.','elapsed_seconds':time.time()-started,'Y_accessed':False,'longitudinal_volumes_or_tags_accessed':False}
    (OUT/'observed_execution_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    log(f'OBSERVED STAGE DONE rows={len(unit)} patients={report["patients"]} elapsed={time.time()-started:.1f}s')

if __name__=='__main__':main()
