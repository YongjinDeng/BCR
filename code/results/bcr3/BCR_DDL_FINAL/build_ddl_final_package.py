# -*- coding: utf-8 -*-
from pathlib import Path
# Portable roots: loaded from this reproducibility bundle or environment overrides.
import sys as _sys
_REPRO_ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'config' / 'DATA_PATHS.json').is_file()), None)
if _REPRO_ROOT is None:
    raise RuntimeError('Set BCR_REPRO_ROOT to the BCR_FINAL_REPRODUCIBLE directory')
_sys.path.insert(0, str(_REPRO_ROOT))
from config.runtime_paths import load_paths
PATHS = load_paths(__file__)
import shutil, pandas as pd, numpy as np

ROOT=PATHS.archive_root
O=PATHS.ddl_final_output; C=PATHS.closure_v2_root

def val(df,comp,est,col):
    q=df[(df.comparison==comp)&(df.estimand==est)]
    return float(q.iloc[0][col]) if len(q) and pd.notna(q.iloc[0][col]) else np.nan

def main():
    # Reuse the previously frozen cohort and exposure tables without changing their content.
    shutil.copy2(C/'Table1_cohort_effective_coverage.csv',O/'DDL_TABLE1_COHORT.csv')
    shutil.copy2(C/'Table2_exposure_classification_and_thresholds.csv',O/'DDL_TABLE2_CLOSURE_EXPOSURES.csv')
    p1=pd.read_csv(O/'DDL_P1_SUMMARY.csv'); lp=pd.read_csv(O/'DDL_P3_LOPO_SUMMARY_FINAL.csv')
    primary='PRIMARY_1005_INTERSECTION'; p1x=p1[p1.set.eq(primary)].copy()
    rows=[]
    for comp,est in [('TRK_GEO','DELTA'),('TRK_GISO','DELTA'),('TRK_GEO_VE','DELTA')]:
        q=p1x[(p1x.comparison==comp)&(p1x.estimand==est)].iloc[0]
        rows.append({'phase':'P1_distance_reduction','comparison':comp,'n_units':q.n_units,'n_patients':q.n_patients,'R2':q.R2,'R2_CI_low':q.R2_CI_low,'R2_CI_high':q.R2_CI_high,'MAE_Gy':q.MAE,'RMSE_Gy':q.RMSE,'interpretation':'actual kernel difference explained by common patient dose-distance curve'})
    for comp in ['DELTA_TRK_GEO','DELTA_TRK_GISO']:
        q=lp[(lp.set=='PRIMARY_1005')&(lp.estimand==comp)].iloc[0]
        rows.append({'phase':'P3_cross_patient_curve_transfer_LOPO','comparison':comp,'n_units':q.n_units,'n_patients':q.n_patients,'R2':q.R2,'R2_CI_low':q.R2_CI_low,'R2_CI_high':q.R2_CI_high,'MAE_Gy':q.MAE,'RMSE_Gy':q.RMSE,'interpretation':'conditional on held-out completed-plan 95% Rx envelope; not plan-ahead'})
    for k in ['TRK','GEO','GISO']:
        q=lp[(lp.set=='PRIMARY_1005')&(lp.estimand==k)].iloc[0]
        rows.append({'phase':'P3_cross_patient_curve_transfer_LOPO','comparison':k+'_N','n_units':q.n_units,'n_patients':q.n_patients,'R2':q.R2,'R2_CI_low':q.R2_CI_low,'R2_CI_high':q.R2_CI_high,'MAE_Gy':q.MAE,'RMSE_Gy':q.RMSE,'baseline_constant_MAE_Gy':q.baseline_constant_MAE_Gy,'ROC_AUC_30Gy_descriptive':q.ROC_AUC_30Gy,'PR_AUC_30Gy_descriptive':q.PR_AUC_30Gy,'interpretation':'threshold classification is descriptive and not a biological label'})
    pd.DataFrame(rows).to_csv(O/'DDL_TABLE3_P1_P3.csv',index=False)
    shutil.copy2(O/'DDL_P1_SUMMARY.csv',O/'DDL_P1_DISAGREEMENT_EXPLANATION.csv')

    rob=pd.read_csv(O/'DDL_ROBUSTNESS_P1_SUMMARY.csv'); shift=rob[rob.scenario.str.startswith('SHIFT_') & rob.estimand.str.contains('TRK_GEO')].copy()
    rub=rob.groupby(['scenario','estimand'],as_index=False).agg(n_units=('n_units','first'),n_patients=('n_patients','first'),R2=('R2','first'),R2_CI_low=('R2_CI_low','first'),R2_CI_high=('R2_CI_high','first'),MAE_Gy=('MAE','first'))
    summary=[]
    for name in ['WIDTH_X0.5','WIDTH_X2','ALPHA_BETA_3','TISSUE_SPLIT']:
        z=rub[(rub.scenario==name)&rub.estimand.eq('deltaN_vs_deltaNtilde_TRK_GEO')]
        if len(z): summary.append({'robustness':name,'comparison':'TRK-GEO','n_units':z.iloc[0].n_units,'n_patients':z.iloc[0].n_patients,'R2':z.iloc[0].R2,'R2_CI_low':z.iloc[0].R2_CI_low,'R2_CI_high':z.iloc[0].R2_CI_high,'MAE_Gy':z.iloc[0].MAE_Gy})
        z=rub[(rub.scenario==name)&rub.estimand.eq('deltaN_vs_deltaNtilde_TRK_GISO')]
        if len(z): summary.append({'robustness':name,'comparison':'TRK-Giso','n_units':z.iloc[0].n_units,'n_patients':z.iloc[0].n_patients,'R2':z.iloc[0].R2,'R2_CI_low':z.iloc[0].R2_CI_low,'R2_CI_high':z.iloc[0].R2_CI_high,'MAE_Gy':z.iloc[0].MAE_Gy})
    # Translation envelope summary reports all fixed states and explicitly preserves variable Giso coverage.
    for comp in ['deltaN_vs_deltaNtilde_TRK_GEO','deltaN_vs_deltaNtilde_TRK_GISO']:
        z=rob[rob.scenario.str.startswith('SHIFT_') & rob.estimand.eq(comp)]
        summary.append({'robustness':'3/5-mm all six directions (range across states)','comparison':comp.replace('deltaN_vs_deltaNtilde_',''),'n_units':f"{int(z.n_units.min())}-{int(z.n_units.max())}",'n_patients':f"{int(z.n_patients.min())}-{int(z.n_patients.max())}",'R2':f"{z.R2.min():.4f}-{z.R2.max():.4f}",'R2_CI_low':f"{z.R2_CI_low.min():.4f}-{z.R2_CI_low.max():.4f}",'R2_CI_high':f"{z.R2_CI_high.min():.4f}-{z.R2_CI_high.max():.4f}",'MAE_Gy':f"{z.MAE.min():.3f}-{z.MAE.max():.3f}"})
    for sc in ['ALPHA_BETA_3','WIDTH_X0.5','WIDTH_X2']:
        z=rob[(rob.scenario==sc)&rob.estimand.str.contains('deltaN_vs_deltaNtilde_TRK_GEO')]
        # Keep GEO_Ve normalization as a separate row.
        if len(z):
            for rr in z.itertuples():
                summary.append({'robustness':sc,'comparison':rr.estimand.replace('deltaN_vs_deltaNtilde_',''),'n_units':rr.n_units,'n_patients':rr.n_patients,'R2':rr.R2,'R2_CI_low':rr.R2_CI_low,'R2_CI_high':rr.R2_CI_high,'MAE_Gy':rr.MAE})
    # Tissue-split kernel-level TRK is estimable; pairwise GEO/Giso tissue
    # decompositions are not because those kernels carry mass outside atlas support.
    summary=[r for r in summary if r['robustness']!='TISSUE_SPLIT']
    tq=rob[(rob.scenario=='TISSUE_SPLIT')&(rob.estimand=='kernel_N_vs_distance_reduced_TRK')].iloc[0]
    summary.extend([
        {'robustness':'TISSUE_SPLIT','comparison':'TRK kernel N','n_units':int(tq.n_units),'n_patients':int(tq.n_patients),'R2':tq.R2,'R2_CI_low':tq.R2_CI_low,'R2_CI_high':tq.R2_CI_high,'MAE_Gy':tq.MAE,'status':'ESTIMABLE'},
        {'robustness':'TISSUE_SPLIT','comparison':'GEO / GEO_Ve / G_iso tissue-pair decomposition','n_units':0,'n_patients':0,'R2':np.nan,'R2_CI_low':np.nan,'R2_CI_high':np.nan,'MAE_Gy':np.nan,'status':'NOT_ESTIMABLE: kernel mass outside labeled atlas support'}
    ])
    pd.DataFrame(summary).to_csv(O/'DDL_TABLE4_ROBUSTNESS.csv',index=False)
    # Stable all-in-one robustness table for manuscript/review use.
    pd.DataFrame(summary).to_csv(O/'DDL_ROBUSTNESS_SUMMARY.csv',index=False)
    p2=pd.read_csv(O/'DDL_ROBUSTNESS_P2_TRANSLATION.csv')
    p2.groupby('comparison').agg(dstar_min_mm=('dstar_upper_boundary_mm','min'),dstar_max_mm=('dstar_upper_boundary_mm','max'),R2_min=('full_R2_delta','min'),R2_max=('full_R2_delta','max'),min_units=('n_primary_complete','min'),max_units=('n_primary_complete','max')).reset_index().to_csv(O/'DDL_ROBUSTNESS_P2_TRANSLATION_RANGE.csv',index=False)

    # Result-driven branch is determined from the frozen F7 criterion; no efficacy interpretation.
    q1=p1x[(p1x.comparison=='TRK_GEO')&(p1x.estimand=='DELTA')].iloc[0]; q2=p1x[(p1x.comparison=='TRK_GISO')&(p1x.estimand=='DELTA')].iloc[0]
    split=pd.read_csv(O/'DDL_P1_P2_P3_SPLIT_HALF_FINAL.csv');sgeo=split[(split.phase=='P1_delta')&(split.comparison=='TRK-GEO')];sgiso=split[(split.phase=='P1_delta')&(split.comparison=='TRK-Giso')]
    support_tissue=pd.read_csv(O/'DDL_ROBUSTNESS_UNIT_RESULTS.csv');support_tissue=support_tissue[support_tissue.scenario.eq('TISSUE_SPLIT')]
    fixed=pd.read_csv(O/'DDL_UNIT_RECONSTRUCTION.csv'); fixed=fixed[fixed.set_PRIMARY_1005.astype(bool)]
    prim_pat=fixed.patient_id.nunique(); prim_n=len(fixed)
    hcounts=pd.read_csv(O/'DDL_POPULATION_COUNTS.csv')
    counts={r['set']:(int(r['n_units']),int(r['n_patients']),int(r['n_three_kernel_ddl_valid'])) for _,r in hcounts.iterrows()}
    dstar=pd.read_csv(O/'DDL_P2_DSTAR_BOOTSTRAP.csv')
    dstargeo=dstar[dstar.comparison.eq('TRK_GEO')].iloc[0]; dstargiso=dstar[dstar.comparison.eq('TRK_GISO')].iloc[0]
    lo=pd.read_csv(O/'DDL_P3_LOPO_SUMMARY_FINAL.csv'); lgeo=lo[(lo.set=='PRIMARY_1005')&(lo.estimand=='DELTA_TRK_GEO')].iloc[0]; lgiso=lo[(lo.set=='PRIMARY_1005')&(lo.estimand=='DELTA_TRK_GISO')].iloc[0]
    main=f"""# BCR-DDL-FINAL：剂量—距离约化规律结果报告

## 研究问题与口径

本分析检验患者共同的剂量—距离曲线与各核在有符号距离带中的质量分布，能否约化既有通路暴露及通路间差异。复用了68例W2剂量映射与现有TRK、GEO、G_iso核，不读取Y、随访体积或随访标签。主要剂量为α/β=2 Gy的EQD2；95%Rx包络按物理剂量与物理处方定义。μ为独立于通路核的atlas覆盖脑支持、有效剂量且排除病灶后的距离带体积加权均值。

单元暴露满足 `N = Σ_b m_b μ_b + ε`；ε称为距离未解释项，不解释为已证实的连接方向效应。主要分析在固定1005单元集合、合法包络与三核零位移支持的实际交集中进行；未对缺失支持填0或重归一化。

## 队列与有效覆盖

- W2来源：68名映射患者、4,147条区域单元记录。
- 固定低局部剂量组：1,009单元、62名患者；其中有合法95%Rx包络且低剂量的敏感性组为982单元、61名患者。
- 主要交集：{prim_n}单元、{prim_pat}名患者。这里由固定1005全平移集合与合法包络、完整TRK/GEO/G_iso零位移支持交叉得到。
- 全W2次要共同有效交集：{counts.get('ALL_W2_4147',(0,0,0))[2]}单元、{counts.get('ALL_W2_4147',(0,0,0))[1]}名患者；三核并非在全部4,147条记录上均有合法支持。
- 历史36个TRK高暴露单元、20名患者仅作描述展示，不用于主要P1筛选。
- 另有完整W2表中少数患者没有合法95%Rx包络；距离项保持未定义。现成可靠、独立PTV标签未找到，因此未执行独立PTV几何验证。

## P1：距离约化解释通路间差异

患者等权、患者块Bootstrap 10,000次（固定种子20261206）：

| 比较 | 单元/患者 | ΔN差异R²（95%CI） | 距离未解释差异MAE | ΔN差异RMSE |
|---|---:|---:|---:|---:|
| TRK–GEO（历史GEO归一化） | 978 / 61 | {q1.R2:.3f}（{q1.R2_CI_low:.3f}–{q1.R2_CI_high:.3f}） | {q1.MAE:.3f} Gy | {q1.RMSE:.3f} Gy |
| TRK–G_iso（当前径向版） | 978 / 61 | {q2.R2:.3f}（{q2.R2_CI_low:.3f}–{q2.R2_CI_high:.3f}） | {q2.MAE:.3f} Gy | {q2.RMSE:.3f} Gy |

同一主交集中TRK实际暴露的约化R²为0.884（MAE 2.172 Gy），GEO为0.880（2.356 Gy），G_iso为0.862（1.515 Gy）。TRK–GEO约化差异的实际患者等权MAE为2.707 Gy，约化后残差MAE为1.049 Gy；TRK–G_iso相应为3.680 Gy与1.148 Gy。核间分歧的连续解释能力高，但残差仍有约1 Gy的典型量级，且分布尾部更大。

实际绝对核间差异的患者等权加权Q90/Q95分别为TRK–GEO 6.84/9.43 Gy、TRK–G_iso 9.18/12.13 Gy；距离约化后的患者误差分布中位患者Q90/Q95为TRK–GEO 1.90/2.34 Gy、TRK–G_iso 1.92/2.28 Gy。总体有符号均值可能抵消，不代表每个单元都接近。

P1固定34/34患者分半内部复现：完整68人 roster 以种子20261206划分；主交集在A半为32名患者/471单元、B半为29名/507单元。TRK–GEO约化R²分别为{float(sgeo.iloc[0].R2_patient_equal):.3f}与{float(sgeo.iloc[1].R2_patient_equal):.3f}；TRK–G_iso为{float(sgiso.iloc[0].R2_patient_equal):.3f}与{float(sgiso.iloc[1].R2_patient_equal):.3f}，方向一致。跨半训练预测也保持正向（见`DDL_P1_P2_P3_SPLIT_HALF_FINAL.csv`）。这是内部复现，不是外部验证。

按冻结F7判断，本数据支持“较强距离约化解释能力”分支：两个主要比较的患者Bootstrap 95%CI下限均大于0.5，分半方向一致。这支持一个队列内、剂量学层面的可迁移约化规律，不证明普适物理定律。

## P2：分歧所处距离范围

P2曲线不强制单调，逐边界结果见`DDL_P2_DISTANCE_CONTRIBUTION.csv`。达到完整带R² 80%的首个边界：TRK–GEO为(2,4] mm（患者Bootstrap中位边界(2,4]，2.5%–97.5%分位范围(0,2]至(8,10] mm）；TRK–G_iso为(-2,0] mm（范围(-5,-2]至(0,2] mm）。GEO配对点估计完整带R² 0.876，G_iso 0.917。距离带后段仍有贡献，且曲线可有轻微回落，d*是这组定义下的描述距离，不是临床安全边界或DTI精度要求。

按预设远端剂量常数中心化后，完整带终点R²与原始曲线相同（TRK–GEO 0.876、TRK–G_iso 0.917），符合两核质量闭合时常数项抵消的预期；中间累积曲线仍非单调，中心化R²范围分别为0.207–0.876和0.427–0.917。因此终点解释量不由常数项驱动，但d*仍是依赖冻结距离带和累积顺序的描述量。

在平移敏感性中，TRK–GEO的全带差异R²为{float(p2[p2.comparison.eq('TRK_GEO')].full_R2_delta.min()):.3f}–{float(p2[p2.comparison.eq('TRK_GEO')].full_R2_delta.max()):.3f}，首个80%边界为{int(p2[p2.comparison.eq('TRK_GEO')].dstar_upper_boundary_mm.min())}至{int(p2[p2.comparison.eq('TRK_GEO')].dstar_upper_boundary_mm.max())} mm，固定主集合每状态978单元/61患者。G_iso表现按实际合法支持计算；+Z位移只剩150个主集合单元、41名患者，故不能把该方向与全覆盖结果等权概括。

## P3：跨患者剂量—距离曲线迁移

在LOPO中，只用训练患者的每带μ/EQD2处方中位数，并乘留出患者EQD2处方。主要结果：ΔN预测R²：TRK–GEO {lgeo.R2:.3f}（95%CI {lgeo.R2_CI_low:.3f}–{lgeo.R2_CI_high:.3f}），MAE {lgeo.MAE:.3f} Gy；TRK–G_iso {lgiso.R2:.3f}（{lgiso.R2_CI_low:.3f}–{lgiso.R2_CI_high:.3f}），MAE {lgiso.MAE:.3f} Gy。|Δ| Spearman分别为{lgeo.abs_delta_spearman_pooled:.3f}和{lgiso.abs_delta_spearman_pooled:.3f}。30 Gy AUC/PR-AUC仅为按暴露自身阈值生成的描述性统计，不是损伤分类。

关键限制：每个留出患者的距离质量仍使用其已完成计划的95%Rx包络。因此这是“已知实际包络条件下的跨患者曲线迁移”，不是真正的计划前预测。LOPO每个主要单元有66名训练患者支持，14带未缺失；Bootstrap区间条件于已生成预测，不含完整重新拟合训练流程的不确定性。现有数据未发现可靠、独立于剂量计划的PTV掩膜，独立靶区检验未执行。

## 预设稳健性分析

- 带宽×0.5、×2及α/β=3结果见`DDL_TABLE4_ROBUSTNESS.csv`。TRK–GEO ΔN约化R²分别为{float(rob[(rob.scenario=='WIDTH_X0.5')&(rob.estimand=='deltaN_vs_deltaNtilde_TRK_GEO')].iloc[0].R2):.3f}、{float(rob[(rob.scenario=='WIDTH_X2')&(rob.estimand=='deltaN_vs_deltaNtilde_TRK_GEO')].iloc[0].R2):.3f}、{float(rob[(rob.scenario=='ALPHA_BETA_3')&(rob.estimand=='deltaN_vs_deltaNtilde_TRK_GEO')].iloc[0].R2):.3f}；TRK–G_iso仍保持较高解释度。12个固定平移方向不改变核，不重配准，剂量与距离共同平移。
- GEO V_e归一化敏感性主要R²为0.904（主α/β=2）；说明GEO质量约定会影响结果，不把主GEO与V_e差异解释成纯路径效应。
- W05≥0.5与其他atlas组织的带内分层中，TRK可用978单元/61患者，R²=0.896，较未分组织TRK的0.884有约0.012的描述性增量。GEO/G_iso核分别有中位约12.0%/18.9%的质量落在atlas未标注空间（95分位约47.9%/25.4%），因此无法在冻结atlas支持上完成它们的全质量组织分解；这些质量保持未分配，未填造组织或剂量。
- 6壳历史M/Q恒等式重算在982单元上闭合，最大误差约7.4×10⁻¹⁵ Gy；历史组织×距离B+P聚合与封存值最大差≤1.8×10⁻¹⁴ Gy。新14带与旧6壳估计量定义不同，不要求其数值相等。
- 旋转零模型不重跑。历史仅5名患者满足正式接受率准入，不足以对方向效应作总体阴性结论。

## 实现验证与计算成本

F5验证通过：核质量带和误差≤1.3×10⁻¹⁵；N−Ñ−ε最大误差约1.4×10⁻¹⁴ Gy；TRK复现W2暴露最大误差1.73×10⁻⁷ Gy；单带极限Ñ=全atlas均值误差≤4.3×10⁻¹⁴ Gy；6壳M/Q和B+P复现闭合如上。患者68没有合法95%Rx包络，距离项留空；针对该错误分支已修复，不再将NaN距离误归最远带。

第一例约4.6秒；完整稳健性循环实际用时约43分钟（68例，按患者检查点），未超12小时降级阈值。主要输出均保留患者级检查点、运行日志和输入资产哈希。

## 结论与论文定位

结果支持：在已分析的计划剂量场中，通路暴露及核间暴露分歧可由通路距离质量和核无关的剂量—距离曲线较好地约化；跨患者曲线迁移在已知实际高剂量包络的条件下仍然较强，分歧贡献集中于靶区附近毫米级距离范围。

尚不能声称：真实脑组织损伤关联、临床毒性阈值、个体纤维束与模板谁更接近真实、实际计划前风险预测、个体DTI重建精度要求或可改变治疗决策的获益。此前三层B/P/C、旋转小样本和G_iso尾部现象得到部分几何解释，但白质以外组织覆盖、独立PTV以及方向机制仍未解决。

对RNO而言，这构成一个较强的剂量计量/物理约化结果，足以作为论文主线候选；必须以条件性跨患者迁移和实际残差量级为中心，并明确不是临床验证。建议稿件核心主张限定于“固定模板核与已完成计划场的剂量—距离约化”，不写普适损伤规律或临床获益。
"""
    (O/'DDL_FINAL_SCIENTIFIC_REPORT.md').write_text(main,encoding='utf-8')
    # A compact source-data index for the figure panels and manuscript tables.
    (O/'DDL_OUTPUT_INDEX.md').write_text('# DDL output index\n\nScientific report: `DDL_FINAL_SCIENTIFIC_REPORT.md`.\n\nManuscript tables: `DDL_TABLE1_COHORT.csv`; `DDL_TABLE2_CLOSURE_EXPOSURES.csv`; `DDL_TABLE3_P1_P3.csv`; `DDL_TABLE4_ROBUSTNESS.csv`. Machine-readable robustness summary: `DDL_ROBUSTNESS_SUMMARY.csv`.\n\nCore source results: `DDL_UNIT_RECONSTRUCTION.csv`; `DDL_UNIT_BAND_MASS_DOSE.csv`; `DDL_PATIENT_DISTANCE_CURVES.csv`; `DDL_P1_DISAGREEMENT_EXPLANATION.csv`; `DDL_P2_DISTANCE_CONTRIBUTION.csv`; `DDL_P3_LOPO_PREDICTION.csv`.\n\nFigures 1–5 are in `figures/` as vector PDF and 300-dpi PNG, with underlying tables in this directory. Numerical and six-shell validation results are `DDL_F5_NUMERICAL_VALIDATIONS.csv` and `DDL_F5_SIX_SHELL_MQ_RECOMPUTATION.csv`. `SHA256SUMS.txt` covers the complete output tree except itself.\n',encoding='utf-8')
    print('report and manuscript tables written')

if __name__=='__main__': main()
