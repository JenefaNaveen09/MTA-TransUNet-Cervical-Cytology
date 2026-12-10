#!/usr/bin/env python3
"""Audit archived manuscript CSVs without training, inference or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, recall_score
from statsmodels.stats.multitest import multipletests

BASELINES = ['U-Net (R34)', 'U-Net++ (R34)', 'DeepLabV3+ (R34)', 'MA-Net (R34)', 'SegFormer (MiT-B2)', 'UPerNet (ConvNeXt-T)']
PROPOSED = 'MTA-TransUNet'
MAIN = BASELINES + [PROPOSED]
ALL = MAIN + ['+ scSE attention', '− auxiliary head', '− transformer encoder']
TAGS = ['U_Net__R34', 'U_Net____R34', 'DeepLabV3___R34', 'MA_Net__R34', 'SegFormer__MiT_B2', 'UPerNet__ConvNeXt_T', 'w_o_scSE_attention', 'MTA_TransUNet', 'minus_auxiliary_head', 'minus_transformer_encoder']
EXTRA = [f'{tag}_seed{seed}' for tag in ['w_o_scSE_attention','SegFormer__MiT_B2','U_Net____R34'] for seed in [7,2024]]
TABLES = {'per_image_test_metrics.csv':1040,'per_image_screening_scores.csv':1040,'per_cell_predictions.csv':27590,'multiseed_per_image.csv':936,'multiseed_per_cell.csv':24831,'multiseed_per_seed.csv':9,'mendeley_zeroshot_cells.csv':14235,'mendeley_zeroshot_images.csv':2877}
EXPECTED = {'w_o_scSE_attention':(21,68.5783),'MTA_TransUNet':(24,67.9298),'minus_auxiliary_head':(15,67.5912),'minus_transformer_encoder':(32,66.4077)}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def groups(df, cols, expected, n):
    counts = df.groupby(cols, dropna=False).size()
    require(set(counts.index) == set(expected) and counts.eq(n).all(), f'Unexpected groups for {cols}: {counts}')

def keys(df, cols):
    return set(df[cols].itertuples(index=False, name=None))

def audit(root, derived=None):
    root = Path(root).resolve()
    manifest = pd.read_csv(root/'export_manifest.csv')
    expected = {'tables/'+name for name in TABLES} | {'logs/'+tag+'_history.csv' for tag in TAGS+EXTRA}
    require(len(manifest)==24 and manifest['Relative path'].is_unique and set(manifest['Relative path'])==expected,'Manifest does not contain the expected 24 unique files')
    for _, row in manifest.iterrows():
        p = root/row['Relative path']
        require(p.is_file(), f'Missing {p}')
        require(sha256(p)==row['SHA256'], f'Hash mismatch {p}')
        d = pd.read_csv(p)
        require(d.shape==(int(row['Rows']),int(row['Columns'])), f'Shape mismatch {p}')
    d = {name:pd.read_csv(root/'tables'/name) for name in TABLES}
    for name,n in TABLES.items(): require(len(d[name])==n, f'Unexpected row count: {name}')
    im=d['per_image_test_metrics.csv']; screen=d['per_image_screening_scores.csv']; cell=d['per_cell_predictions.csv']
    msi=d['multiseed_per_image.csv']; msc=d['multiseed_per_cell.csv']; mss=d['multiseed_per_seed.csv']
    ext=d['mendeley_zeroshot_cells.csv']; exti=d['mendeley_zeroshot_images.csv']
    groups(im,['model'],ALL,104); groups(screen,['model'],ALL,104); groups(cell,['model'],ALL,2759)
    require(im.image.nunique()==104 and not im.duplicated(['model','image']).any(), 'Internal image keys not unique/complete')
    require(not screen.duplicated(['model','image']).any() and keys(im,['model','image'])==keys(screen,['model','image'])==keys(cell,['model','image']), 'Internal image keys disagree')
    seedgroups=[(m,s) for m in [PROPOSED,'SegFormer (MiT-B2)','U-Net++ (R34)'] for s in [7,42,2024]]
    groups(msi,['model','seed'],seedgroups,104); groups(msc,['model','seed'],seedgroups,2759); groups(mss,['model','seed'],seedgroups,1)
    require(not msi.duplicated(['model','seed','image']).any() and keys(msi,['model','seed','image'])==keys(msc,['model','seed','image']), 'Seed image keys disagree')
    enames=['MTA-TransUNet (proposed)','SegFormer','U-Net++']
    groups(ext,['model'],enames,4745); groups(exti,['model'],enames,959)
    require(exti.image.nunique()==959 and not exti.duplicated(['model','image']).any() and keys(exti,['model','image'])==keys(ext,['model','image']), 'External image keys disagree')
    # Verify history maxima and reproduce the checkpoint improvement rule.
    hs=[]
    for tag in TAGS+EXTRA:
        h=pd.read_csv(root/'logs'/f'{tag}_history.csv').sort_values('epoch')
        require(h.epoch.tolist()==list(range(1,len(h)+1)) and len(h)<=40, f'Invalid epochs: {tag}')
        require(np.allclose(h.val_dice, h[['val_dice_normal','val_dice_abnormal']].mean(axis=1),rtol=0,atol=1e-12), f'Invalid foreground mean: {tag}')
        best=h.loc[h.val_dice.idxmax()]; selected=-1.; ep=None
        for row in h.itertuples():
            if row.val_dice>selected+1e-4: selected=row.val_dice; ep=int(row.epoch)
        if tag in EXPECTED:
            e,v=EXPECTED[tag]; require(int(best.epoch)==e and abs(100*best.val_dice-v)<=0.00011 and ep==e, f'Architecture history mismatch: {tag}')
        hs.append({'history':tag+'_history.csv','epochs':len(h),'best_epoch':int(best.epoch),'best_val_mdice_pct':100*best.val_dice,'reconstructed_selected_epoch':ep,'reconstructed_selected_mdice_pct':100*selected})
    histories=pd.DataFrame(hs)
    supplied=pd.read_csv(root/'training_history_summary.csv')
    compare=histories.merge(supplied,left_on='history',right_on='History file',validate='one_to_one')
    require(len(compare)==16 and np.allclose(compare.best_val_mdice_pct,compare['Best validation mDice (%)'],rtol=0,atol=0.00011) and (compare.best_epoch==compare['Best epoch']).all(),'History summary disagrees with logs')
    # Recalculate key manuscript metrics and paired tests from the archived predictions.
    internal=im.groupby('model').mDice.agg(['mean','std'])*100
    internal.columns=['mDice_mean_pct','mDice_sd_pct']
    internal['cell_auc']=[roc_auc_score(cell.loc[cell.model==m,'true'].eq('abnormal'),cell.loc[cell.model==m,'p_abn']) for m in internal.index]
    external=[]
    for m,g in ext.groupby('model'):
        h=exti[exti.model==m]
        external.append({'model':m,'cell_auc':roc_auc_score(g.y,g.p_abn),'balanced_accuracy_pct':100*balanced_accuracy_score(g.y,g.pred),'sensitivity_pct':100*recall_score(g.y,g.pred),'image_auc':roc_auc_score(h.label,h.score)})
    external=pd.DataFrame(external).set_index('model')
    pivot=im[im.model.isin(MAIN)].pivot(index='image',columns='model',values='mDice').loc[:,MAIN]
    require(pivot.shape==(104,7) and pivot.notna().all().all(),'Invalid paired test matrix')
    f=friedmanchisquare(*(pivot[m] for m in MAIN)); ranks=pivot.rank(axis=1,ascending=False,method='average').mean().sort_values()
    cd=studentized_range.ppf(.95,7,np.inf)/np.sqrt(2)*np.sqrt(7*8/(6*104))
    rng=np.random.default_rng(42); paired=[]
    for m in BASELINES:
        delta=100*(pivot[PROPOSED].to_numpy()-pivot[m].to_numpy()); n=len(delta)
        ci=np.percentile(delta[rng.integers(0,n,size=(2000,n))].mean(axis=1),[2.5,97.5]); nz=delta[delta!=0]; r=rankdata(abs(nz))
        paired.append({'baseline':m,'mean_delta_pp':delta.mean(),'ci_low_pp':ci[0],'ci_high_pp':ci[1],'wins':int((delta>0).sum()),'ties':int((delta==0).sum()),'losses':int((delta<0).sum()),'rank_biserial':float(np.sum(r*np.sign(nz))/r.sum()),'p_raw':wilcoxon(delta,alternative='two-sided',zero_method='wilcox',method='auto').pvalue})
    paired=pd.DataFrame(paired); paired['p_holm']=multipletests(paired.p_raw,method='holm')[1]
    summary={'manifest_files_verified':24,'training_histories_verified':16,'evaluation_records':sum(TABLES.values()),'friedman_chi_squared':float(f.statistic),'friedman_p':float(f.pvalue),'nemenyi_critical_difference':float(cd),'note':'CSV-based audit only; raw data, checkpoint binaries, timing and full pipeline execution are not verified.'}
    if derived:
        derived=Path(derived); derived.mkdir(parents=True,exist_ok=True)
        internal.to_csv(derived/'internal_metrics.csv'); external.to_csv(derived/'external_metrics.csv'); histories.to_csv(derived/'history_audit.csv',index=False); paired.to_csv(derived/'paired_wilcoxon.csv',index=False); ranks.rename('average_rank').to_csv(derived/'friedman_ranks.csv'); (derived/'verification_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2)); print('\nInternal metrics:\n',internal.round(4).to_string()); print('\nExternal metrics:\n',external.round(4).to_string()); print('\nAverage ranks:\n',ranks.round(4).to_string()); print('\nPaired tests:\n',paired.to_string(index=False)); return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--derived',type=Path,help='Optional directory for recalculated summaries (original CSVs unchanged)'); a=p.parse_args(); audit(a.repo,a.derived)
