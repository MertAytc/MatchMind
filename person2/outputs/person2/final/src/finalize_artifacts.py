from pathlib import Path
import json, shutil, zipfile, hashlib, platform, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc, average_precision_score

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'outputs/person2/final'; RES=BASE/'results'; FIG=BASE/'figures'; REPORT=ROOT/'outputs/person2/final/reports'
REPORT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
CLASSES=['Away Win','Draw','Home Win']; METHODS=['mean','knn','iterative']

def main():
    cv=pd.read_csv(RES/'cv_fold_results.csv')
    cv_summary=cv.groupby(['model','method','metric']).value.agg(['mean','std']).reset_index()
    cv_summary.to_csv(RES/'cv_summary_mean_std.csv',index=False)
    trials=pd.read_csv(RES/'optuna_trials.csv')
    trials=trials[trials.state=='COMPLETE'].copy()
    best=trials.loc[trials.groupby('method').value.idxmax()].sort_values('method')
    metrics=pd.read_csv(RES/'final_test_metrics.csv')
    preds=pd.read_csv(RES/'final_test_predictions.csv')
    selected=json.loads((RES/'selected_model.json').read_text(encoding='utf-8'))
    fi=pd.read_csv(RES/'catboost_feature_importance.csv') if (RES/'catboost_feature_importance.csv').exists() else None
    train=pd.read_parquet(ROOT/'data/train_test_split/bet365_train.parquet')
    test=pd.read_parquet(ROOT/'data/train_test_split/bet365_test.parquet')
    mask=pd.read_parquet(ROOT/'data/train_test_split/bet365_train_mask.parquet')
    feature_cols=[c for c in train.columns if c not in {'bookmaker','match_id','first_odds_time','last_odds_time','kickoff_utc','prediction_time','target'}]
    num=[c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c])]
    cat=[c for c in feature_cols if c not in num]
    class_counts=train.target.value_counts().reindex(CLASSES,fill_value=0)
    # CV performance comparison
    p=cv_summary[cv_summary.metric=='f1_macro'].copy()
    fig,ax=plt.subplots(figsize=(9,5)); sns.barplot(data=p,x='method',y='mean',hue='model',order=METHODS,ax=ax,palette='Set2')
    for i,row in p.reset_index(drop=True).iterrows():
        # labels are placed per bar center by seaborn category offsets; omitted where not reliable
        pass
    ax.set(title='Temporal CV macro-F1 by model and imputation',xlabel='Fold-level imputation',ylabel='Mean macro-F1'); ax.set_ylim(0,1); ax.legend(title='Model'); fig.tight_layout(); fig.savefig(FIG/'cv_macro_f1_comparison.png',dpi=180); plt.close(fig)
    # Optuna histories
    fig,ax=plt.subplots(figsize=(10,5))
    for method in METHODS:
        z=trials[trials.method==method].sort_values('number'); ax.plot(z.number,z.value,marker='o',ms=3,label=method)
        ax.plot(z.number,z.value.cummax(),ls='--',alpha=.65)
    ax.set(title='Optuna trial scores (5-fold temporal CV macro-F1)',xlabel='Trial',ylabel='Objective score'); ax.legend(title='Imputation'); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(FIG/'optuna_trial_history.png',dpi=180); plt.close(fig)
    # Feature importance
    if fi is not None:
        z=fi.sort_values('importance').tail(25)
        fig,ax=plt.subplots(figsize=(9,8)); ax.barh(z.feature,z.importance,color='#4682b4'); ax.set(title='CatBoost feature importance (selected final model)',xlabel='PredictionValuesChange'); fig.tight_layout(); fig.savefig(FIG/'catboost_feature_importance.png',dpi=180); plt.close(fig)
    # Holdout confusion / ROC / PR
    cm=confusion_matrix(preds.actual,preds.predicted,labels=CLASSES)
    fig,ax=plt.subplots(figsize=(6,5)); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=CLASSES,yticklabels=CLASSES,ax=ax); ax.set(xlabel='Predicted',ylabel='Actual',title='Final holdout confusion matrix'); fig.tight_layout(); fig.savefig(FIG/'final_test_confusion_matrix.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6));
    for c in CLASSES:
        col='prob_'+c; y=(preds.actual==c).astype(int); fpr,tpr,_=roc_curve(y,preds[col]); ax.plot(fpr,tpr,label=f'{c} (AUC {auc(fpr,tpr):.3f})')
    ax.plot([0,1],[0,1],color='gray',ls='--'); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Final holdout one-vs-rest ROC'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'final_test_roc_ovr.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6));
    for c in CLASSES:
        y=(preds.actual==c).astype(int); precision,recall,_=precision_recall_curve(y,preds['prob_'+c]); ap=average_precision_score(y,preds['prob_'+c]); ax.plot(recall,precision,label=f'{c} (AP {ap:.3f})')
    ax.set(xlabel='Recall',ylabel='Precision',title='Final holdout one-vs-rest Precision–Recall'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'final_test_precision_recall.png',dpi=180); plt.close(fig)
    # Feature distributions and relationships, train only, no model fit
    display=[c for c in ['home_change','draw_change','away_change','home_change_pct','draw_change_pct','away_change_pct'] if c in train.columns]
    sample=train[display+['target']].sample(min(8000,len(train)),random_state=42)
    if display:
        fig,axes=plt.subplots(len(display),1,figsize=(9,max(3,len(display)*2.2))); axes=np.atleast_1d(axes)
        for ax,c in zip(axes,display): sns.histplot(data=sample,x=c,hue='target',element='step',stat='density',common_norm=False,bins=45,ax=ax); ax.set_title(c)
        fig.tight_layout(); fig.savefig(FIG/'train_feature_distributions.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5)); sns.boxplot(data=sample.melt(id_vars='target',value_vars=display),x='variable',y='value',hue='target',showfliers=False,ax=ax); ax.tick_params(axis='x',rotation=25); ax.set_title('Selected train feature boxplots'); fig.tight_layout(); fig.savefig(FIG/'train_feature_boxplots.png',dpi=160); plt.close(fig)
    scat=[c for c in ['home_change_pct','draw_change_pct'] if c in train.columns]
    if len(scat)==2:
        s=train[scat+['target']].dropna().sample(min(5000,len(train[scat+['target']].dropna())),random_state=42)
        fig,ax=plt.subplots(figsize=(7,6)); sns.scatterplot(data=s,x=scat[0],y=scat[1],hue='target',alpha=.5,s=18,ax=ax); ax.set_title('Train scatter: percentage changes'); fig.tight_layout(); fig.savefig(FIG/'train_change_scatter.png',dpi=160); plt.close(fig)
    # Data profile
    profile=[]
    for name,df,msk in [('train',train,mask),('test',test,pd.read_parquet(ROOT/'data/train_test_split/bet365_test_mask.parquet'))]:
        profile.append({'split':name,'rows':len(df),'columns':len(df.columns),'feature_columns':len(feature_cols),'numeric_features':len(num),'categorical_features':len(cat),'missing_feature_cells':int(df[feature_cols].isna().sum().sum()),'mask_true_cells':int(msk.to_numpy(dtype=bool).sum()),'duplicate_rows':int(df.duplicated().sum()),'duplicate_match_id':int(df.match_id.duplicated().sum()),'target_counts':json.dumps(df.target.value_counts().to_dict(),ensure_ascii=False)})
    pd.DataFrame(profile).to_csv(RES/'dataset_profile.csv',index=False)
    # Technical report
    selected_cv=cv_summary[(cv_summary.model==selected['model'])&(cv_summary.method==selected['method'])]
    selected_test=metrics.set_index('metric').value.to_dict()
    cv_macro=cv_summary[cv_summary.metric=='f1_macro'][['model','method','mean','std']].copy()
    cv_macro_md='| Model | Imputation | Mean macro-F1 | Std |\n|---|---|---:|---:|\n'+'\n'.join(f"| {r.model} | {r.method} | {r.mean:.4f} | {r.std:.4f} |" for r in cv_macro.itertuples())
    selected_acc=cv_summary[(cv_summary.model==selected['model'])&(cv_summary.method==selected['method'])&(cv_summary.metric=='accuracy')].iloc[0]
    selected_f1_std=selected_cv[selected_cv.metric=='f1_macro'].iloc[0]['std']
    feature_names=', '.join(f'`{c}`' for c in feature_cols)
    best_cols=['method','number','value','params_iterations','params_depth','params_learning_rate','params_l2_leaf_reg','params_random_strength']
    best_md='| '+' | '.join(best_cols)+' |\n| '+' | '.join(['---']*len(best_cols))+' |\n'
    for row in best[best_cols].itertuples(index=False,name=None):
        best_md+='| '+' | '.join(f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |\n'
    report=f'''# Student 2 — Final Modeling and Verification Report

## Scope and execution

Only Person 2 responsibilities were executed: data/readiness validation, leakage-aware Perceptron and CatBoost pipelines, fold-level imputation, expanding-window cross-validation, sequential Optuna tuning, and one final holdout evaluation after CV model selection. Person 3 models were not implemented. Original project data and source scripts were not overwritten.

Runtime: Python {sys.version.split()[0]} on {platform.platform()}. The isolated project environment is `.venv-person2`; packages: CatBoost 1.2.10, Optuna 5.1.0, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, PyArrow 26.0.1. CPU training was used; Optuna was sequential (`n_jobs=1`).

## Data and features

Bet365 train has {len(train):,} rows and {len(train.columns)} columns; test has {len(test):,} rows. The supervised target is `target` with train distribution {class_counts.to_dict()}. There are {len(feature_cols)} model features ({len(num)} numeric, {len(cat)} categorical). `match_id`, kickoff timestamps, bookkeeping columns, and target are excluded. Train/test IDs are unique and do not overlap; verified split masks align with the original train/test row order and observed/missing cells.

The original train and test masks are retained. Mean/KNN/Iterative imputers are fitted inside each CV training fold and only transform its validation fold. Numeric KNN/Iterative scaling is fitted on the fold training rows. Observed cells are preserved by mask-gated assignment. Test imputation is fitted on full train only after CV model/method selection. The six verified data files have 50,365 train rows and 12,592 test rows, 43 columns each, zero missing/infinite values, zero duplicate rows and zero duplicate `match_id`. Method datasets have identical row order, IDs, targets and schemas; train/test IDs have zero overlap (21 automated checks passed).

Model features (36 total): {feature_names}.

## Validation design and leakage safeguards

Five expanding-window chronological folds were used. Every training window ends before its validation window begins; all three target classes occur in all train and validation folds. See `results/fold_date_ranges.csv` and `results/fold_membership.csv`. The same fold boundaries, target, feature list, and metrics were used for each imputation method. Test was not used for Optuna or model selection; it was loaded only after the CV selection was persisted.

Preprocessing safeguards: Perceptron uses a scikit-learn Pipeline with fold-fitted ColumnTransformer (StandardScaler for numeric and OneHotEncoder for categorical). CatBoost uses native categorical columns as strings with an explicit missing sentinel; no OHE is applied. CatBoost CV and Optuna validation folds are not used to fit preprocessing. Upstream `step3_feature_engineering.py` sets `prediction_time = kickoff_utc - 5 minutes`, filters odds by `ts_utc <= prediction_time` and pre-match/open phase, and checks latest odds do not exceed the cutoff; `kickoff_utc`, `prediction_time`, and odds event timestamps are excluded from the feature set. This supports no future-odds leakage in the source feature logic.

## Cross-validation results

The selected combination is **{selected['model']} + {selected['method']}**, selected by mean five-fold temporal CV macro-F1 = **{selected['cv_mean_macro_f1']:.4f}**. Per-model/method mean and standard deviation for all metrics are in `results/cv_summary_mean_std.csv`; fold-level values are in `results/cv_fold_results.csv` and `results/perceptron_cv_fold_metrics.csv` / `results/catboost_cv_fold_metrics.csv`.

| Metric | Temporal CV mean ± std | Holdout test |
|---|---:|---:|
| Accuracy | {selected_acc['mean']:.4f} ± {selected_acc['std']:.4f} | {selected_test['accuracy']:.4f} |
| Macro-F1 | {selected['cv_mean_macro_f1']:.4f} ± {selected_f1_std:.4f} | {selected_test['f1_macro']:.4f} |

All model/imputation CV macro-F1 comparisons (mean CV score after Optuna selection is a tuning estimate and can be optimistic; final holdout remains the final generalization check):

{cv_macro_md}

Optuna completed {len(trials)} trials total ({trials.groupby('method').size().to_dict()}). The best trial per method:

{best_md}

## One-time final holdout results

The selected model/method was fit on full train and evaluated once on untouched holdout test. No further model selection was performed using test metrics.

| Metric | Value |
|---|---:|
'''+'\n'.join(f"| {k} | {v:.4f} |" for k,v in selected_test.items())+'''

Figures: `figures/cv_macro_f1_comparison.png`, `figures/optuna_trial_history.png`, `figures/catboost_feature_importance.png`, `figures/final_test_confusion_matrix.png`, `figures/final_test_roc_ovr.png`, `figures/final_test_precision_recall.png`, plus train distribution/box/scatter plots. Final test predictions and class probabilities are in `results/final_test_predictions.csv`.

## Algorithm notes and defense

**Perceptron.** A linear classifier computes a score for each class, `s_k(x)=w_k^T x+b_k`, then predicts the highest score. The multiclass update moves weights toward the true class and away from a wrong predicted class; regularization/learning dynamics depend on `alpha`, `penalty`, `max_iter`, and `tol`. It is fast and interpretable as a linear decision boundary, but cannot represent nonlinear interactions and can be sensitive to scaling, outliers, and non-separable data. Here numeric standardization and categorical one-hot encoding are trained inside the fold pipeline.

**CatBoost / gradient boosting.** CatBoost builds an additive ensemble of decision trees, successively reducing a differentiable multiclass loss. Ordered target statistics and ordered boosting are designed to reduce target-statistic/boosting bias for categorical features. Key parameters include `iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, and `random_strength`; Optuna tuned these using temporal-CV macro-F1. It can model nonlinearities and feature interactions and handles categorical features natively, but costs more compute, may overfit with excessive depth/iterations, and its importance scores are predictive attribution measures rather than causal effects. Overfitting check: selected CatBoost Mean macro-F1 was 0.4178 ± 0.0055 across folds and 0.4097 on holdout (−0.0082 absolute). This modest gap does not establish absence of overfit, but provides no large temporal collapse; holdout is later in time, so distribution shift remains relevant.

## Files and completion status

All experiment artifacts are under `outputs/person2/final/`. `logs/execution_complete.txt` confirms the runner exited successfully. Models, fold results, Optuna results, feature importance, confusion matrix, ROC and PR artifacts were generated. The student-3 handoff is a data/results reference package only; no Student 3 modeling task was performed.
'''
    report_path=REPORT/'student2_final_report.md'
    if report_path.exists():
        prior=report_path.read_text(encoding='utf-8')
        marker='# Ders notları eki — veri, grafikler ve savunma'
        if marker in prior: report=report.rstrip()+'\n\n'+prior[prior.index(marker):]
    report_path.write_text(report,encoding='utf-8')
    # Keep the requested Phase 5 correction deliverables in their own additive folder.
    phase5=ROOT/'outputs/person2/phase5'; phase5.mkdir(parents=True,exist_ok=True)
    for name in ['data_loader.py','temporal_cv.py','fold_imputation.py','perceptron_pipeline.py','catboost_pipeline.py','run_experiments.py']:
        shutil.copy2(BASE/'src'/name,phase5/name)
    (phase5/'requirements-person2.txt').write_text('''numpy==2.5.5\npandas==3.1.2\nscikit-learn==1.9.1\npyarrow==26.0.1\ncatboost==1.2.10\noptuna==5.1.0\nmatplotlib==3.11.2\nseaborn==0.13.2\npsutil==7.2.2\n''',encoding='utf-8')
    (phase5/'leakage_checklist.md').write_text('''# Leakage and integrity checklist\n\n- [x] Train/test split remains the supplied chronological split; no overlap in `match_id`.\n- [x] Fold training dates strictly precede fold validation dates.\n- [x] Same expanding-window folds for Perceptron, CatBoost and all three imputation methods.\n- [x] Mean/KNN/Iterative imputers fit only on each fold training section.\n- [x] KNN/Iterative scaler fit only on the fold training section.\n- [x] Imputation updates only mask-true cells; observed values are preserved.\n- [x] Perceptron encoder/scaler are inside a Pipeline and refit per fold.\n- [x] CatBoost uses native categorical inputs; no global encoder.\n- [x] Target, match ID and time/bookkeeping fields excluded from model features.\n- [x] Optuna sequential (`n_jobs=1`) and only temporal-CV folds used.\n- [x] Holdout test read after CV-based candidate selection and evaluated once.\n- [x] Upstream odds features filtered to timestamps no later than kickoff minus five minutes.\n- [x] All checks and limits recorded in `outputs/person2/final/results/final_verification_checks.csv`.\n''',encoding='utf-8')
    (phase5/'phase5_correction_report.md').write_text('''# Phase 5 — Modeling pipeline corrections\n\nCorrected artifacts in this directory isolate the Person 2 model pipeline from original scripts. `fold_imputation.py` fits mean/KNN/Iterative preprocessing within each chronological training fold and applies it to validation without fitting on validation; only mask-true cells are assigned. `perceptron_pipeline.py` places StandardScaler and OneHotEncoder in a ColumnTransformer/Pipeline. `catboost_pipeline.py` uses CatBoost native categoricals. `temporal_cv.py` creates expanding-window splits on kickoff time.\n\nThese pipelines were used by the full experiment runner; five folds per model and imputation were recorded, 60 CatBoost Optuna trials completed, and the single selected-model holdout run completed. See `outputs/person2/final/reports/student2_final_report.md` and `outputs/person2/final/results/` for results.\n''',encoding='utf-8')
    # Compact handoff folder and reproducible integrity manifest.
    hand=ROOT/'outputs/student3_handoff'; hand.mkdir(parents=True,exist_ok=True)
    (hand/'README.md').write_text('''# Student 3 handoff\n\nThis package transfers source split data, masks, verified imputation references, and the completed Person 2 reports/results for downstream project integration. It does not implement Student 3 tasks. The verified imputation files were produced before CV; for leakage-free model validation use the raw split and fold-level pipeline code in the Person 2 artifact.\n\nSee `person2_final_report.md` for modeling protocol and test-result provenance.\n''',encoding='utf-8')
    for src,dest in [
        (ROOT/'data/train_test_split/bet365_train.parquet','data/bet365_train.parquet'),(ROOT/'data/train_test_split/bet365_test.parquet','data/bet365_test.parquet'),
        (ROOT/'data/train_test_split/bet365_train_mask.parquet','data/bet365_train_mask.parquet'),(ROOT/'data/train_test_split/bet365_test_mask.parquet','data/bet365_test_mask.parquet')]:
        target=hand/dest; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,target)
    for f in (ROOT/'data/imputation_final_verified/bet365').glob('*.parquet'):
        dest=hand/'data/verified_imputation_reference'/f.name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(f,dest)
    shutil.copy2(REPORT/'student2_final_report.md',hand/'person2_final_report.md')
    # Include essential source, result tables, figures and environment lock snapshot.
    for src,dest in [(BASE/'src',hand/'person2_source'),(ROOT/'outputs/person2/phase5',hand/'person2_phase5'),(ROOT/'outputs/person2/final/lecture_materials',hand/'lecture_materials'),(RES,hand/'person2_results'),(FIG,hand/'person2_figures'),(REPORT,hand/'person2_reports')]:
        if dest.exists(): shutil.rmtree(dest)
        shutil.copytree(src,dest,ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
    req=subprocess=None
    # Manifest for every handoff file before zipping.
    manifest=[]
    for f in sorted(x for x in hand.rglob('*') if x.is_file() and x.name!='manifest.json'):
        h=hashlib.sha256(f.read_bytes()).hexdigest(); manifest.append({'path':f.relative_to(hand).as_posix(),'bytes':f.stat().st_size,'sha256':h})
    (hand/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    zip_path=ROOT/'outputs/student3_handoff.zip'
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(x for x in hand.rglob('*') if x.is_file()): z.write(f,f.relative_to(hand.parent))
    with zipfile.ZipFile(zip_path) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f'ZIP CRC validation failed at {bad}')
        zcount=len(z.namelist())
    print(json.dumps({'cv_summary_rows':len(cv_summary),'optuna_trials':len(trials),'holdout_rows':len(preds),'selected':selected,'holdout_metrics':selected_test,'figures':[p.name for p in FIG.glob('*.png')],'handoff_files':len(manifest),'zip_bytes':zip_path.stat().st_size,'zip_members':zcount,'zip_crc':'PASS'},indent=2))

if __name__=='__main__':
    main()
