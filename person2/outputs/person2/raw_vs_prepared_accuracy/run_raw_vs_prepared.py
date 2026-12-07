from pathlib import Path
import sys, json, time
import numpy as np, pandas as pd, psutil
from sklearn.metrics import accuracy_score, f1_score
ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/'outputs/person2/final/src'
sys.path.insert(0,str(SRC))
from data_loader import load_split, feature_types, TARGET, DATE, ID, TEST_PATH, TEST_MASK_PATH
from temporal_cv import expanding_window_splits
from fold_imputation import FoldImputer
from catboost_pipeline import build_catboost, categorical_values
OUT=ROOT/'outputs/person2/raw_vs_prepared_accuracy'
PARAMS=json.loads((ROOT/'outputs/person2/final/results/best_parameters.json').read_text(encoding='utf-8'))['mean']['params']
CLASSES=['Away Win','Draw','Home Win']
def check(stage):
    mem=psutil.virtual_memory(); row={'stage':stage,'available_ram_gib':round(mem.available/2**30,3),'time':pd.Timestamp.now('UTC').isoformat()}
    with (OUT/'resource_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
    if mem.available/2**30<2: raise MemoryError('Available RAM dropped below 2 GiB')
def prepare_raw(frame,cats):
    x=frame.copy()
    for c in cats: x[c]=x[c].astype(object).where(x[c].notna(),'__MISSING__').astype(str)
    return x
def fit_predict(xtr,ytr,xva,cats,tag):
    check(tag+'-fit-start')
    model=build_catboost(PARAMS,42,4)
    model.fit(prepare_raw(xtr,cats),ytr,cat_features=cats)
    pred=np.asarray(model.predict(prepare_raw(xva,cats))).reshape(-1)
    return model,pred

def main():
    df,mask,features=load_split(); num,cat=feature_types(df,features)
    folds,info=expanding_window_splits(df[DATE],df[TARGET],5)
    info.to_csv(OUT/'fold_date_ranges.csv',index=False)
    rows=[]
    for mode in ['raw_no_statistical_imputation','mean_imputation']:
      for fi,(tr,va) in enumerate(folds,1):
        check(f'{mode}-fold{fi}-start')
        a=df.iloc[tr].reset_index(drop=True); b=df.iloc[va].reset_index(drop=True)
        if mode=='raw_no_statistical_imputation': xa=a[features].copy(); xv=b[features].copy()
        else:
          imp=FoldImputer('mean',num,cat,features,random_state=42)
          xa,xv=imp.fit_transform_pair(a[features],b[features],mask.iloc[tr].reset_index(drop=True),mask.iloc[va].reset_index(drop=True))
        model,pred=fit_predict(xa,a[TARGET],xv,cat,f'{mode}-fold{fi}')
        rows.append({'condition':mode,'fold':fi,'train_rows':len(tr),'validation_rows':len(va),'accuracy':accuracy_score(b[TARGET],pred),'macro_f1':f1_score(b[TARGET],pred,labels=CLASSES,average='macro',zero_division=0)})
        print(rows[-1],flush=True); del model,pred,xa,xv
    cv=pd.DataFrame(rows); cv.to_csv(OUT/'cv_fold_metrics.csv',index=False)
    summary=cv.groupby('condition').agg(accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),macro_f1_std=('macro_f1','std')).reset_index()
    summary.to_csv(OUT/'cv_summary.csv',index=False)
    print('\nCV SUMMARY\n',summary.to_string(index=False),flush=True)
    # Final holdout is kept out of every CV/tuning step and scored once per frozen condition.
    test=pd.read_parquet(TEST_PATH); testmask=pd.read_parquet(TEST_MASK_PATH)
    final=[]
    for mode in ['raw_no_statistical_imputation','mean_imputation']:
      check(mode+'-final-train-start')
      if mode=='raw_no_statistical_imputation': xtr=df[features].copy(); xt=test[features].copy()
      else:
        imp=FoldImputer('mean',num,cat,features,random_state=42)
        xtr,xt=imp.fit_transform_pair(df[features].reset_index(drop=True),test[features].reset_index(drop=True),mask.reset_index(drop=True),testmask.reset_index(drop=True))
      model,pred=fit_predict(xtr,df[TARGET],xt,cat,mode+'-final')
      final.append({'condition':mode,'test_rows':len(test),'accuracy':accuracy_score(test[TARGET],pred),'macro_f1':f1_score(test[TARGET],pred,labels=CLASSES,average='macro',zero_division=0)})
      print('FINAL',final[-1],flush=True); del model,pred,xtr,xt
    pd.DataFrame(final).to_csv(OUT/'final_test_metrics.csv',index=False)
    meta={'model':'CatBoost','parameters':PARAMS,'cv':'5-fold expanding chronological; same folds in both conditions','raw_handling':'No statistical imputation; numeric NaN passed to CatBoost; categorical missing represented by explicit sentinel and cast to string.','prepared_handling':'FoldImputer mean for numeric and most_frequent for categorical, fit only on training rows.','test_used_for_selection':False,'feature_count':len(features),'numeric_feature_count':len(num),'categorical_feature_count':len(cat),'train_rows':len(df),'test_rows':len(test),'features':features}
    (OUT/'experiment_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
if __name__=='__main__': main()

