from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
VER=ROOT/'data/imputation_final_verified/bet365'
SPL=ROOT/'data/train_test_split'
OUT=ROOT/'outputs/person2/final/results'
methods=['mean','knn','iterative']; records=[]; refs={}
for split in ['train','test']:
    for method in methods:
        path=VER/f'{method}_{split}_verified.parquet'
        df=pd.read_parquet(path); refs[(split,method)]=df
        numeric=df.select_dtypes(include=[np.number])
        records.append({'file':str(path.relative_to(ROOT)),'split':split,'method':method,'rows':len(df),'columns':len(df.columns),'missing_cells':int(df.isna().sum().sum()),'infinite_cells':int(np.isinf(numeric.to_numpy(dtype=float)).sum()),'duplicate_rows':int(df.duplicated().sum()),'duplicate_match_id':int(df.match_id.duplicated().sum()),'target_name':'target' if 'target' in df else 'MISSING','target_distribution':json.dumps(df.target.value_counts().to_dict(),ensure_ascii=False) if 'target' in df else '{}','dtypes':json.dumps({c:str(t) for c,t in df.dtypes.items()},ensure_ascii=False)})
pd.DataFrame(records).to_csv(OUT/'verified_dataset_audit.csv',index=False)
checks=[]
for split in ['train','test']:
    ref=refs[(split,'mean')]
    for method in methods[1:]:
        df=refs[(split,method)]
        checks.append({'check':f'{split}:{method}:same row order and ids','passed':ref.match_id.equals(df.match_id),'detail':f'{len(ref)} vs {len(df)} rows'})
        checks.append({'check':f'{split}:{method}:same targets','passed':ref.target.equals(df.target),'detail':'target value equality'})
        checks.append({'check':f'{split}:{method}:same columns/order','passed':list(ref.columns)==list(df.columns),'detail':'column list/order equality'})
rawtr=pd.read_parquet(SPL/'bet365_train.parquet',columns=['match_id','target','kickoff_utc'])
rawte=pd.read_parquet(SPL/'bet365_test.parquet',columns=['match_id','target','kickoff_utc'])
checks += [
 {'check':'train/test match_id disjoint','passed':not rawtr.match_id.isin(rawte.match_id).any(),'detail':f'intersection={len(set(rawtr.match_id)&set(rawte.match_id))}'},
 {'check':'train chronological','passed':rawtr.kickoff_utc.is_monotonic_increasing,'detail':f'{rawtr.kickoff_utc.min()} .. {rawtr.kickoff_utc.max()}'},
 {'check':'test chronological','passed':rawte.kickoff_utc.is_monotonic_increasing,'detail':f'{rawte.kickoff_utc.min()} .. {rawte.kickoff_utc.max()}'},
]
cv=pd.read_csv(OUT/'cv_fold_results.csv')
for model in ['perceptron','catboost']:
 for method in methods:
  folds=sorted(cv[(cv.model==model)&(cv.method==method)&(cv.metric=='f1_macro')].fold.unique())
  checks.append({'check':f'{model}:{method}:five temporal CV folds','passed':folds==[1,2,3,4,5],'detail':str(folds)})
pd.DataFrame(checks).to_csv(OUT/'final_verification_checks.csv',index=False)
if not all(r['passed'] for r in checks):
    raise SystemExit('One or more final verification checks failed; inspect final_verification_checks.csv')
print(f'PASS: {len(records)} verified data files audited; {len(checks)} output checks passed')
print(pd.DataFrame(records)[['split','method','rows','columns','missing_cells','infinite_cells','duplicate_rows','duplicate_match_id']].to_string(index=False))
