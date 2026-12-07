from pathlib import Path
import sys,time,json,os
import numpy as np,pandas as pd,psutil,optuna
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.base import clone
from catboost import CatBoostClassifier
from data_loader import load_split,feature_types,TARGET,DATE,ID
from temporal_cv import expanding_window_splits
from fold_imputation import FoldImputer
from perceptron_pipeline import build_perceptron
from catboost_pipeline import build_catboost,categorical_values

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/person2/final'; RES=OUT/'results'; FIG=OUT/'figures'; LOG=OUT/'logs'
for p in (RES,FIG,LOG):p.mkdir(parents=True,exist_ok=True)
CLASSES=['Away Win','Draw','Home Win']; METHODS=['mean','knn','iterative']; SEED=42
MIN_FREE_GIB=2.0
def resource(label):
    v=psutil.virtual_memory(); row={'time':pd.Timestamp.now('UTC').isoformat(),'stage':label,'available_ram_gib':v.available/2**30,'rss_gib':psutil.Process().memory_info().rss/2**30,'cpu_percent':psutil.cpu_percent(interval=0.2)}
    with open(LOG/'resource_log.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
    if row['available_ram_gib']<MIN_FREE_GIB: raise MemoryError(f"Available RAM below {MIN_FREE_GIB} GiB")
    return row
def metrics(y,pred,proba):
    z=label_binarize(y,classes=CLASSES)
    return {'accuracy':accuracy_score(y,pred),'precision_macro':precision_score(y,pred,average='macro',zero_division=0),'recall_macro':recall_score(y,pred,average='macro',zero_division=0),'f1_macro':f1_score(y,pred,average='macro',zero_division=0),'f1_weighted':f1_score(y,pred,average='weighted',zero_division=0),'roc_auc_ovr_macro':roc_auc_score(y,proba,labels=CLASSES,multi_class='ovr',average='macro'),'average_precision_macro':average_precision_score(z,proba,average='macro')}
def main():
    df,mask,features=load_split(); num,cat=feature_types(df,features); folds,fold_info=expanding_window_splits(df[DATE],df[TARGET],5)
    fold_info.to_csv(RES/'fold_date_ranges.csv',index=False)
    # Save reproducible match_id based fold mapping.
    map_rows=[]
    for k,(tr,va) in enumerate(folds,1):
        map_rows.extend({'match_id':df.iloc[i][ID],'fold':k,'role':'train'} for i in tr if i in set(tr))
        map_rows.extend({'match_id':df.iloc[i][ID],'fold':k,'role':'validation'} for i in va)
    pd.DataFrame(map_rows).to_csv(RES/'fold_membership.csv',index=False)
    cvrows=[]; cat_cv_cache={}
    for method in METHODS:
        for fold,(tr,va) in enumerate(folds,1):
            resource(f'{method}-fold{fold}-imputation-start')
            a=df.iloc[tr].reset_index(drop=True); b=df.iloc[va].reset_index(drop=True); ma=mask.iloc[tr].reset_index(drop=True); mb=mask.iloc[va].reset_index(drop=True)
            tic=time.perf_counter(); imp=FoldImputer(method,num,cat,features,random_state=SEED,iterative_max_iter=10); xa,xv=imp.fit_transform_pair(a[features],b[features],ma,mb); imp_sec=time.perf_counter()-tic
            if not np.isfinite(xa[num].to_numpy(float)).all() or not np.isfinite(xv[num].to_numpy(float)).all():raise ValueError('nonfinite post-imputation')
            # Perceptron pipeline preprocessing fits only on the fold training partition.
            resource(f'{method}-fold{fold}-perceptron-start'); model=build_perceptron(num,cat,SEED); tic=time.perf_counter(); model.fit(xa,a[TARGET]); fitsec=time.perf_counter()-tic; pred=model.predict(xv); scores=model.decision_function(xv); ex=np.exp(scores-scores.max(axis=1,keepdims=True)); proba=ex/ex.sum(axis=1,keepdims=True)
            for key,val in metrics(b[TARGET],pred,proba).items():cvrows.append({'model':'perceptron','method':method,'fold':fold,'metric':key,'value':val,'imputation_seconds':imp_sec,'fit_seconds':fitsec})
            # Cache fold-transformed matrices once on disk; avoid rerunning costly KNN/MICE for every model/trial.
            cache_dir=OUT/'cache'/method/f'fold_{fold}'; cache_dir.mkdir(parents=True,exist_ok=True)
            xa.to_parquet(cache_dir/'X_train.parquet',index=False); xv.to_parquet(cache_dir/'X_valid.parquet',index=False)
            a[[TARGET]].to_parquet(cache_dir/'y_train.parquet',index=False); b[[TARGET]].to_parquet(cache_dir/'y_valid.parquet',index=False)
            cat_cv_cache.setdefault(method,[]).append((cache_dir,cat))
            del xa,xv,model,pred,proba
            resource(f'{method}-fold{fold}-complete')
    pd.DataFrame(cvrows).to_csv(RES/'perceptron_cv_fold_metrics.csv',index=False)
    # Optuna sequential, CPU only, identical temporal folds and imputation method.
    trial_rows=[]; best_params={}
    for method,cache in cat_cv_cache.items():
        def objective(trial):
            params={'iterations':trial.suggest_int('iterations',250,500,step=50),'depth':trial.suggest_int('depth',4,7),'learning_rate':trial.suggest_float('learning_rate',0.025,0.12,log=True),'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',1.,8.),'random_strength':trial.suggest_float('random_strength',0.1,1.5)}
            vals=[]
            for fold,(cache_dir,catcols) in enumerate(cache,1):
                resource(f'optuna-{method}-trial{trial.number}-fold{fold}'); xa=pd.read_parquet(cache_dir/'X_train.parquet'); xv=pd.read_parquet(cache_dir/'X_valid.parquet'); ya=pd.read_parquet(cache_dir/'y_train.parquet')[TARGET]; yv=pd.read_parquet(cache_dir/'y_valid.parquet')[TARGET]; model=build_catboost(params,SEED,4); ta=categorical_values(xa,catcols); tv=categorical_values(xv,catcols); model.fit(ta,ya,cat_features=catcols); pred=np.asarray(model.predict(tv)).reshape(-1); vals.append(f1_score(yv,pred,labels=CLASSES,average='macro',zero_division=0)); del model,ta,tv,pred,xa,xv,ya,yv
            return float(np.mean(vals))
        study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED),study_name=f'catboost_{method}')
        study.optimize(objective,n_trials=20,n_jobs=1,show_progress_bar=False)
        best_params[method]={'params':study.best_params,'cv_macro_f1':study.best_value}; tdf=study.trials_dataframe();tdf['method']=method;trial_rows.append(tdf)
    pd.concat(trial_rows,ignore_index=True).to_csv(RES/'optuna_trials.csv',index=False)
    (RES/'best_parameters.json').write_text(json.dumps(best_params,indent=2),encoding='utf-8')
    # Final CV for CatBoost at selected parameters; final test evaluation occurs once per imputation method after choices are frozen.
    # (Test input is opened only below.)
    catrows=[]; firows=[]; final_test=[]
    for method in METHODS:
        bp=best_params[method]['params']
        trdf=df.reset_index(drop=True); trmask=mask.reset_index(drop=True)
        # CV evaluation with frozen hyperparameters on the same folds.
        for fold,(tr,va) in enumerate(folds,1):
            cache_dir=OUT/'cache'/method/f'fold_{fold}'; xa=pd.read_parquet(cache_dir/'X_train.parquet');xv=pd.read_parquet(cache_dir/'X_valid.parquet');aa=df.iloc[tr].reset_index(drop=True);bb=df.iloc[va].reset_index(drop=True)
            model=build_catboost(bp,SEED,4); ta=categorical_values(xa,cat);tv=categorical_values(xv,cat);tic=time.perf_counter();model.fit(ta,aa[TARGET],cat_features=cat);fitsec=time.perf_counter()-tic;pred=np.asarray(model.predict(tv)).reshape(-1);proba=model.predict_proba(tv)
            for key,val in metrics(bb[TARGET],pred,proba).items():catrows.append({'model':'catboost','method':method,'fold':fold,'metric':key,'value':val,'fit_seconds':fitsec})
            if method=='mean':
                firows.extend({'feature':c,'importance':v,'method':method,'fold':fold} for c,v in zip(features,model.get_feature_importance()))
            del model,ta,tv,xa,xv
        if method=='mean': best_cat_params=bp
    pd.DataFrame(catrows).to_csv(RES/'catboost_cv_fold_metrics.csv',index=False)
    # Select method and model by pooled temporal CV macro-F1; only then touch holdout test.
    pmetrics=pd.read_csv(RES/'perceptron_cv_fold_metrics.csv'); cmetrics=pd.DataFrame(catrows)
    pooled=pd.concat([pmetrics,cmetrics],ignore_index=True)
    rank=pooled[pooled.metric=='f1_macro'].groupby(['model','method']).value.mean().sort_values(ascending=False)
    selected_model,selected_method=rank.index[0]
    (RES/'selected_model.json').write_text(json.dumps({'model':selected_model,'method':selected_method,'selection_metric':'mean temporal CV macro-F1','cv_mean_macro_f1':float(rank.iloc[0])},indent=2),encoding='utf-8')
    # One final holdout evaluation for the selected model/imputation only.
    testdf=pd.read_parquet(ROOT/'data/train_test_split/bet365_test.parquet');testmask=pd.read_parquet(ROOT/'data/train_test_split/bet365_test_mask.parquet')
    xtrain,xtest=FoldImputer(selected_method,num,cat,features,random_state=SEED,iterative_max_iter=10).fit_transform_pair(df[features].reset_index(drop=True),testdf[features].reset_index(drop=True),mask.reset_index(drop=True),testmask.reset_index(drop=True))
    if selected_model=='perceptron':
        final_model=build_perceptron(num,cat,SEED); final_model.fit(xtrain,df[TARGET]); pred=final_model.predict(xtest); ds=final_model.decision_function(xtest); ex=np.exp(ds-ds.max(axis=1,keepdims=True)); probs=ex/ex.sum(axis=1,keepdims=True); classes=list(final_model.classes_)
    else:
        final_model=build_catboost(best_params[selected_method]['params'],SEED,4); xa=categorical_values(xtrain,cat);xb=categorical_values(xtest,cat);final_model.fit(xa,df[TARGET],cat_features=cat);pred=np.asarray(final_model.predict(xb)).reshape(-1);probs=final_model.predict_proba(xb);classes=list(final_model.classes_)
        pd.DataFrame({'feature':features,'importance':final_model.get_feature_importance()}).sort_values('importance',ascending=False).to_csv(RES/'catboost_feature_importance.csv',index=False)
    final_test=[{'model':selected_model,'method':selected_method,'metric':k,'value':v} for k,v in metrics(testdf[TARGET],pred,probs).items()]
    pd.DataFrame(final_test).to_csv(RES/'final_test_metrics.csv',index=False)
    pd.DataFrame({'match_id':testdf[ID],'actual':testdf[TARGET],'predicted':pred,**{f'prob_{c}':probs[:,i] for i,c in enumerate(classes)}}).to_csv(RES/'final_test_predictions.csv',index=False)
    pd.DataFrame(confusion_matrix(testdf[TARGET],pred,labels=CLASSES),index=CLASSES,columns=CLASSES).to_csv(RES/'final_test_confusion.csv')
    del final_model,xtrain,xtest
    pd.concat([pd.read_csv(RES/'perceptron_cv_fold_metrics.csv'),pd.read_csv(RES/'catboost_cv_fold_metrics.csv')]).to_csv(RES/'cv_fold_results.csv',index=False)
    (LOG/'execution_complete.txt').write_text('CV and final test runs completed; see CSV and resource log.',encoding='utf-8')
if __name__=='__main__': main()
