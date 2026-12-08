
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.metrics import *
import torch
from pytorch_tabnet.tab_model import TabNetClassifier

NUM = ["home_last","home_mean","home_std","home_min","home_max",
"draw_last","draw_mean","draw_std","draw_min","draw_max",
"away_last","away_mean","away_std","away_min","away_max",
"odds_record_count","home_open","draw_open","away_open",
"home_change","home_change_pct","draw_change","draw_change_pct",
"away_change","away_change_pct"]
CAT = ["opening_favorite","last_favorite","favorite_changed",
"home_movement_direction","draw_movement_direction","away_movement_direction",
"home_open_odds_band","draw_open_odds_band","away_open_odds_band",
"opening_favorite_odds_band","last_favorite_odds_band"]
FEATURES = NUM + CAT
MAP = {"Away Win":0,"Draw":1,"Home Win":2}
NAMES = ["Away Win","Draw","Home Win"]

def preprocess(train, test):
    Xtr, Xte = train[FEATURES].copy(), test[FEATURES].copy()
    ytr = train.target.map(MAP).to_numpy()
    yte = test.target.map(MAP).to_numpy()
    if pd.isna(ytr).any() or pd.isna(yte).any():
        raise ValueError("Unknown/missing target labels.")
    ni = SimpleImputer(strategy="mean")
    A_num = ni.fit_transform(Xtr[NUM]); B_num = ni.transform(Xte[NUM])
    Araw = Xtr[CAT].astype(object).where(Xtr[CAT].notna(),"__MISSING__").astype(str)
    Braw = Xte[CAT].astype(object).where(Xte[CAT].notna(),"__MISSING__").astype(str)
    A = np.zeros((len(train),len(CAT)),np.float32)
    B = np.zeros((len(test),len(CAT)),np.float32); dims=[]
    for j,c in enumerate(CAT):
        cats=sorted(Araw[c].unique()); mp={v:i for i,v in enumerate(cats)}
        A[:,j]=Araw[c].map(mp).to_numpy()
        B[:,j]=Braw[c].map(mp).fillna(len(mp)).to_numpy()
        dims.append(len(mp)+1)
    X_train=np.concatenate([A_num,A],axis=1).astype(np.float32)
    X_test=np.concatenate([B_num,B],axis=1).astype(np.float32)
    assert np.isfinite(X_train).all() and np.isfinite(X_test).all()
    return X_train,X_test,ytr.astype(int),yte.astype(int),list(range(25,36)),dims

def final_test(args):
    train=pd.read_parquet(args.train); test=pd.read_parquet(args.test)
    Xtr,Xte,ytr,yte,cat_idxs,cat_dims=preprocess(train,test)
    model=TabNetClassifier(n_d=8,n_a=8,n_steps=5,gamma=1.3,
        lambda_sparse=0.0001,cat_idxs=cat_idxs,cat_dims=cat_dims,cat_emb_dim=1,
        optimizer_fn=torch.optim.Adam,optimizer_params={"lr":0.02},
        seed=42,verbose=0,device_name="cuda" if torch.cuda.is_available() else "cpu")
    model.fit(Xtr,ytr,max_epochs=24,patience=0,batch_size=1024,
        virtual_batch_size=128,num_workers=0,drop_last=False)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    model.save_model(str(out/"tabnet_final_model"))
    pred=model.predict(Xte); raw=model.predict_proba(Xte)
    cls=list(model.classes_); prob=raw[:,[cls.index(i) for i in [0,1,2]]]
    result={"accuracy":float(accuracy_score(yte,pred)),
      "precision_macro":float(precision_score(yte,pred,average="macro",zero_division=0)),
      "recall_macro":float(recall_score(yte,pred,average="macro",zero_division=0)),
      "macro_f1":float(f1_score(yte,pred,average="macro",zero_division=0)),
      "weighted_f1":float(f1_score(yte,pred,average="weighted",zero_division=0)),
      "classification_report":classification_report(yte,pred,labels=[0,1,2],
        target_names=NAMES,output_dict=True,zero_division=0),
      "confusion_matrix":confusion_matrix(yte,pred,labels=[0,1,2]).tolist()}
    curves={}
    for i,n in enumerate(NAMES):
        yb=(yte==i).astype(int)
        curves[n]={"roc_auc":float(roc_auc_score(yb,prob[:,i])),
                   "average_precision":float(average_precision_score(yb,prob[:,i]))}
    result["curve_metrics"]=curves
    pd.DataFrame({"y_true":yte,"y_pred":pred,"prob_away":prob[:,0],
        "prob_draw":prob[:,1],"prob_home":prob[:,2]}).to_csv(out/"test_predictions.csv",index=False)
    (out/"test_metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

def missingness(args):
    df=pd.read_parquet(args.train); X=df[FEATURES]
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    (X.isna().mean()*100).sort_values(ascending=False).rename("missing_percent").to_csv(out/"missingness_summary.csv")
    plt.figure(figsize=(15,7)); plt.imshow(X.isna().sample(min(1200,len(X)),random_state=42).T,
        aspect="auto",interpolation="nearest",cmap="viridis")
    plt.yticks(range(len(FEATURES)),FEATURES); plt.xlabel("Sampled observations")
    plt.title("Feature Missingness"); plt.tight_layout()
    plt.savefig(out/"missingness_heatmap.png",dpi=250); plt.close()
    print("Saved missingness analysis:",out)

def draw_diagnostics(args):
    df=pd.read_csv(args.predictions); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    print("Predicted class distribution:\n",df.y_pred.value_counts().sort_index())
    print("Mean probabilities by actual class:\n",
        df.groupby("y_true")[["prob_away","prob_draw","prob_home"]].mean())
    df.groupby("y_true")[["prob_away","prob_draw","prob_home"]].mean().to_csv(out/"probability_by_actual_class.csv")

def compare(args):
    df=pd.read_csv(args.input)
    if not {"model","fold","macro_f1"}.issubset(df.columns):
        raise ValueError("CSV needs model, fold, macro_f1 columns.")
    if df.duplicated(["model","fold"]).any(): raise ValueError("Duplicate model/fold rows.")
    print("Fold counts:\n",df.groupby("model").fold.nunique())
    print(df.pivot(index="fold",columns="model",values="macro_f1"))
    print(df.groupby("model").macro_f1.agg(["mean","std","min","max","count"]))

if __name__=="__main__":
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    m=sub.add_parser("missingness"); m.add_argument("--train",required=True); m.add_argument("--out",default="outputs/missingness")
    t=sub.add_parser("final-test"); t.add_argument("--train",required=True); t.add_argument("--test",required=True); t.add_argument("--out",default="outputs/final_test")
    d=sub.add_parser("draw-diagnostics"); d.add_argument("--predictions",required=True); d.add_argument("--out",default="outputs/draw_diagnostics")
    c=sub.add_parser("compare"); c.add_argument("--input",required=True)
    a=p.parse_args()
    {"missingness":missingness,"final-test":final_test,"draw-diagnostics":draw_diagnostics,"compare":compare}[a.command](a)
