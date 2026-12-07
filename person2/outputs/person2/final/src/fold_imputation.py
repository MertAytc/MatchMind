import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer

class FoldImputer:
    """Fit imputers only on fold train; transform validation; preserve observed values exactly."""
    def __init__(self, method, numeric_cols, categorical_cols, feature_cols=None, random_state=42, iterative_max_iter=10):
        if method not in {"mean","knn","iterative"}: raise ValueError(method)
        self.method=method; self.numeric_cols=list(numeric_cols); self.categorical_cols=list(categorical_cols)
        self.feature_cols=list(feature_cols or (self.numeric_cols+self.categorical_cols))
        self.random_state=random_state; self.iterative_max_iter=iterative_max_iter
    def fit_transform_pair(self, train, valid, train_mask, valid_mask):
        self._validate(train,train_mask); self._validate(valid,valid_mask)
        a=train.copy(); b=valid.copy()
        for cols in (self.numeric_cols,self.categorical_cols):
            if not cols: continue
            if cols == self.numeric_cols:
                if self.method=="mean": self.imputer=SimpleImputer(strategy="mean",keep_empty_features=True); self.scaler=None
                else:
                    self.scaler=StandardScaler().fit(a[cols])
                    self.imputer=(KNNImputer(n_neighbors=5,weights="distance",keep_empty_features=True) if self.method=="knn" else IterativeImputer(max_iter=self.iterative_max_iter,random_state=self.random_state,initial_strategy="mean",keep_empty_features=True))
                    xa=self.scaler.transform(a[cols]); xb=self.scaler.transform(b[cols])
                    self.imputer.fit(xa); za=self.scaler.inverse_transform(self.imputer.transform(xa)); zb=self.scaler.inverse_transform(self.imputer.transform(xb))
                    self._assign(a,b,cols,za,zb,train_mask,valid_mask)
                    continue
                self.imputer.fit(a[cols]); za=self.imputer.transform(a[cols]); zb=self.imputer.transform(b[cols])
                self._assign(a,b,cols,za,zb,train_mask,valid_mask)
            else:
                self.imputer_cat=SimpleImputer(strategy="most_frequent",keep_empty_features=True).fit(a[cols].astype(object))
                za=self.imputer_cat.transform(a[cols].astype(object)); zb=self.imputer_cat.transform(b[cols].astype(object))
                self._assign(a,b,cols,za,zb,train_mask,valid_mask)
        if a.isna().any().any() or b.isna().any().any(): raise ValueError("Missing values remain after fold imputation")
        return a,b
    def _validate(self,df,mask):
        if not df.index.equals(mask.index) or list(mask.columns)!=self.feature_cols: raise ValueError("Mask alignment/schema mismatch")
        if not df[self.feature_cols].isna().to_numpy()[mask.to_numpy(dtype=bool)].all(): raise ValueError("Mask True not missing")
        if df[self.feature_cols].isna().to_numpy()[~mask.to_numpy(dtype=bool)].any(): raise ValueError("Missing unmasked value")
    @staticmethod
    def _assign(a,b,cols,za,zb,ma,mb):
        for j,c in enumerate(cols):
            ta=ma[c].to_numpy(bool); tb=mb[c].to_numpy(bool)
            av=a[c].to_numpy(copy=True); bv=b[c].to_numpy(copy=True)
            av[ta]=za[ta,j]; bv[tb]=zb[tb,j]
            a[c]=av; b[c]=bv
