from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Perceptron

def build_perceptron(numeric_cols,categorical_cols,random_state=42,alpha=0.0001,penalty=None):
    prep=ColumnTransformer([("num",StandardScaler(),numeric_cols),("cat",OneHotEncoder(handle_unknown="ignore"),categorical_cols)],remainder="drop")
    return Pipeline([("preprocess",prep),("model",Perceptron(max_iter=1000,tol=1e-3,random_state=random_state,class_weight=None,n_jobs=1,alpha=alpha,penalty=penalty))])
