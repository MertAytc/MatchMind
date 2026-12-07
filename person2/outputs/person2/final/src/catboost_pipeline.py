from catboost import CatBoostClassifier

def build_catboost(params=None,random_state=42,thread_count=4):
    p={"iterations":500,"depth":6,"learning_rate":0.05,"l2_leaf_reg":3.0}
    if params:p.update(params)
    return CatBoostClassifier(**p,loss_function="MultiClass",eval_metric="TotalF1",random_seed=random_state,verbose=False,allow_writing_files=False,task_type="CPU",thread_count=thread_count)

def categorical_values(frame,categorical_cols):
    out=frame.copy()
    for c in categorical_cols: out[c]=out[c].fillna("__MISSING__").astype(str)
    return out
