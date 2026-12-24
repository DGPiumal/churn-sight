"""Retrain the coursework architectures without fitting thresholds to test outcomes."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
from pipeline import *
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,
                             confusion_matrix,average_precision_score,precision_recall_curve)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras

def main():
    keras.utils.set_random_seed(42)
    raw=ROOT/'original'/'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    df=clean_data(raw if raw.exists() else ROOT/'data'/'telco.csv')
    (ROOT/'data').mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
    df.to_csv(ROOT/'data'/'telco.csv', index=False)
    X=df[FEATURES]; y=(df.Churn=='Yes').astype(int)
    train,test=train_test_split(np.arange(len(df)),test_size=.2,stratify=y,random_state=42)
    fit,val=train_test_split(train,test_size=.2,stratify=y.iloc[train],random_state=42)
    enc=ColumnTransformer([('num',StandardScaler(),NUM),('cat',OneHotEncoder(drop='first',handle_unknown='error',sparse_output=False),CAT),('citizen','passthrough',['SeniorCitizen'])])
    enc.fit(X.iloc[fit])
    names=list(enc.get_feature_names_out())
    kept=[i for i,n in enumerate(names) if not any(n.endswith('_'+c) for c in REDUNDANT)]
    names=[names[i] for i in kept]
    Xf,Xv,Xt=[encode(X.iloc[idx],enc,kept) for idx in [fit,val,test]]
    yf,yv,yt=[y.iloc[idx].to_numpy() for idx in [fit,val,test]]
    ratio=float((yf==0).sum()/(yf==1).sum())
    xgb=XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.8,
                      min_child_weight=3,scale_pos_weight=ratio,random_state=42,eval_metric='logloss',n_jobs=2)
    xgb.fit(Xf,yf)
    print('XGBoost trained',flush=True)
    nn=keras.Sequential([keras.Input(shape=(len(kept),)),keras.layers.Dense(64,activation='relu'),
                          keras.layers.Dropout(.3),keras.layers.Dense(1,activation='sigmoid')])
    nn.compile(optimizer=keras.optimizers.Adam(.001),loss='binary_crossentropy')
    rng=np.random.default_rng(42); best_loss=float('inf'); best_weights=None; stale=0; epochs=0
    for ep in range(50):
        order=rng.permutation(len(yf))
        for ids in np.array_split(order,max(1,len(order)//32)):
            nn.train_on_batch(Xf[ids],yf[ids],sample_weight=np.where(yf[ids]==1,ratio,1.0))
        p=np.clip(nn(Xv,training=False).numpy().ravel(),1e-7,1-1e-7)
        loss=float(-np.mean(yv*np.log(p)+(1-yv)*np.log(1-p)))
        epochs=ep+1
        if loss<best_loss-1e-5:
            best_loss=loss;best_weights=nn.get_weights();stale=0
        else: stale+=1
        if stale>=5: break
    nn.set_weights(best_weights)
    print('MLP trained',epochs,'epochs',flush=True)
    w1,b1,w2,b2=nn.get_weights()
    weights=dict(w1=w1,b1=b1,w2=w2,b2=b2)
    assert np.allclose(mlp_scores(Xt,weights),nn(Xt,training=False).numpy().ravel(),atol=1e-6)
    joblib.dump(enc,ART/'encoder.joblib')
    xgb.save_model(ART/'xgboost.json')
    np.savez_compressed(ART/'mlp_weights.npz',**weights)
    records={}
    for label,scorer in [('XGBoost',lambda m:xgb.predict_proba(m)[:,1]),('MLP',lambda m:mlp_scores(m,weights))]:
        vp=scorer(Xv); fpr,tpr,thresholds=roc_curve(yv,vp)
        good=np.isfinite(thresholds); ix=np.flatnonzero(good)[np.argmax((tpr-fpr)[good])]
        threshold=float(thresholds[ix]); p=scorer(Xt); pred=(p>=threshold).astype(int)
        f,t,_=roc_curve(yt,p); pr,rc,_=precision_recall_curve(yt,p)
        records[label]={'threshold':threshold,'accuracy':accuracy_score(yt,pred),'precision':precision_score(yt,pred,zero_division=0),
         'recall':recall_score(yt,pred),'f1':f1_score(yt,pred),'auc':roc_auc_score(yt,p),'average_precision':average_precision_score(yt,p),
         'confusion':confusion_matrix(yt,pred).tolist(),'roc':{'fpr':f.tolist(),'tpr':t.tolist()},'pr':{'recall':rc.tolist(),'precision':pr.tolist()}}
    # Measure global importance on validation samples only by grouped raw-feature permutation.
    raw_val=X.iloc[val].copy(); baseline=roc_auc_score(yv,xgb.predict_proba(Xv)[:,1]); imp=[]
    for col in FEATURES:
        vals=[]
        for repeat in range(3):
            temp=raw_val.copy();temp[col]=rng.permutation(temp[col].to_numpy())
            vals.append(baseline-roc_auc_score(yv,xgb.predict_proba(encode(temp,enc,kept))[:,1]))
        imp.append({'feature':col,'auc_drop':float(np.mean(vals))})
    cfg={'models':records,'kept':kept,'encoded_features':names,'counts':{'clean':len(df),'train':len(fit),'validation':len(val),'test':len(test),'test_churn':int(yt.sum())},
         'importance':sorted(imp,key=lambda x:x['auc_drop'],reverse=True),'epochs':epochs,'seed':42,
         'categories':{k:sorted(df[k].unique().tolist()) for k in CAT},'class_weight':ratio}
    (ART/'evaluation.json').write_text(json.dumps(cfg,indent=2))
    print(json.dumps({k:{s:round(v[s],4) for s in ['auc','f1','accuracy','precision','recall','threshold']} for k,v in records.items()},indent=2),flush=True)
if __name__=='__main__':main()
