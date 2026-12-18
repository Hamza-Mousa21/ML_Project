"""Hotel classification service. Official artifacts are read-only."""
from __future__ import annotations
import hashlib
import io
import json
import os
import sys
import uuid
import time
from pathlib import Path
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import BernoulliNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks/models"))
from src import common
from evaluation import evaluate_model, evaluate_cv, cv

TARGET = common.TARGET
FIELDS = ['hotel','arrival_date_year','arrival_date_month','arrival_date_week_number','arrival_date_day_of_month','meal','country','market_segment','distribution_channel','is_repeated_guest','previous_cancellations','previous_bookings_not_canceled','reserved_room_type','deposit_type','agent','company','customer_type','adr','total_nights','total_guests','lead_time_group']
NUMERIC = {'arrival_date_year','arrival_date_week_number','arrival_date_day_of_month','is_repeated_guest','previous_cancellations','previous_bookings_not_canceled','adr','total_nights','total_guests'}
MONTHS = 'January February March April May June July August September October November December'.split()
LEAD = ['0-7','8-30','31-90','91-180','180+']
BOUNDS = {'arrival_date_year':(1900,2100),'arrival_date_week_number':(1,53),'arrival_date_day_of_month':(1,31),'is_repeated_guest':(0,1),'total_guests':(1,None),'total_nights':(1,None)}
MODELS = {
 'dummy_classifier': ('Dummy Classifier','dummy_classifier',False),
 'logistic_regression': ('Logistic Regression','logistic_regression_fe',True),
 'naive_bayes': ('Naive Bayes','naive_bayes_fe',True),
 'decision_tree': ('Decision Tree','decision_tree_fe',True),
 'random_forest': ('Random Forest','random_forest',True),
 'xgboost': ('XGBoost','xgboost',True),
 'svm': ('SVM','svm_fe',True),
}
RUNTIME = ROOT / 'back_end/runtime'
LOCK = Lock()
POOL = ThreadPoolExecutor(max_workers=1)
DATASETS, RUNS, JOBS, CACHE = {}, {}, {}, {}
MAX_UPLOAD = 30 * 1024 * 1024

class ServiceError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message); self.status=status

def plain(value):
    if isinstance(value, dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)): return [plain(v) for v in value]
    if isinstance(value,np.generic): return plain(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    return value

def validate(df, upload=False):
    if list(df.columns).count(TARGET)!=1 or set(df.columns)!=set(FIELDS+[TARGET]) or len(df.columns)!=22:
        raise ServiceError('CSV must contain the 21 engineered booking features and is_canceled, no extra columns.')
    if len(df)<30 or len(df)>150000: raise ServiceError('Use 30–150,000 rows.')
    df=df[FIELDS+[TARGET]].copy()
    for col in NUMERIC|{TARGET}:
        df[col]=pd.to_numeric(df[col],errors='coerce')
        if np.isinf(df[col].dropna()).any(): raise ServiceError(f'Non-finite values in {col}.')
        s=df[col].dropna()
        if col!='adr' and (s%1!=0).any(): raise ServiceError(f'{col} must be integer-valued.')
        # Official data already passed shared cleaning. For upload, missing numeric values
        # are imputed inside the training pipeline, never on the full dataset.
        if col!=TARGET:
            lo,hi=BOUNDS.get(col,(0,None))
            if col!='adr' and ((s<lo).any() or (hi is not None and (s>hi).any())):
                raise ServiceError(f'Invalid range in {col}.')
    if df[TARGET].isna().any() or set(df[TARGET].unique())!={0,1} or df[TARGET].value_counts().min()<10:
        raise ServiceError('Target must contain both 0 and 1 with at least 10 rows per class.')
    for col in set(FIELDS)-NUMERIC:
        df[col]=df[col].map(lambda x: str(x).strip() if pd.notna(x) and str(x).strip() else np.nan)
        if df[col].nunique()>5000: raise ServiceError(f'Too many unique categories in {col}.')
    if not set(df.arrival_date_month.dropna()).issubset(MONTHS) or not set(df.lead_time_group.dropna()).issubset(LEAD):
        raise ServiceError('Unknown month or lead-time category.')
    if any(df[c].isna().all() for c in FIELDS): raise ServiceError('A feature cannot be entirely missing.')
    df[TARGET]=df[TARGET].astype(int)
    return df

def official():
    if 'official' not in DATASETS:
        train=validate(common.read_data(common.TRAIN_FE_DATA))
        test=validate(common.read_data(common.TEST_FE_DATA))
        if train.isna().any().any() or test.isna().any().any():
            raise ServiceError('Official engineered CSVs must already be cleaned.')
        DATASETS['official']={'name':'Official hotel bookings','train':train,'test':test,'official':True,
          'fingerprint':common.file_fingerprint(common.TRAIN_FE_DATA)+':'+common.file_fingerprint(common.TEST_FE_DATA)}
    return DATASETS['official']

def dataset(key):
    if key=='official': return official()
    if key not in DATASETS: raise ServiceError('Dataset expired; upload it again.',404)
    return DATASETS[key]

def upload_bytes(raw):
    if len(raw)>MAX_UPLOAD: raise ServiceError('CSV exceeds 30 MB.',413)
    try: df=pd.read_csv(io.BytesIO(raw),dtype={'agent':str,'company':str})
    except Exception: raise ServiceError('Unable to parse CSV.')
    df=validate(df,True)
    # Exact duplicate rows of uploaded data must not appear across splits.
    original=len(df); df=df.drop_duplicates()
    if len(df)<30 or df[TARGET].value_counts().min()<10: raise ServiceError('Too few unique records per class after exact deduplication.')
    train,test=common.split_data(df)
    if any(train[c].isna().all() for c in FIELDS): raise ServiceError('Each feature needs at least one known training value.')
    if train[TARGET].value_counts().min()<5 or set(test[TARGET])!={0,1}: raise ServiceError('Not enough class examples for stratified CV and test.')
    key=uuid.uuid4().hex
    with LOCK:
        if len(DATASETS)>=6: raise ServiceError('Dataset capacity reached. Restart the local demo to clear uploaded datasets.',429)
        DATASETS[key]={'name':'Uploaded engineered CSV','train':train,'test':test,'official':False,'fingerprint':hashlib.sha256(raw).hexdigest(),'duplicates_removed':original-len(df)}
    return {'id':key,**summary(key)}

def summary(key):
    d=dataset(key)
    if 'summary' in d: return d['summary']
    t=d['train']; fields={}; charts={}
    for f in FIELDS:
        s=t[f].dropna()
        if f in NUMERIC:
            lo,hi=BOUNDS.get(f,(0,None))
            if f=='adr': lo=0
            v=float(s.median()) if not s.empty else lo
            if f!='adr': v=int(round(v))
            fields[f]={'kind':'number','integer':f!='adr','minAllowed':lo,'maxAllowed':hi,'example':max(lo,v)}
        else:
            vals=sorted(s.astype(str).unique().tolist())
            if f in ('arrival_date_month','lead_time_group'):
                vals=[v for v in (MONTHS if f=='arrival_date_month' else LEAD) if v in vals]
            fields[f]={'kind':'category','options':vals,'example':str(s.mode().iloc[0]) if len(s) else ''}
    for f in ['hotel','lead_time_group','market_segment','deposit_type','customer_type','distribution_channel','country','arrival_date_month']:
        a=t.groupby(f,dropna=True)[TARGET].agg(['size','sum'])
        rows=[{'label':str(k),'count':int(v['size']),'canceled':int(v['sum']),'rate':float(v['sum']/v['size'])} for k,v in a.iterrows()]
        if f in ('arrival_date_month','lead_time_group'):
            order=MONTHS if f=='arrival_date_month' else LEAD; rows.sort(key=lambda r:order.index(r['label']))
        elif f=='hotel': rows.sort(key=lambda r:r['label'])
        else: rows=sorted([r for r in rows if r['count']>=30],key=lambda r:-r['count'])[:8]
        charts[f]=rows
    d['summary']={'id':key,'name':d['name'],'count':len(t),'test_count':len(d['test']),'canceled':int(t[TARGET].sum()),'features':FIELDS,'fields':fields,'charts':charts,
      'missing':{k:int(v) for k,v in t.isna().sum().items()},'duplicates_removed':d.get('duplicates_removed',0)}
    return d['summary']

def model_spec(name):
    if name=='dummy_classifier': return DummyClassifier(strategy='most_frequent'),{}
    if name=='logistic_regression': return LogisticRegression(max_iter=1500,random_state=42),{'model__C':[.1,1,10]}
    if name=='decision_tree': return DecisionTreeClassifier(random_state=42),{'model__max_depth':[12,20],'model__min_samples_leaf':[1,5],'model__class_weight':[None,'balanced']}
    if name=='naive_bayes': return BernoulliNB(binarize=0),{'model__alpha':[.1,1,5],'model__fit_prior':[True,False]}
    if name=='random_forest': return RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1),{'model__max_depth':[16,None],'model__min_samples_leaf':[1,5]}
    if name=='svm':
        # Calibrated linear SVM; scores/probabilities are generated within each fit.
        return CalibratedClassifierCV(LinearSVC(random_state=42,max_iter=5000),cv=3),{'model__estimator__C':[.1,1,10]}
    if name=='xgboost':
        try: from xgboost import XGBClassifier
        except ImportError: raise ServiceError('Install XGBoost using project requirements before training.',409)
        return XGBClassifier(random_state=42,eval_metric='logloss',n_jobs=1),{'model__max_depth':[3,6],'model__n_estimators':[100,200]}
    raise ServiceError('Unknown model.')

def pipeline(est,X,official_data):
    if official_data: return common.build_pipeline(est,X)
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    num=[c for c in FIELDS if c in NUMERIC]; cat=[c for c in FIELDS if c not in NUMERIC]
    prep=ColumnTransformer([('num',Pipeline([('fill',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),
      ('cat',Pipeline([('fill',SimpleImputer(strategy='constant',fill_value='Unknown')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    return Pipeline([('prep',prep),('model',est)])

def probability(model,X):
    classes=list(model.classes_)
    if 1 not in classes: raise ServiceError('Loaded model does not have the positive class.')
    return np.asarray(model.predict_proba(X))[:,classes.index(1)]

def curve(model,X,y):
    p=probability(model,X); fpr,tpr,_=roc_curve(y,p)
    # keep genuine ROC coordinates; frontend renders them as a line
    return {'fpr':fpr.tolist(),'tpr':tpr.tolist()}

def metric_obj(model,X,y):
    result=evaluate_model(model,X,y)
    result['roc_auc']=float(roc_auc_score(y,probability(model,X)))
    return plain(result)

def load_saved(name):
    if name not in MODELS: raise ServiceError('Unknown model.')
    stem=MODELS[name][1]
    if name=='svm' and not (common.MODELS_DIR/(stem+'.joblib')).is_file(): stem='svm'
    f=common.MODELS_DIR/(stem+'.joblib')
    if not f.is_file(): raise ServiceError('No saved pipeline for this model. Train it first.',404)
    stamp=f.stat().st_mtime_ns
    if CACHE.get(name,(None,None))[0]==stamp: return CACHE[name][1]
    try: m=joblib.load(f)
    except Exception as e: raise ServiceError('Cannot load saved model. Check the pinned library versions: '+str(e),409)
    if not hasattr(m,'feature_names_in_') or list(m.feature_names_in_)!=FIELDS or not hasattr(m,'predict_proba'):
        raise ServiceError('Saved artifact is not compatible with the 21-feature prediction schema.',409)
    # A recorded fingerprint is stronger evidence than a model filename.
    p=common.RESULTS_DIR/(stem+'.json')
    if p.is_file():
        j=json.loads(p.read_text(encoding='utf-8-sig'))
        if j.get('train_data_fingerprint') and j['train_data_fingerprint']!=common.file_fingerprint(common.TRAIN_FE_DATA):
            raise ServiceError('Saved model training fingerprint does not match the current dataset.',409)
        if j.get('test_data_fingerprint') and j['test_data_fingerprint']!=common.file_fingerprint(common.TEST_FE_DATA):
            raise ServiceError('Saved model test fingerprint does not match the current dataset.',409)
    CACHE[name]=(stamp,m); return m

def archive(name):
    stem=MODELS[name][1]; f=common.RESULTS_DIR/(stem+'.json')
    if name=='svm' and not f.exists(): 
        candidate=common.RESULTS_DIR/'svm.json'
        if candidate.exists(): f=candidate
    if not f.is_file(): return None
    j=json.loads(f.read_text(encoding='utf-8-sig'))
    if name=='svm' and f.stem=='svm': stem='svm'
    variant=j.get('feature_variant')
    if not variant: variant='engineered' if MODELS[name][2] and f.stem!='svm' else 'unverified' if name=='svm' else 'cleaned'
    # Notebook results may be untuned or have missing metrics: retain what is actually recorded.
    return plain({'id':name,'label':MODELS[name][0],'source':'notebook','variant':variant,'cv':j.get('cv_results',{}),'test':j.get('eval_results',{}),'train':j.get('train_results',{}),
      'best_parameters':j.get('best_parameters'), 'roc':j.get('roc'), 'saved':(common.MODELS_DIR/(stem+'.joblib')).exists() and variant=='engineered',
      'n_train':j.get('n_train'), 'n_test':j.get('n_test')})

def catalog(key):
    dataset(key)
    result=[]
    for name,(label,stem,_) in MODELS.items():
        archived=archive(name) if key=='official' else None
        run=RUNS.get((key,name))
        # Runtime outputs persist for the same official file fingerprint.
        if not run and key=='official':
            base=RUNTIME/hashlib.sha256(dataset(key)['fingerprint'].encode()).hexdigest()/name
            if (base/'result.json').exists() and (base/'model.joblib').exists():
                r=json.loads((base/'result.json').read_text()); RUNS[(key,name)]={'result':r,'path':base/'model.joblib'}; run=RUNS[(key,name)]
        result.append({'id':name,'label':label,'archive':archived,'run':run['result'] if run else None,
          'saved':bool(run or (archived and archived['saved']))})
    return result

def start_train(key,name):
    d=dataset(key); model_spec(name)
    catalog(key)
    with LOCK:
        if (key,name) in RUNS: raise ServiceError('This fixed experiment has already completed; use the saved result.',409)
        if any(j['state'] in ('queued','running') for j in JOBS.values()): raise ServiceError('Another training job is running. Wait for it to finish.',409)
        if len(JOBS)>=100: raise ServiceError('Job capacity reached. Restart the demo.',429)
        job=uuid.uuid4().hex; JOBS[job]={'state':'queued','model':name}
    POOL.submit(train_job,job,key,name,d)
    return {'job_id':job}

def train_job(job,key,name,d):
    JOBS[job]['state']='running'
    try:
        X=d['train'][FIELDS]; y=d['train'][TARGET]; Xt=d['test'][FIELDS]; yt=d['test'][TARGET]
        est,grid=model_spec(name); model=pipeline(est,X,d['official']); start=time.perf_counter()
        if grid:
            search=GridSearchCV(model,grid,scoring=['accuracy','precision','recall','f1','roc_auc'],refit='f1',cv=cv,n_jobs=1,error_score='raise')
            search.fit(X,y); model=search.best_estimator_; idx=search.best_index_
            cvres={m:{'mean':float(search.cv_results_['mean_test_'+m][idx]),'std':float(search.cv_results_['std_test_'+m][idx])} for m in ['accuracy','precision','recall','f1','roc_auc']}
            best=dict(search.best_params_)
        else:
            cvres=evaluate_cv(model,X,y,cv=cv); model.fit(X,y); best={'strategy':'most_frequent'}
        # Test is evaluated only after the fixed training/CV choice has been finalized.
        result=plain({'id':name,'label':MODELS[name][0],'source':'app experiment','variant':'engineered','cv':cvres,'test':metric_obj(model,Xt,yt),'train':metric_obj(model,X,y),
           'roc':curve(model,Xt,yt),'best_parameters':best,'seconds':time.perf_counter()-start,'n_train':len(X),'n_test':len(Xt),'saved':True})
        out=RUNTIME/hashlib.sha256((d['fingerprint'] if d['official'] else d['fingerprint']+key).encode()).hexdigest()/name
        out.mkdir(parents=True,exist_ok=True); joblib.dump(model,out/'model.tmp'); os.replace(out/'model.tmp',out/'model.joblib')
        (out/'result.tmp').write_text(json.dumps(result,allow_nan=False),encoding='utf-8'); os.replace(out/'result.tmp',out/'result.json')
        RUNS[(key,name)]={'result':result,'path':out/'model.joblib','model':model}
        JOBS[job]={'state':'done','model':name}
    except Exception as e:
        JOBS[job]={'state':'error','model':name,'error':str(e)}

def job_status(job):
    if job not in JOBS: raise ServiceError('Job not found.',404)
    return JOBS[job]

def get_model(key,name,source='auto'):
    dataset(key); catalog(key)
    run=RUNS.get((key,name))
    if run and source!='notebook':
        if 'model' not in run: run['model']=joblib.load(run['path'])
        return run['model']
    if key=='official' and source!='app experiment': return load_saved(name)
    raise ServiceError('Train this model on the selected dataset first.',404)

def detail(key,name,source='auto'):
    catalog(key); run=RUNS.get((key,name))
    if run and source!='notebook': return run['result']
    if key!='official' or source=='app experiment': raise ServiceError('No experiment result for this dataset.',404)
    if name not in MODELS: raise ServiceError('Unknown model.')
    a=archive(name)
    if not a: raise ServiceError('No notebook result yet.',404)
    # Only reconstruct missing curve from the existing trained estimator, never refit.
    if a['variant']=='engineered' and a['saved'] and (not a['roc'] or a['test'].get('roc_auc') is None):
        try:
            m=load_saved(name); t=dataset(key)['test']
            a['roc']=curve(m,t[FIELDS],t[TARGET]); fresh=metric_obj(m,t[FIELDS],t[TARGET])
            # Do not merge different models' results. Require consistency with the archived F1.
            if a['test'].get('f1') is None or abs(fresh['f1']-a['test']['f1'])<1e-6:
                a['test']['roc_auc']=fresh['roc_auc']
            else:
                a['roc']=None; a['note']='Saved pipeline and archived F1 disagree; curve withheld.'
        except Exception as e: a['note']=str(e)
    return a

def importance(key,name,source='auto'):
    m=get_model(key,name,source)
    # Model-agnostic importance on a fixed subset of TRAINING rows, never on test.
    t=dataset(key)['train'].sample(n=min(2000,len(dataset(key)['train'])),random_state=42)
    values=permutation_importance(m,t[FIELDS],t[TARGET],scoring='f1',n_repeats=3,random_state=42,n_jobs=1)
    rows=sorted([{'feature':f,'importance':float(v),'std':float(s)} for f,v,s in zip(FIELDS,values.importances_mean,values.importances_std)],key=lambda x:-x['importance'])
    return {'method':'Training-set permutation importance (F1 decrease; descriptive, not causal or out-of-sample)','features':rows}

def predict(key,name,features,source='auto'):
    m=get_model(key,name,source)
    if not isinstance(features,dict) or set(features)!=set(FIELDS): raise ServiceError('Provide exactly the 21 engineered fields.')
    fields=summary(key)['fields']; row={}
    for c in FIELDS:
        v=features[c]; f=fields[c]
        if f['kind']=='number':
            if isinstance(v,bool): raise ServiceError(f'Invalid {c}.')
            try: v=float(v)
            except (TypeError,ValueError): raise ServiceError(f'Invalid {c}.')
            if not np.isfinite(v) or (f['integer'] and v%1) or v<f['minAllowed'] or (f['maxAllowed'] is not None and v>f['maxAllowed']): raise ServiceError(f'Invalid range for {c}.')
            row[c]=int(v) if f['integer'] else v
        else:
            if not isinstance(v,str) or v not in f['options']: raise ServiceError(f'Unknown value for {c}.')
            row[c]=v
    import calendar
    if row['arrival_date_day_of_month']>calendar.monthrange(row['arrival_date_year'],MONTHS.index(row['arrival_date_month'])+1)[1]: raise ServiceError('Arrival date is invalid.')
    X=pd.DataFrame([row],columns=FIELDS)
    return {'prediction':int(m.predict(X)[0]),'probability':float(probability(m,X)[0]),'model':name}
