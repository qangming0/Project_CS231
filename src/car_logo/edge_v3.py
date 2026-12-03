"""Small functions for CS231 edge features and staged group cross-validation."""
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import json
import math

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .edge_v3_audit import write_locked

SEED=42
SIZE=128
DETECTORS=('sobel','laplacian','log','canny')
K_VALUES=(1,3,5,7,9,11,15,21,31,41)
WEIGHTS=('uniform','distance')
SIGMAS=(.5,.8,1.,1.5,2.)
CANNY_THRESHOLDS=((25,50),(50,100),(75,150),(100,200),(50,150),(100,300))
SOBEL_X=np.array([[-1,0,1],[-2,0,2],[-1,0,1]],np.float32)
SOBEL_Y=np.array([[-1,-2,-1],[0,0,0],[1,2,1]],np.float32)
LAPLACIAN=np.array([[0,1,0],[1,-4,1],[0,1,0]],np.float32)
BORDER=cv2.BORDER_REPLICATE
FEATURE_VERSION='cs231-v3.1-float-correlation-valid-mask'
ALIGNMENT=dict(method='PCA_real_region',quantile=.75,min_points=80,min_ratio=2.,max_tilt=20.,min_tilt=2.,max_disagreement=5.)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False)


@lru_cache(maxsize=64)
def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))


def resize_real(rgb):
    h,w=rgb.shape[:2];scale=SIZE/max(h,w)
    return cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)


def pad_square(real):
    h,w=real.shape[:2];top,left=(SIZE-h)//2,(SIZE-w)//2
    padded=cv2.copyMakeBorder(real,top,SIZE-h-top,left,SIZE-w-left,BORDER)
    mask=np.zeros((SIZE,SIZE),bool);mask[top:top+h,left:left+w]=True
    return padded,mask,(slice(top,top+h),slice(left,left+w))


def sobel(channel):
    return (cv2.filter2D(channel,cv2.CV_32F,SOBEL_X,borderType=BORDER),
            cv2.filter2D(channel,cv2.CV_32F,SOBEL_Y,borderType=BORDER))


def laplacian(channel):
    return cv2.filter2D(channel,cv2.CV_32F,LAPLACIAN,borderType=BORDER)


def gaussian_kernel(sigma):
    k=2*math.ceil(3*sigma)+1
    g=cv2.getGaussianKernel(k,sigma,cv2.CV_64F)
    return g@g.T


def smooth(channel,sigma):
    k=len(gaussian_kernel(sigma))
    return cv2.GaussianBlur(channel,(k,k),sigmaX=sigma,sigmaY=sigma,borderType=BORDER)


def detect(channel,detector,params):
    if detector=='sobel':return np.hypot(*sobel(channel))
    if detector=='laplacian':return np.abs(laplacian(channel))
    if detector=='log':return np.abs(laplacian(smooth(channel.astype(np.float32),params['sigma'])))
    if detector=='canny':
        return cv2.Canny(smooth(channel,params['sigma']),params['low'],params['high'],apertureSize=3,L2gradient=True).astype(np.float32)
    raise ValueError(detector)


def axis_angle(points):
    values,vectors=np.linalg.eigh(np.cov(points,rowvar=False))
    return float(np.degrees(np.arctan2(vectors[1,-1],vectors[0,-1]))),float(values[-1]/max(values[0],1e-8))


def align_real(real):
    """Estimate only on real pixels. Rotated validity mask records new corners."""
    magnitude=np.hypot(*sobel(cv2.cvtColor(real,cv2.COLOR_RGB2GRAY)))
    yy,xx=np.where(magnitude>max(float(np.quantile(magnitude,ALIGNMENT['quantile'])),0))
    points=np.column_stack((xx,yy))
    info=dict(estimated_angle=0.,applied_angle=0.,status='skipped',reason='too_few_points',scale=1.)
    mask=np.ones(real.shape[:2],np.uint8)
    if len(points)<ALIGNMENT['min_points']:return real,mask,info
    angle,ratio=axis_angle(points);tilt=(angle+45)%90-45
    info.update(estimated_angle=tilt,anisotropy=ratio)
    a,_=axis_angle(points[::2]);b,_=axis_angle(points[1::2])
    if ratio<ALIGNMENT['min_ratio']:info['reason']='ambiguous_axis'
    elif abs((a-b+90)%180-90)>ALIGNMENT['max_disagreement']:info['reason']='unstable_axis'
    elif abs(tilt)>ALIGNMENT['max_tilt']:info['reason']='large_tilt'
    elif abs(tilt)<=ALIGNMENT['min_tilt']:info['reason']='already_near_axis'
    else:
        h,w=real.shape[:2];matrix=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),tilt,1.)
        co,si=abs(matrix[0,0]),abs(matrix[0,1]);nw,nh=math.ceil(w*co+h*si),math.ceil(h*co+w*si)
        matrix[:,2]+=[(nw-w)/2,(nh-h)/2]
        rotated=cv2.warpAffine(real,matrix,(nw,nh),flags=cv2.INTER_LINEAR,borderMode=BORDER)
        valid=cv2.warpAffine(mask,matrix,(nw,nh),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        real=resize_real(rotated);mask=cv2.resize(valid,(real.shape[1],real.shape[0]),interpolation=cv2.INTER_NEAREST)
        info.update(applied_angle=tilt,status='aligned',reason='small_stable_tilt',scale=SIZE/max(nw,nh))
    return real,mask,info


@lru_cache(maxsize=9000)
def prepared(path,alignment=False):
    real=resize_real(read_rgb(path))
    if alignment:real,valid,info=align_real(real)
    else:valid=np.ones(real.shape[:2],np.uint8);info=dict(estimated_angle=0.,applied_angle=0.,status='disabled',reason='no_alignment',scale=1.)
    square,mask,region=pad_square(real)
    mask[region]=valid.astype(bool)
    return square,mask,region,info


def edge_image(path,config):
    square,mask,region,info=prepared(str(path),bool(config.get('alignment',False)))
    mode=config.get('color_mode','gray');policy=config['padding']
    image=square[region] if policy=='P2' else square
    channels=[cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)] if mode=='gray' else [image[:,:,c] for c in range(3)]
    edge=np.maximum.reduce([detect(channel,config['detector'],config['params']) for channel in channels])
    if policy=='P2':
        final=np.zeros((SIZE,SIZE),np.float32);final[region]=edge;edge=final
    if policy in ('P1','P2'):edge=edge*mask
    assert edge.shape==(128,128) and np.isfinite(edge).all() and (edge>=0).all()
    return edge


def projection(edge):
    v=np.concatenate((edge.sum(1,dtype=np.float64),edge.sum(0,dtype=np.float64)))
    norm=np.linalg.norm(v)
    return (v/norm if norm else v).astype(np.float32)


def feature_key(frame,config,manifest_sha):
    identity=dict(manifest_sha256=manifest_sha,rows=list(zip(frame.relative_path,frame.sha256)),
        feature_version=FEATURE_VERSION,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        preprocessing=dict(size=128,ratio='preserved',border='replicate',padding=config['padding']),
        detector=config['detector'],detector_params=config['params'],color_mode=config.get('color_mode','gray'),
        alignment=bool(config.get('alignment',False)),alignment_params=ALIGNMENT,
        kernels=dict(sobel_x=SOBEL_X.tolist(),sobel_y=SOBEL_Y.tolist(),laplacian=LAPLACIAN.tolist()),
        versions=dict(opencv=cv2.__version__,numpy=np.__version__))
    return sha256(canonical(identity).encode()).hexdigest(),identity


def feature_matrix(frame,config,out,manifest_sha):
    key,identity=feature_key(frame,config,manifest_sha)
    folder=out/'feature_cache';folder.mkdir(exist_ok=True)
    path=folder/f'{key}.npy';hit=path.exists()
    if not hit:
        X=np.stack([projection(edge_image(r.path,config)) for r in frame.itertuples()])
        with path.open('xb') as handle:np.save(handle,X)
        write_locked(folder/f'{key}.json',(canonical(identity)+'\n').encode())
    X=np.load(path)
    norms=np.linalg.norm(X,axis=1)
    assert X.shape==(len(frame),256) and np.isfinite(X).all()
    assert np.all(np.isclose(norms,1,atol=1e-6)|(norms==0))
    assert json.loads((folder/f'{key}.json').read_text())==json.loads(canonical(identity))
    return X,key,hit


def scores(y,pred,labels):
    cm=confusion_matrix(y,pred,labels=labels).astype(float)
    tp=cm.diagonal();support=cm.sum(1);predicted=cm.sum(0)
    precision=np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted!=0)
    recall=np.divide(tp,support,out=np.zeros_like(tp),where=support!=0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=(precision+recall)!=0)
    return dict(accuracy=float(tp.sum()/cm.sum()),macro_precision=float(precision.mean()),macro_recall=float(recall.mean()),macro_f1=float(f1.mean()))


def vote(neighbor_labels,distances,k,weights,labels):
    neighbors=neighbor_labels[:,:k];ds=distances[:,:k]
    if weights=='uniform':w=np.ones_like(ds)
    else:
        zeros=ds==0;has_zero=zeros.any(1)
        w=np.divide(1.,ds,out=np.zeros_like(ds),where=ds!=0)
        w[has_zero]=zeros[has_zero]
    totals=np.stack([(w*(neighbors==label)).sum(1) for label in labels],axis=1)
    return np.asarray(labels)[totals.argmax(1)]  # Sorted class order resolves ties, like sklearn.


def folds(frame,n=5,seed=42):
    labels=set(frame.label)
    splitter=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed)
    result=[]
    for train,val in splitter.split(frame,frame.label,frame.group_id):
        assert not set(train)&set(val)
        assert not set(frame.iloc[train].group_id)&set(frame.iloc[val].group_id)
        assert set(frame.iloc[train].label)==set(frame.iloc[val].label)==labels
        assert frame.iloc[np.r_[train,val]].source_split.eq('train').all()
        result.append((train,val))
    assert sorted(np.concatenate([b for a,b in result]))==list(range(len(frame)))
    return result

def load_folds(frame, path):
    """Đọc lại các fold đã lưu, không tạo split mới."""
    saved = pd.read_csv(path, dtype=str, keep_default_na=False)

    lookup = {
        p: i for i, p in enumerate(frame.relative_path)
    }

    assert frame.relative_path.is_unique
    assert set(saved.relative_path) == set(lookup)

    result = []

    for _, part in saved.groupby("fold", sort=True):
        assert not part.relative_path.duplicated().any()

        train = np.array([
            lookup[p] for p in part.loc[
                part.partition == "train", "relative_path"
            ]
        ])

        val = np.array([
            lookup[p] for p in part.loc[
                part.partition == "validation", "relative_path"
            ]
        ])

        assert len(train) + len(val) == len(frame)
        assert not set(train) & set(val)

        assert not (
            set(frame.iloc[train].group_id)
            & set(frame.iloc[val].group_id)
        )

        for col in ["label", "group_id"]:
            current = frame.set_index("relative_path")[col]
            assert part.relative_path.map(current).astype(str).equals(
                part[col].astype(str)
            )

        result.append((train, val))

    assert sorted(np.concatenate([v for _, v in result])) == list(range(len(frame)))

    return result

def config(detector,padding='P0',params=None,**extra):
    if params is None:params={'sigma':1.} if detector=='log' else {'sigma':1.,'low':100,'high':200} if detector=='canny' else {}
    return dict(detector=detector,padding=padding,params=params,color_mode='gray',alignment=False,**extra)


def param_grid(detector):
    if detector=='log':return [{'sigma':s} for s in SIGMAS]
    if detector=='canny':return [dict(sigma=s,low=l,high=h) for s in (.8,1.,1.5) for l,h in CANNY_THRESHOLDS]
    return [{}]


def evaluate_cv(frame,X,split,k_values=(3,),weights_options=('uniform',)):
    labels=sorted(frame.label.unique());truth=frame.label.to_numpy();rows=[];predictions={}
    for f,(train,val) in enumerate(split):
        assert max(k_values)<=len(train)
        model=KNeighborsClassifier(n_neighbors=max(k_values),metric='euclidean',algorithm='brute',n_jobs=1).fit(X[train],truth[train])
        with threadpool_limits(limits=1):dist,indices=model.kneighbors(X[val])
        nl=truth[train][indices]
        for k in k_values:
            for weights in weights_options:
                pred=vote(nl,dist,k,weights,labels)
                rows.append(dict(fold=f,k=k,weights=weights,**scores(truth[val],pred,labels)))
                predictions[(f,k,weights)]=pred
    return pd.DataFrame(rows),predictions


def aggregate(table,keys):
    metrics=['accuracy','macro_precision','macro_recall','macro_f1']
    grouped=table.groupby(keys,dropna=False)[metrics].agg(['mean','std']).reset_index()
    grouped.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in grouped.columns]
    return grouped.sort_values(['macro_f1_mean','accuracy_mean',*keys],ascending=[False,False,*([True]*len(keys))]).reset_index(drop=True)


def staged_selection(frame,split,out,manifest_sha,tag):
    """Select shared padding, then detector parameters, then KNN; all inside split."""
    local=out/tag;local.mkdir(exist_ok=True)
    references=[]
    for policy in ('P0','P1','P2'):
        for detector in DETECTORS:
            cfg=config(detector,policy)
            X,key,hit=feature_matrix(frame,cfg,out,manifest_sha)
            table,_=evaluate_cv(frame,X,split)
            table=table.assign(padding=policy,detector=detector,feature_key=key)
            references.append(table)
    reference=pd.concat(references,ignore_index=True)
    # Equal mean over detectors and folds. One common padding for all detectors.
    padding_table=reference.groupby('padding')[['macro_f1','accuracy']].mean().reset_index().sort_values(['macro_f1','accuracy','padding'],ascending=[False,False,True])
    padding=padding_table.iloc[0].padding
    reference.to_csv(local/'padding_reference_folds.csv',index=False);padding_table.to_csv(local/'padding_selection.csv',index=False)
    sweeps=[];chosen=[]
    for detector in DETECTORS:
        param_rows=[]
        for params in param_grid(detector):
            cfg=config(detector,padding,params)
            X,key,hit=feature_matrix(frame,cfg,out,manifest_sha)
            table,_=evaluate_cv(frame,X,split)
            param_rows.append(table.assign(detector=detector,parameters=canonical(params),feature_key=key))
        ps=pd.concat(param_rows,ignore_index=True);sweeps.append(ps)
        best=aggregate(ps,['parameters']).iloc[0]
        cfg=config(detector,padding,json.loads(best.parameters))
        X,key,hit=feature_matrix(frame,cfg,out,manifest_sha)
        table,_=evaluate_cv(frame,X,split,K_VALUES,WEIGHTS)
        best_knn=aggregate(table,['k','weights']).iloc[0]
        if best_knn.k==max(K_VALUES):
            extension,_=evaluate_cv(frame,X,split,(61,81),WEIGHTS)
            table=pd.concat([table,extension],ignore_index=True)
            best_knn=aggregate(table,['k','weights']).iloc[0]
        table=table.assign(detector=detector,padding=padding,parameters=canonical(cfg['params']),feature_key=key)
        table.to_csv(local/f'{detector}_knn_folds.csv',index=False)
        cfg.update(k=int(best_knn.k),weights=best_knn.weights)
        chosen.append(dict(config=cfg,macro_f1_mean=float(best_knn.macro_f1_mean),accuracy_mean=float(best_knn.accuracy_mean)))
    pd.concat(sweeps,ignore_index=True).to_csv(local/'detector_parameter_folds.csv',index=False)
    chosen=sorted(chosen,key=lambda x:(-x['macro_f1_mean'],-x['accuracy_mean'],canonical(x['config'])))
    (local/'selected.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(tag,'selected',chosen[0],flush=True)
    return chosen


def save_folds(frame,split,out,name):
    rows=[]
    for fold,(train,val) in enumerate(split):
        for partition,indices in [('train',train),('validation',val)]:
            for i in indices:
                r=frame.iloc[i]
                rows.append(dict(relative_path=r.relative_path,label=r.label,group_id=r.group_id,fold=fold,partition=partition))
    table=pd.DataFrame(rows)
    write_locked(out/name,table.to_csv(index=False).encode())
    return table


def nested_cv(development,out,manifest_sha):
    outer=folds(development,5)
    save_folds(development,outer,out,'outer_folds.csv')
    rows=[];oof=[]
    labels=sorted(development.label.unique())
    for f,(train,val) in enumerate(outer):
        inner_frame=development.iloc[train].reset_index(drop=True)
        inner=folds(inner_frame,3)
        save_folds(inner_frame,inner,out,f'inner_folds_{f}.csv')
        choices=staged_selection(inner_frame,inner,out,manifest_sha,f'outer_{f}_selection')
        cfg=choices[0]['config']
        # Outer fold never participates in preprocessing/parameter/K selection.
        X,key,hit=feature_matrix(development,cfg,out,manifest_sha)
        model=KNeighborsClassifier(n_neighbors=cfg['k'],weights=cfg['weights'],metric='euclidean',algorithm='brute',n_jobs=1)
        with threadpool_limits(limits=1):pred=model.fit(X[train],development.iloc[train].label).predict(X[val])
        rows.append(dict(outer_fold=f,configuration=canonical(cfg),**scores(development.iloc[val].label,pred,labels)))
        oof.extend(dict(relative_path=development.iloc[i].relative_path,label=development.iloc[i].label,predicted=p,outer_fold=f) for i,p in zip(val,pred))
    results=pd.DataFrame(rows);preds=pd.DataFrame(oof)
    results.to_csv(out/'nested_outer_results.csv',index=False);preds.to_csv(out/'nested_oof_predictions.csv',index=False)
    assert len(preds)==len(development) and preds.relative_path.is_unique
    return results,preds
