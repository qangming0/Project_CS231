"""Development profiling, matched supplements, frozen test and descriptive analyses."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import json
import platform
import subprocess
import importlib.metadata

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image,ImageOps
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits

from .edge_audit import write_locked
from .edge_v3 import (SIZE,SEED,ALIGNMENT,FEATURE_VERSION,BORDER,canonical,read_rgb,resize_real,pad_square,prepared,
                     sobel,smooth,align_real,detect,projection,edge_image,feature_matrix,folds,evaluate_cv,scores)


def profile_images(frame):
    rows=[]
    for r in frame.itertuples():
        rgb=read_rgb(r.path);h,w=rgb.shape[:2];gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        real=resize_real(rgb)
        rows.append(dict(relative_path=r.relative_path,label=r.label,width=w,height=h,aspect_ratio=w/h,
            padding_ratio=1-real.shape[0]*real.shape[1]/SIZE**2,
            brightness=float(gray.mean()),contrast=float(gray.std()),
            sharpness=float(cv2.Laplacian(gray,cv2.CV_32F,ksize=1).var())))
    return pd.DataFrame(rows)


def profile_bins(profile):
    return {col:sorted(set(float(x) for x in profile[col].quantile([1/3,2/3])))
            for col in ['aspect_ratio','padding_ratio','brightness','contrast','sharpness']}


def add_bins(profile,bins):
    result=profile.copy()
    for col,edges in bins.items():
        result.loc[:,col+'_bin']=np.searchsorted(edges,result[col].to_numpy(),side='right')
    return result


def matched_supplements(dev,choices,out,manifest_sha):
    split=folds(dev,5);rows=[];candidates=[]
    for item in choices:
        base=item['config']
        base_rows=None
        for name,mode,aligned in [('A','gray',False),('B','rgb',False),('C','gray',True),('D','rgb',True)]:
            cfg=dict(base,color_mode=mode,alignment=aligned)
            X,key,hit=feature_matrix(dev,cfg,out,manifest_sha)
            table,pred=evaluate_cv(dev,X,split,(cfg['k'],),(cfg['weights'],))
            table=table.assign(condition=name,detector=cfg['detector'],configuration=canonical(cfg),feature_key=key)
            rows.append(table)
            if name=='A':base_rows=table
            else:
                gains=table.macro_f1.to_numpy()-base_rows.macro_f1.to_numpy()
                candidates.append(dict(config=cfg,mean_f1=float(table.macro_f1.mean()),
                    mean_accuracy=float(table.accuracy.mean()),matched_gain=float(gains.mean()),
                    positive_folds=int((gains>0).sum()),eligible=bool(gains.mean()>=.005 and (gains>0).sum()>=4)))
    results=pd.concat(rows,ignore_index=True)
    results.to_csv(out/'supplementary_folds.csv',index=False)
    (out/'supplementary_candidates.json').write_text(json.dumps(candidates,indent=2)+'\n')
    main=choices[0]['config']
    # Improvements are relative to each matched A and must also beat selected main CV score.
    eligible=[c for c in candidates if c['eligible'] and c['mean_f1']>choices[0]['macro_f1_mean']]
    eligible.sort(key=lambda c:(-c['mean_f1'],-c['mean_accuracy'],canonical(c['config'])))
    selected=eligible[0]['config'] if eligible else main
    return results,selected


def lock_test(main,improved,out,manifest_sha,bins):
    configs=[main]
    if improved!=main:configs.append(improved)
    data=dict(manifest_sha256=manifest_sha,feature_version=FEATURE_VERSION,seed=42,
        configurations=configs,alignment_parameters=ALIGNMENT,attribute_bins=bins,
        protocol_sha256=sha256((out/'experiment_protocol.json').read_bytes()).hexdigest(),
        folds_sha256=sha256((out/'final_cv_folds.csv').read_bytes()).hexdigest(),
        main_selection_sha256=sha256((out/'main_selection.json').read_bytes()).hexdigest(),
        selection='development CV only; staged main search; stable matched supplementary gain',
        refit='all development',test_history='previously observed in project')
    write_locked(out/'selection_before_test.json',(canonical(data)+'\n').encode())
    return data


def evaluate_test(dev,test,locked,out):
    assert len(locked['configurations'])<=2
    digest=sha256((out/'selection_before_test.json').read_bytes()).hexdigest()
    assert json.loads((out/'selection_before_test.json').read_text())==locked
    labels=sorted(dev.label.unique());results=[];predictions={};models={}
    for i,cfg in enumerate(locked['configurations']):
        X,key,_=feature_matrix(dev,cfg,out,locked['manifest_sha256'])
        Xt,kt,_=feature_matrix(test,cfg,out,locked['manifest_sha256'])
        model=KNeighborsClassifier(n_neighbors=cfg['k'],weights=cfg['weights'],metric='euclidean',algorithm='brute',n_jobs=1)
        with threadpool_limits(limits=1):
            model.fit(X,dev.label)
            start=perf_counter();pred=model.predict(Xt);seconds=perf_counter()-start
        name='main' if i==0 else 'improved'
        predictions[name]=pred;models[name]=model
        results.append(dict(model=name,configuration=canonical(cfg),**scores(test.label,pred,labels),
            correct=int((pred==test.label).sum()),incorrect=int((pred!=test.label).sum()),prediction_s=seconds,
            manifest_sha256=locked['manifest_sha256'],selection_sha256=digest,feature_key=kt))
        table=test[['relative_path','label','bootstrap_group']].copy().assign(predicted=pred)
        table.to_csv(out/f'{name}_test_predictions.csv',index=False)
        per_class_results(test.label.to_numpy(),pred,labels).to_csv(out/f'{name}_per_class.csv',index=False)
        pd.DataFrame(classification_report(test.label,pred,labels=labels,output_dict=True,zero_division=0)).T.to_csv(out/f'{name}_classification_report.csv')
        cm=confusion_matrix(test.label,pred,labels=labels)
        for normalize in (False,True):
            matrix=cm.astype(float)
            if normalize:matrix=np.divide(matrix,matrix.sum(1,keepdims=True),out=np.zeros_like(matrix),where=matrix.sum(1,keepdims=True)!=0)
            suffix='normalized' if normalize else 'counts'
            pd.DataFrame(matrix,index=labels,columns=labels).to_csv(out/f'{name}_confusion_{suffix}.csv')
            fig,ax=plt.subplots(figsize=(12,12))
            ConfusionMatrixDisplay(matrix,display_labels=labels).plot(ax=ax,xticks_rotation=90,include_values=False,colorbar=False,cmap='Blues')
            fig.tight_layout();fig.savefig(out/f'{name}_confusion_{suffix}.png',dpi=110);plt.close(fig)
    table=pd.DataFrame(results);table.to_csv(out/'test_summary.csv',index=False)
    return table,predictions,models


def per_class_results(y,pred,labels):
    cm=confusion_matrix(y,pred,labels=labels)
    report=classification_report(y,pred,labels=labels,output_dict=True,zero_division=0)
    rows=[]
    for i,label in enumerate(labels):
        support=int(cm[i].sum());correct=int(cm[i,i]);wrong=cm[i].copy();wrong[i]=0;j=int(wrong.argmax())
        rows.append(dict(label=label,support=support,correct=correct,incorrect=support-correct,
            precision=report[label]['precision'],recall=report[label]['recall'],f1=report[label]['f1-score'],
            error_rate=(support-correct)/support,most_confused_with=labels[j] if wrong[j] else '',
            confusion_count=int(wrong[j]),confusion_rate=float(wrong[j]/support)))
    return pd.DataFrame(rows)


def attribute_errors(profile,test,pred,bins,out,name):
    joined=add_bins(profile,bins).merge(test[['relative_path','label']],on=['relative_path','label'],validate='one_to_one')
    pred_map=dict(zip(test.relative_path,pred));joined=joined.assign(correct=joined.relative_path.map(pred_map).eq(joined.label))
    rows=[]
    for attribute in [c+'_bin' for c in bins]+['alignment_status']:
        for group,part in joined.groupby(attribute):
            rows.append(dict(attribute=attribute,group=group,total=len(part),correct=int(part.correct.sum()),
                incorrect=int((~part.correct).sum()),accuracy=float(part.correct.mean()),error_rate=float(1-part.correct.mean()),
                classes_present=part.label.nunique(),metrics_policy='accuracy uses all images in group; no macro score when classes absent'))
    result=pd.DataFrame(rows);result.to_csv(out/f'{name}_attribute_errors.csv',index=False)
    return result


def cm_scores(cm):
    tp=np.diag(cm);pr=cm.sum(0);su=cm.sum(1)
    precision=np.divide(tp,pr,out=np.zeros_like(tp,dtype=float),where=pr>0)
    recall=np.divide(tp,su,out=np.zeros_like(tp,dtype=float),where=su>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp,dtype=float),where=(precision+recall)>0)
    return float(tp.sum()/cm.sum()),float(f1.mean())


def cluster_bootstrap(test,predictions,out,repeats=2000):
    labels=sorted(test.label.unique());groups=sorted(test.bootstrap_group.unique())
    cms=[];names=list(predictions)
    for name in names:
        cms.append(np.stack([confusion_matrix(test.loc[test.bootstrap_group.eq(g),'label'],predictions[name][test.bootstrap_group.eq(g).to_numpy()],labels=labels) for g in groups]))
    rng=np.random.default_rng(SEED);samples=np.empty((repeats,len(names),2))
    for b in range(repeats):
        weights=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))
        for j,cm in enumerate(cms):samples[b,j]=cm_scores(np.tensordot(weights,cm,axes=(0,0)))
    rows=[]
    for j,name in enumerate(names):
        point=cm_scores(cms[j].sum(0))
        for k,metric in enumerate(['accuracy','macro_f1']):
            lo,hi=np.quantile(samples[:,j,k],[.025,.975])
            rows.append(dict(comparison=name,metric=metric,point=point[k],ci_low=lo,ci_high=hi,replicates=repeats,groups=len(groups)))
    if len(names)==2:
        for k,metric in enumerate(['accuracy','macro_f1']):
            diff=samples[:,1,k]-samples[:,0,k];lo,hi=np.quantile(diff,[.025,.975])
            rows.append(dict(comparison='improved-main paired',metric=metric,point=cm_scores(cms[1].sum(0))[k]-cm_scores(cms[0].sum(0))[k],ci_low=lo,ci_high=hi,replicates=repeats,groups=len(groups)))
        a=predictions[names[0]]==test.label.to_numpy();b=predictions[names[1]]==test.label.to_numpy()
        cross=dict(both_correct=int((a&b).sum()),both_wrong=int((~a&~b).sum()),main_wrong_improved_correct=int((~a&b).sum()),main_correct_improved_wrong=int((a&~b).sum()))
        (out/'paired_outcomes.json').write_text(json.dumps(cross,indent=2)+'\n')
    result=pd.DataFrame(rows);result.to_csv(out/'bootstrap_intervals.csv',index=False)
    return result


def benchmark(frame,cfg,model,out,name,repeats=3):
    """No feature-cache reads. Time separate stages on identical images/threads."""
    rows=[];matrices=[]
    for repeat in range(-1,repeats):
        decoded=[];start=perf_counter()
        for r in frame.itertuples():
            with Image.open(r.path) as image:decoded.append(np.asarray(ImageOps.exif_transpose(image).convert('RGB')))
        decode_s=perf_counter()-start
        ready=[];start=perf_counter()
        for image in decoded:
            real=resize_real(image)
            if cfg['alignment']:real,valid,info=align_real(real)
            else:valid=np.ones(real.shape[:2],np.uint8)
            square,mask,region=pad_square(real);mask[region]=valid.astype(bool)
            ready.append((square,mask,region))
        preprocess_s=perf_counter()-start
        del decoded
        vectors=[];start=perf_counter()
        for square,mask,region in ready:
            image=square[region] if cfg['padding']=='P2' else square
            channels=[cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)] if cfg['color_mode']=='gray' else [image[:,:,c] for c in range(3)]
            edge=np.maximum.reduce([detect(c,cfg['detector'],cfg['params']) for c in channels])
            if cfg['padding']=='P2':
                full=np.zeros((128,128),np.float32);full[region]=edge;edge=full
            if cfg['padding']!='P0':edge=edge*mask
            vectors.append(projection(edge))
        X=np.stack(vectors);feature_s=perf_counter()-start
        with threadpool_limits(limits=1):start=perf_counter();pred=model.predict(X);prediction_s=perf_counter()-start
        if repeat>=0:rows.append(dict(repeat=repeat,images=len(frame),threads=1,decode_s=decode_s,preprocess_s=preprocess_s,feature_s=feature_s,prediction_s=prediction_s))
    result=pd.DataFrame(rows);result.to_csv(out/f'{name}_timing_repeats.csv',index=False)
    return result.median(numeric_only=True).to_dict(),X,pred


def error_gallery(test,pred,cfg,out):
    indices=np.flatnonzero(pred!=test.label.to_numpy());rng=np.random.default_rng(SEED)
    sample=np.sort(rng.choice(indices,size=min(120,len(indices)),replace=False))
    rows=[];folder=out/'error_evidence';folder.mkdir(exist_ok=True)
    for start in range(0,len(sample),20):
        fig,axes=plt.subplots(5,4,figsize=(14,16))
        for ax,i,j in zip(axes.ravel(),sample[start:start+20],range(start,start+20)):
            r=test.iloc[i];ax.imshow(read_rgb(r.path));ax.set_title(f'#{j} true:{r.label} → {pred[i]}',fontsize=8);ax.axis('off')
            rows.append(dict(sample_id=j,relative_path=r.relative_path,label=r.label,predicted=pred[i],
                file_sha256=r.sha256,observed_tags='',observation='',hypothesis='',review_status='pending',
                sampling='SRS without replacement seed42',sample_size=len(sample),total_errors=len(indices)))
        fig.tight_layout();fig.savefig(folder/f'page_{start//20}.jpg',dpi=105);plt.close(fig)
    result=pd.DataFrame(rows);result.to_csv(out/'error_analysis_sample.csv',index=False)
    return result


def nearest_neighbor_analysis(dev,test,pred,cfg,model,X_test,out,n=6):
    errors=np.flatnonzero(pred!=test.label.to_numpy())
    sample=test.iloc[errors].reset_index().drop_duplicates('label').head(n)['index']
    rows=[];labels=sorted(dev.label.unique())
    for i in sample:
        r=test.iloc[i]
        with threadpool_limits(limits=1):dist,inds=model.kneighbors(X_test[i:i+1],n_neighbors=cfg['k'])
        ds=dist[0];neighbors=dev.iloc[inds[0]]
        if cfg['weights']=='uniform':weights=np.ones_like(ds)
        elif (ds==0).any():weights=(ds==0).astype(float)
        else:weights=1/ds
        table=pd.DataFrame(dict(rank=np.arange(1,len(ds)+1),relative_path=neighbors.relative_path.to_numpy(),label=neighbors.label.to_numpy(),distance=ds,weight=weights))
        table.to_csv(out/f'neighbors_{i}.csv',index=False)
        votes=table.groupby('label').weight.sum().sort_values(ascending=False);votes.to_csv(out/f'votes_{i}.csv')
        winning=sorted(votes.index,key=lambda lab:(-votes[lab],lab))[0]
        assert winning==pred[i]
        cols=5;total=3+len(ds);fig,axes=plt.subplots(int(np.ceil(total/cols)),cols,figsize=(14,3*int(np.ceil(total/cols))))
        axs=axes.ravel();axs[0].imshow(read_rgb(r.path));axs[0].set_title(f'Query {r.label} → {pred[i]}')
        edge=edge_image(r.path,cfg);axs[1].imshow(edge,cmap='gray');axs[1].set_title('Edge map')
        axs[2].plot(X_test[i]);axs[2].set_title('Projection 256 / L2')
        for j,nr in enumerate(neighbors.itertuples(),3):
            axs[j].imshow(read_rgb(nr.path));axs[j].set_title(f'{nr.label} d={ds[j-3]:.3f} w={weights[j-3]:.2f}',fontsize=8)
        for ax in axs:
            if ax is not axs[2]:ax.axis('off')
        fig.tight_layout();fig.savefig(out/f'knn_case_{i}.png',dpi=100);plt.close(fig)
        rows.append(dict(relative_path=r.relative_path,true_label=r.label,predicted=pred[i],nearest_label=neighbors.iloc[0].label,nearest_distance=float(ds[0]),winning_label=winning))
    result=pd.DataFrame(rows);result.to_csv(out/'knn_cases.csv',index=False)
    return result


def provenance(project,out,run_name):
    packages=['numpy','pandas','Pillow','scikit-learn','scipy','threadpoolctl','nbclient','nbformat','ipykernel']
    data=dict(python=platform.python_version(),opencv=cv2.__version__,packages={p:importlib.metadata.version(p) for p in packages},
        seed=SEED,threads=1,feature_version=FEATURE_VERSION,dataset='VLR-40 v3, DOI 10.17632/dr233ns3g6.3',
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=project,text=True),
        source={str(p.relative_to(project)):sha256(p.read_bytes()).hexdigest() for p in sorted((project/'src/car_logo').glob('*.py'))},
        artifact_hashes={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.suffix in ('.csv','.json') and not p.name.startswith('provenance_')})
    from datetime import datetime, timezone
    data['run_id']=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    data['run_name']=run_name
    data['platform']=platform.platform()
    data['cpu']=platform.processor()
    data['review_input_hashes']={p.name:sha256(p.read_bytes()).hexdigest()
        for p in sorted((project/'configs').glob('*v3.csv'))}
    payload=(json.dumps(data,indent=2)+'\n').encode()
    # Preserve each invocation; the stable filename is only a latest-run pointer.
    latest=out/f'provenance_{run_name}.json'
    if latest.exists():
        old=latest.read_bytes()
        write_locked(out/'provenance_history'/f'{sha256(old).hexdigest()}.json',old)
    write_locked(out/'provenance_history'/f'{run_name}_{data["run_id"]}.json',payload)
    latest.write_bytes(payload)
    return data
