from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from car_logo.edge_audit import write_locked
from car_logo.edge_v3 import config,feature_key,feature_matrix,folds,evaluate_cv
from car_logo.edge_v3_checks import algorithm_checks
from car_logo.leakage import validate_manifest


def test_algorithm_verification(tmp_path):
    report,_,_=algorithm_checks(tmp_path)
    assert report.status.eq('PASS').all()
    assert (tmp_path/'algorithm_verification.csv').exists()


def test_immutable_artifact(tmp_path):
    path=tmp_path/'manifest.csv'
    write_locked(path,b'first\n')
    write_locked(path,b'first\n')
    with pytest.raises(ValueError,match='Frozen'):write_locked(path,b'second\n')
    assert path.read_bytes()==b'first\n'


def test_cache_configuration_identity(tmp_path):
    rows=[]
    for i in range(4):
        image=np.zeros((40,80,3),np.uint8);image[:,10+i*7:30+i*7]=255
        path=tmp_path/f'{i}.png';Image.fromarray(image).save(path)
        rows.append(dict(path=str(path),relative_path=f'{i}.png',sha256=str(i),label='A' if i<2 else 'B'))
    frame=pd.DataFrame(rows)
    c=config('log')
    first,key,hit=feature_matrix(frame,c,tmp_path,'manifest')
    second,again,hit=feature_matrix(frame,c,tmp_path,'manifest')
    assert hit and key==again and np.array_equal(first,second)
    alternatives=[dict(c,params={'sigma':2.}),dict(c,padding='P2'),dict(c,color_mode='rgb'),dict(c,alignment=True)]
    keys={feature_key(frame,x,'manifest')[0] for x in alternatives}
    keys.add(feature_key(frame.iloc[::-1],c,'manifest')[0]);keys.add(feature_key(frame,c,'other_manifest')[0])
    assert key not in keys and len(keys)==len(alternatives)+2
    low=config('canny',params={'sigma':1.,'low':25,'high':50})
    high=config('canny',params={'sigma':1.,'low':100,'high':200})
    assert feature_key(frame,low,'manifest')[0]!=feature_key(frame,high,'manifest')[0]


def test_validate_optional_groups_and_pixels():
    base=pd.DataFrame(dict(path=['a','b','c'],label=['A']*3,split=['train','val','test'],sha256=['a','b','c'],group_id=['a','b','c']))
    validate_manifest(base)
    for changed in [base.assign(group_id=['a',None,'c']),base.assign(pixel_sha256=['same','same','other']),base.assign(final_split=['val','val','test'])]:
        with pytest.raises(ValueError):validate_manifest(changed)


def test_group_folds_and_cached_neighbor_votes():
    rows=[dict(relative_path=f'{label}{i}',label=label,group_id=f'{label}{i//2}',source_split='train') for label in ['A','B'] for i in range(20)]
    frame=pd.DataFrame(rows)
    split=folds(frame,5)
    rng=np.random.default_rng(42);X=rng.normal(size=(len(frame),8)).astype(np.float32)
    table,preds=evaluate_cv(frame,X,split,(1,3,5),('uniform','distance'))
    from sklearn.neighbors import KNeighborsClassifier
    for f,(train,val) in enumerate(split):
        for k in (1,3,5):
            for weights in ('uniform','distance'):
                reference=KNeighborsClassifier(n_neighbors=k,weights=weights,metric='euclidean',algorithm='brute').fit(X[train],frame.iloc[train].label).predict(X[val])
                assert np.array_equal(reference,preds[(f,k,weights)])
    assert len(table)==len(split)*3*2


def test_metrics_agree_with_sklearn_including_absent_classes():
    from car_logo.edge_v3 import scores
    from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
    truth=np.array(['A','A','B','B']);pred=np.array(['A','B','B','B']);labels=['A','B','C']
    actual=scores(truth,pred,labels)
    assert np.isclose(actual['accuracy'],accuracy_score(truth,pred))
    for name,func in [('macro_precision',precision_score),('macro_recall',recall_score),('macro_f1',f1_score)]:
        assert np.isclose(actual[name],func(truth,pred,labels=labels,average='macro',zero_division=0))
