import numpy as np
import pandas as pd
import pytest

from car_logo.edge_v3_audit import write_locked, verify_locked_table, runtime_paths
from car_logo.edge_v3 import folds,evaluate_cv
from car_logo.edge_v3 import sobel, laplacian, detect, projection


def test_edge_operators_and_projection():
    constant=np.full((128,128),80,np.uint8)
    for detector,params in [('sobel',{}),('laplacian',{}),('log',{'sigma':1.}),
                            ('canny',{'sigma':1.,'low':100,'high':200})]:
        assert not detect(constant,detector,params).any()
    step=constant.copy();step[:,64:]=255
    gx,gy=sobel(step)
    assert gx[64,63]>0 and gy[64,63]==0
    impulse=np.zeros((128,128),np.float32);impulse[64,64]=255
    response=laplacian(impulse)
    assert response[64,64]==-1020 and response[64,65]==255
    expected=np.array([3,7,4,6],np.float32)
    assert np.allclose(projection(np.array([[1,2],[3,4]])),expected/np.linalg.norm(expected))
    assert not projection(np.zeros((128,128))).any()


def test_immutable_artifact(tmp_path):
    path=tmp_path/'manifest.csv'
    write_locked(path,b'first\n')
    write_locked(path,b'first\n')
    with pytest.raises(ValueError,match='Frozen'):write_locked(path,b'second\n')
    assert path.read_bytes()==b'first\n'

    # Moving the dataset changes only runtime paths; frozen CSV bytes stay intact.
    frozen=pd.DataFrame(dict(relative_path=['train/A/a.jpg'],path=['/old/data/train/A/a.jpg'],
                             sha256=['image_hash'],label=['A'],group_id=['group'],split=['development']))
    original=frozen.to_csv(index=False).encode()
    path.write_bytes(original)
    identity=frozen.drop(columns='path')
    moved=runtime_paths(identity,tmp_path/'moved_dataset')
    assert moved.path.iloc[0]==str(tmp_path/'moved_dataset/train/A/a.jpg')
    verify_locked_table(path,moved)
    assert path.read_bytes()==original
    for column in ['relative_path','sha256','label','group_id','split']:
        with pytest.raises(AssertionError):
            verify_locked_table(path,moved.assign(**{column:['changed']}))
    fresh=tmp_path/'new.csv'
    verify_locked_table(fresh,moved)
    assert 'path' not in pd.read_csv(fresh).columns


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
