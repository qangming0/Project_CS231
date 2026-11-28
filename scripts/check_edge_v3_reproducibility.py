"""Independently replay audit, folds, checks and locked predictions, without retuning."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import json
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from car_logo.edge_v3_audit import scan_originals,screen_pairs,make_audit,make_manifest
from car_logo.edge_v3 import folds,save_folds,read_rgb,prepared,edge_image,projection
from car_logo.edge_v3_checks import algorithm_checks
from car_logo.edge_v3_analysis import provenance


def main():
    warnings.filterwarnings('error',message='.*ChainedAssignmentError.*',category=FutureWarning)
    cv2.setNumThreads(1)
    out=PROJECT/'edge_knn_results/cs231_v3'
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=out/'reproducibility_runs'/run_id;run.mkdir(parents=True)
    data_root=Path(__import__('os').environ.get('VLR40_ROOT',PROJECT/'data/dr233ns3g6-3/VLR-40')).resolve()
    raw=scan_originals(data_root)
    original=pd.read_csv(out/'screen_raw.csv',dtype={'dhash':str,'phash':str})
    assert raw.equals(original), 'Raw images/metadata changed'
    candidates=screen_pairs(raw)
    assert candidates.equals(pd.read_csv(out/'screen_candidates.csv'))
    audit=make_audit(raw,candidates,PROJECT,out)
    manifest,decisions,report=make_manifest(raw,audit,PROJECT,out)  # Locked equality checked internally.
    dev=manifest[manifest.source_split.eq('train')].reset_index(drop=True)
    test=manifest[manifest.source_split.eq('test')].reset_index(drop=True)
    outer=folds(dev,5)
    save_folds(dev,outer,run,'outer_folds.csv')
    save_folds(dev,folds(dev,5),run,'final_cv_folds.csv')
    for i,(train,val) in enumerate(outer):
        inner=dev.iloc[train].reset_index(drop=True)
        save_folds(inner,folds(inner,3),run,f'inner_folds_{i}.csv')
    for path in run.glob('*folds*.csv'):
        assert path.read_bytes()==(out/path.name).read_bytes(),f'Fold mismatch: {path}'
    checks,_,_=algorithm_checks(run)
    assert (run/'algorithm_verification.csv').read_bytes()==(out/'algorithm_verification.csv').read_bytes()
    lock=json.loads((out/'selection_before_test.json').read_text())
    prediction_checks=[]
    for i,cfg in enumerate(lock['configurations']):
        name='main' if i==0 else 'improved'
        read_rgb.cache_clear();prepared.cache_clear()
        # Bypass feature files: recalculate every vector from the raw images.
        X=np.stack([projection(edge_image(r.path,cfg)) for r in dev.itertuples()])
        Xt=np.stack([projection(edge_image(r.path,cfg)) for r in test.itertuples()])
        with threadpool_limits(limits=1):
            model=KNeighborsClassifier(n_neighbors=cfg['k'],weights=cfg['weights'],metric='euclidean',algorithm='brute',n_jobs=1).fit(X,dev.label)
            pred=model.predict(Xt)
        previous=pd.read_csv(out/f'{name}_test_predictions.csv')
        assert np.array_equal(pred,previous.predicted.to_numpy()),f'Prediction mismatch: {name}'
        previous.to_csv(run/f'{name}_predictions.csv',index=False)
        prediction_checks.append(dict(model=name,images=len(pred),mismatches=0,feature_sha256=sha256(Xt.tobytes()).hexdigest()))
    before=json.loads((out/'source_before.json').read_text())
    untouched=['CS231_ResNet18_Transfer_Learning.ipynb','configs/vlr40.yaml','configs/vlr40_official.yaml']
    for relative in untouched:
        assert sha256((PROJECT/relative).read_bytes()).hexdigest()==before[relative]
    summary=dict(status='PASS',independent_process=True,raw_images=len(raw),audit_pairs=len(decisions),
        manifest_sha256=report['manifest_sha256'],fold_files=7,algorithm_tests=len(checks),predictions=prediction_checks,
        original_data_unchanged=True,legacy_notebook_and_configs_unchanged=untouched)
    (run/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'reproducibility_report.json').write_text(json.dumps(dict(run_id=run_id,**summary),indent=2)+'\n')
    provenance(PROJECT,out,'replay_'+run_id)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
