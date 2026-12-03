"""Run reproducible parameter/input checks against the notebook backend.

Requires local release data. Does not train CNN or modify frozen official results.
Usage: python scripts/check_demo_backend.py --output /path/to/results.json
"""
import argparse
import io
import json
import struct
import zlib
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / 'CS231_Demo_Compact'


def load_backend():
    ns={'DEMO_ROOT':ROOT,'__name__':'verification_backend'}
    for c in json.loads((ROOT/'CS231_Demo.ipynb').read_text())['cells']:
        if c['cell_type']=='code' and 'backend' in c.get('metadata',{}).get('tags',[]):
            exec(compile(''.join(c['source']),'CS231_Demo.ipynb','exec'),ns)
    return ns


def run(output):
    b=load_backend(); records=[]
    def record(name, fn):
        start=perf_counter()
        try:
            detail=fn()
            result=dict(name=name,status='PASS',detail=detail,seconds=round(perf_counter()-start,3))
        except Exception as e:
            result=dict(name=name,status='FAIL',error=f'{type(e).__name__}: {e}')
        records.append(result)
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(records,ensure_ascii=False,indent=2))
        print(name,result['status'],flush=True)
    def expect_error(fn):
        try: fn()
        except (ValueError,OSError) as e:return f'{type(e).__name__}: {e}'
        raise AssertionError('Expected a controlled input error')
    for name,method,changes in [
        ('Edge baseline','edge',{}),('K=1','edge',dict(k=1)),('K=3','edge',dict(k=3)),
        ('K=15','edge',dict(k=15)),('Uniform vote','edge',dict(weights='uniform')),
        ('LoG sigma=1.5','edge',dict(sigma=1.5)),('Sobel','edge',dict(detector='sobel')),
        ('Laplacian','edge',dict(detector='laplacian')),('Canny','edge',dict(detector='canny')),
        ('Grayscale without alignment','edge',dict(color_mode='gray',alignment=False)),
        ('LoG-SVM C=0.1','svm',dict(svm_feature='log',C=.1)),
        ('LoG-SVM C=10','svm',dict(svm_feature='log',C=10)),
        ('HOG-SVM C=0.1','svm',dict(svm_feature='hog',C=.1)),
        ('HOG-SVM C=10','svm',dict(svm_feature='hog',C=10)),
        ('HOG-SVM C=100','svm',dict(svm_feature='hog',C=100)),
        ('HSV-SVM C=1','svm',dict(svm_feature='hsv',C=1)),
        ('HSV-SVM C=100','svm',dict(svm_feature='hsv',C=100)),
    ]:
        def evaluate(method=method, changes=changes):
            r=b['evaluate_parameters'](method,dict(b['PARAMS'],**changes))
            assert r['summary']['train_images']==1576 and r['summary']['validation_images']==394
            assert all(np.isfinite(r['summary'][k]) for k in ('accuracy','macro_f1'))
            return r['summary']
        record(name,evaluate)
    for name,method,changes in [
        ('Reject K=0','edge',dict(k=0)),('Reject too large K','edge',dict(k=2000)),
        ('Reject fractional K','edge',dict(k=2.5)),('Reject sigma=0','edge',dict(sigma=0)),
        ('Reject C=0','svm',dict(C=0)),('Reject NaN sigma','edge',dict(sigma=float('nan'))),
        ('Reject fold=5','edge',dict(fold=5)),('Reject fractional fold','edge',dict(fold=1.5)),
        ('Reject unknown method','invalid',{}),('Reject unknown SVM feature','svm',dict(svm_feature='invalid')),
    ]:
        record(name,lambda m=method,p=changes:expect_error(lambda:b['evaluate_parameters'](m,dict(b['PARAMS'],**p))))
    def png(image):
        buff=io.BytesIO();image.save(buff,format='PNG');return buff.getvalue()
    def transparent():
        result=b['open_image'](png(Image.new('RGBA',(32,32),(0,0,0,0))))
        assert np.asarray(result).min()==255
        return 'Transparent PNG composited on white; RGB returned'
    record('Transparent PNG',transparent)
    record('Reject corrupt JPEG',lambda:expect_error(lambda:b['open_image'](b'not an image')))
    def gif():
        buff=io.BytesIO();Image.new('RGB',(32,32)).save(buff,format='GIF')
        return expect_error(lambda:b['open_image'](buff.getvalue()))
    record('Reject GIF renamed as PNG',gif)
    def huge():
        # Header-only large PNG: exercise Pillow bomb protection without allocating huge pixels.
        def chunk(kind,data):return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)
        raw=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!IIBBBBB',20000,20000,8,2,0,0,0))+chunk(b'IDAT',b'')+chunk(b'IEND',b'')
        return expect_error(lambda:b['open_image'](raw))
    record('Reject enormous image header',huge)
    for title,im in [('Solid white',Image.new('RGB',(128,128),'white')),
                     ('1 pixel',Image.new('RGB',(1,1),'black')),
                     ('Narrow image',Image.new('RGB',(1,128),'gray'))]:
        def infer(im=im):
            image=b['open_image'](png(im)); predictions={}
            for key in ('edge_gray','edge_rgb','log_svm','hog_svm','hsv_svm'):
                r=b['predict_live'](key,image)
                assert r['predicted'] in b['CLASSES'] and np.isfinite(r['scores'].score).all()
                predictions[key]=r['predicted']
            return dict(predictions=predictions,note='Forced 40-class predictions, not evidence of a visible logo')
        record(title,infer)
    for key in ('simple','resnet'):
        record('CNN availability '+key,lambda key=key:dict(zip(('available','reason'),b['model_status'](key))))
    record('Live model fingerprint',lambda: 'compatible' if b['ALGORITHM_SHA']==b['MODEL_INDEX']['algorithm_sha'] else (_ for _ in ()).throw(AssertionError('Fingerprint differs')))
    assert all(r['status']=='PASS' for r in records), 'Some backend checks failed'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True,type=Path)
    run(parser.parse_args().output)
