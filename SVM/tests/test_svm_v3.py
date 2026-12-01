from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from svm_features import FeatureEngine, FEATURE_NAMES, DIMENSIONS, iter_batches, descriptor, prepare_rgb, json_bytes
from svm_protocol import verify_images, verify_fold_table, load_protocol, portable_relative
from svm_run import model, Config, Experiment


class ProtocolTests(unittest.TestCase):
    def test_real_v3_manifest_and_shared_fold_identities(self):
        p = load_protocol(Path(__file__).resolve().parents[1]/'protocol')
        self.assertEqual(len(p['development']),1970)
        self.assertEqual(len(p['test']),2000)
        self.assertEqual([len(v) for _,_,v in p['final_folds']],[394,392,394,396,394])
        self.assertEqual(len(p['inner_folds']),5)

    def test_rejects_same_group_on_both_sides_of_fold(self):
        dev=pd.DataFrame({'relative_path':['a','b','c','d'],'label':['x','x','x','x'], 'group_id':['g','g','h','h']})
        rows=[]
        for f in [0,1]:
            for i,r in dev.iterrows():
                rows.append(dict(**r.to_dict(),fold=f,partition='validation' if i%2==f else 'train'))
        with self.assertRaisesRegex(ValueError,'group leakage'):
            verify_fold_table(pd.DataFrame(rows),dev,2)

    def test_image_bytes_are_verified_even_when_count_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); target=root/'a.png'; Image.new('RGB',(8,8),'red').save(target)
            with Image.open(target) as im:
                pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            rows=pd.DataFrame([dict(relative_path='a.png',sha256=hashlib.sha256(target.read_bytes()).hexdigest(),pixel_sha256=pixel)])
            verify_images(rows,root,True,False)
            Image.new('RGB',(8,8),'blue').save(target)
            with self.assertRaisesRegex(ValueError,'sha256_mismatch'):
                verify_images(rows,root,True,False)

    def test_cross_platform_paths_are_relative_only(self):
        self.assertEqual(str(portable_relative('train/Ford/a.jpg')),'train/Ford/a.jpg')
        for bad in ['../a','/etc/passwd','C:/data/a','train\\a.jpg']:
            with self.assertRaises(ValueError): portable_relative(bad)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        rows=[]
        for i in range(5):
            image=np.random.default_rng(i).integers(0,256,(17+i,25,3),dtype=np.uint8)
            path=self.root/f'{i}.png'; Image.fromarray(image).save(path)
            with Image.open(path) as im:
                pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            rows.append(dict(relative_path=path.name,label=str(i%2),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_sha256=pixel))
        self.rows=pd.DataFrame(rows)
        self.engine=FeatureEngine(self.root,self.root/'cache','manifest-one',batch_size=2)

    def tearDown(self): self.tmp.cleanup()

    def test_bounded_batches_cover_every_image_once(self):
        batches=list(iter_batches(self.rows,self.root,2))
        self.assertEqual([len(b) for b in batches],[2,2,1])
        self.assertEqual(pd.concat(batches).relative_path.tolist(),self.rows.relative_path.tolist())

    def test_vgg_extraction_never_passes_entire_dataset_to_model(self):
        calls=[]
        def recording_model(batch,training=False):
            calls.append(batch.shape)
            self.assertFalse(training)
            self.assertEqual(batch.dtype,np.float32)
            return np.tile(batch.mean(axis=(1,2,3))[:,None],(1,512))
        # Exercise the actual extraction/chunking path without downloading TensorFlow weights.
        self.engine._vgg=(recording_model,lambda batch:batch)
        output=self.engine.extract(self.rows,'vgg16',progress=False)
        self.assertEqual([shape[0] for shape in calls],[2,2,1])
        self.assertTrue(all(shape[1:]==(224,224,3) for shape in calls))
        self.assertEqual(output.shape,(5,512))

    def test_scalar_feature_shapes_and_finite_outputs(self):
        image=np.random.default_rng(42).integers(0,256,(128,128,3),dtype=np.uint8)
        for name in FEATURE_NAMES[:-1]:
            with self.subTest(name=name):
                v=descriptor(image,name)
                self.assertEqual(v.shape,(DIMENSIONS[name],)); self.assertTrue(np.isfinite(v).all())

    def test_cache_identity_changes_with_order_manifest_and_source_parameters(self):
        first=self.engine.identity(self.rows,'hsv')
        order=self.engine.identity(self.rows.iloc[::-1],'hsv')
        other=FeatureEngine(self.root,self.root/'cache','manifest-two',2).identity(self.rows,'hsv')
        self.assertNotEqual(json_bytes(first),json_bytes(order)); self.assertNotEqual(json_bytes(first),json_bytes(other))
        changed=json.loads(json_bytes(first)); changed['parameters']['bins']=[4,4,4]
        self.assertNotEqual(json_bytes(first),json_bytes(changed))

    def test_cache_payload_tampering_reextracts_original_features(self):
        expected,key=self.engine.get(self.rows,'hsv',force=True)
        path=self.root/'cache'/f'{key}.npy'
        with path.open('wb') as handle: np.save(handle,np.zeros_like(expected))
        recovered,new_key=self.engine.get(self.rows,'hsv')
        self.assertEqual(key,new_key); np.testing.assert_array_equal(expected,recovered)
        reordered,_=self.engine.get(self.rows.iloc[::-1],'hsv')
        np.testing.assert_array_equal(expected[::-1],reordered)

    def test_scaler_does_not_fit_validation_rows(self):
        train=np.array([[1.,2.],[2.,3.],[3.,4.],[4.,5.]])
        pipe=model(.1).fit(train,['a','a','b','b'])
        before=pipe.named_steps['standardscaler'].mean_.copy()
        pipe.predict(np.array([[1e9,-1e9]]))
        np.testing.assert_array_equal(before,train.mean(axis=0))
        np.testing.assert_array_equal(before,pipe.named_steps['standardscaler'].mean_)

    def test_interrupted_cv_checkpoint_is_refitted(self):
        experiment=Experiment(Config(quick=True,n_jobs=1))
        experiment.features=['moments']; experiment.c_values=[0.01]
        experiment.classes=['a','b']; experiment.out=self.root/'results'
        experiment.run_id='test-run'; experiment.feature_keys={'moments':'test-features'}
        frame=pd.DataFrame({'relative_path':[f'{i}.png' for i in range(6)],
                            'label':['a']*3+['b']*3,'sha256':['fixed']*6})
        X={'moments':np.array([[0.],[.1],[.2],[9.],[9.1],[9.2]])}
        folds=[(0,[1,2,4,5],[0,3]),(1,[0,2,3,5],[1,4])]
        first,_=experiment._search(frame,X,folds,'resume_test')
        checkpoint=experiment.out/'cv_runs/resume_test/moments_C0.01_fold0.json'
        checkpoint.write_text('{interrupted',encoding='utf-8')
        second,_=experiment._search(frame,X,folds,'resume_test')
        np.testing.assert_array_equal(first.macro_f1,second.macro_f1)
        data=json.loads(checkpoint.read_text())
        self.assertIn('result_sha256',data)


if __name__=='__main__': unittest.main()
