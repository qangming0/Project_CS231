from pathlib import Path
import ast
import base64
import hashlib
import io
import importlib.util
import json
import lzma
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared_features import descriptor, FeatureEngine, sha_file
from svm_protocol import load_protocol, verify_fold_table


class FeatureTests(unittest.TestCase):
    def test_solid_hsv_colors_have_expected_joint_bins(self):
        cases = [([255, 0, 0], (0, 7, 7)), ([0, 255, 0], (2, 7, 7)),
                 ([0, 0, 255], (5, 7, 7)), ([0, 0, 0], (0, 0, 0))]
        for color, index in cases:
            with self.subTest(color=color):
                expected = np.zeros((8, 8, 8), np.float32)
                expected[index] = 1
                image = np.full((31, 79, 3), color, np.uint8)
                np.testing.assert_array_equal(descriptor(image, 'hsv'), expected.ravel())

    def test_feature_dimensions_finiteness_and_l2(self):
        image = np.random.default_rng(42).integers(0, 256, (29, 173, 3), dtype=np.uint8)
        for feature, dimension in [('log', 256), ('hog', 8100), ('hsv', 512)]:
            with self.subTest(feature=feature):
                vector = descriptor(image, feature)
                self.assertEqual(vector.shape, (dimension,))
                self.assertTrue(np.isfinite(vector).all())
                self.assertEqual(vector.dtype, np.float32)
                self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)
        flat = np.zeros((25, 61, 3), np.uint8)
        self.assertFalse(descriptor(flat, 'log').any())
        self.assertFalse(descriptor(flat, 'hog').any())

    def test_cache_corruption_is_reextracted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / 'logo.png'
            Image.new('RGB', (51, 29), 'red').save(image)
            with Image.open(image) as opened:
                pixel_hash = hashlib.sha256(str(opened.size).encode() + opened.tobytes()).hexdigest()
            frame = pd.DataFrame([dict(relative_path=image.name, label='logo', sha256=sha_file(image),
                                       pixel_sha256=pixel_hash)])
            engine = FeatureEngine(root, root / 'cache', 'test-manifest')
            expected, key = engine.get(frame, 'hsv')
            np.save(engine.cache_dir / f'{key}.npy', np.ones_like(expected))
            restored, _ = engine.get(frame, 'hsv')
            np.testing.assert_array_equal(expected, restored)


class ProtocolTests(unittest.TestCase):
    def test_original_audit_and_group_folds(self):
        protocol = load_protocol(ROOT / 'protocol')
        self.assertEqual(len(protocol['development']), 1970)
        self.assertEqual(len(protocol['test']), 2000)
        self.assertEqual([len(v) for _, _, v in protocol['final_folds']], [394, 392, 394, 396, 394])
        self.assertEqual(protocol['development'].label.nunique(), 40)

    def test_rejects_group_leakage(self):
        dev = pd.DataFrame({'relative_path': ['a', 'b', 'c', 'd'],
                            'label': ['x'] * 4, 'group_id': ['g', 'g', 'h', 'h']})
        rows = [dict(**row.to_dict(), fold=f,
                     partition='validation' if i % 2 == f else 'train')
                for f in [0, 1] for i, row in dev.iterrows()]
        with self.assertRaisesRegex(ValueError, 'group leakage'):
            verify_fold_table(pd.DataFrame(rows), dev, 2)


class PublishedResultTests(unittest.TestCase):
    def test_full_cv_and_saved_test_metrics(self):
        results = ROOT / 'results'
        status = json.loads((results / 'run_status.json').read_text(encoding='utf-8'))
        self.assertEqual(status['status'], 'complete')
        self.assertFalse(status['quick_test_only'])
        detail = pd.read_csv(results / 'svm_cv_per_fold.csv')
        self.assertEqual(len(detail), 105)
        self.assertTrue(detail.groupby(['feature', 'params']).size().eq(5).all())
        summary = pd.read_csv(results / 'svm_test_summary.csv')
        self.assertEqual(set(summary.feature), {'log', 'hog', 'hsv'})
        selection = sha_file(results / 'selection_before_test.json')
        for row in summary.itertuples():
            predictions = pd.read_csv(results / f'test_predictions_{row.model}.csv')
            self.assertEqual(len(predictions), 2000)
            self.assertTrue(predictions.relative_path.is_unique)
            self.assertTrue(predictions.label.value_counts().eq(50).all())
            self.assertTrue(predictions.selection_sha256.eq(selection).all())
            self.assertAlmostEqual(accuracy_score(predictions.label, predictions.predicted), row.accuracy, places=12)
            self.assertAlmostEqual(f1_score(predictions.label, predictions.predicted, average='macro'), row.macro_f1, places=12)
            saved = pd.read_csv(results / f'confusion_{row.model}.csv', index_col=0)
            np.testing.assert_array_equal(saved.to_numpy(), confusion_matrix(
                predictions.label, predictions.predicted, labels=saved.index.tolist()))
        replay = json.loads((results / 'uncached_replay.json').read_text(encoding='utf-8'))
        self.assertEqual(len(replay), 3)
        self.assertTrue(all(r['feature_allclose'] and r['changed_predictions'] == 0 for r in replay))

    def test_original_source_and_refactored_code(self):
        identity = json.loads((ROOT / 'results/run_identity.json').read_text(encoding='utf-8'))
        snapshot = ROOT / 'results/source_snapshot'
        for filename, digest in identity['code'].items():
            self.assertEqual(sha_file(snapshot / filename), digest, filename)

        class WithoutDocstrings(ast.NodeTransformer):
            def generic_visit(self, node):
                super().generic_visit(node)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                        node.body.pop(0)
                return node

        for name in ['svm_run.py', 'svm_protocol.py']:
            def normalized(path):
                return ast.dump(WithoutDocstrings().visit(ast.parse(path.read_text(encoding='utf-8'))))
            self.assertEqual(normalized(ROOT / name), normalized(snapshot / name), name)
        spec = importlib.util.spec_from_file_location('original_features', snapshot / 'shared_features.py')
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        rng = np.random.default_rng(42)
        images = [rng.integers(0, 256, shape, dtype=np.uint8)
                  for shape in [(1, 140, 3), (185, 1, 3), (3, 2, 3), (128, 128, 3), (29, 173, 3)]]
        images += [np.full((31, 79, 3), color, np.uint8)
                   for color in [[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]]]
        for image in images:
            for feature in ['log', 'hog', 'hsv']:
                np.testing.assert_array_equal(descriptor(image, feature), original.descriptor(image, feature))

    def test_notebook_is_portable_under_one_megabyte(self):
        path = ROOT / '2_SVM.ipynb'
        self.assertLess(path.stat().st_size, 1_000_000)
        notebook = json.loads(path.read_text(encoding='utf-8'))
        sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        self.assertLess(sum(len(s.encode('utf-8')) for s in sources), 1_000_000)
        self.assertIn('QUICK_TEST = False', ''.join(sources))
        self.assertFalse(notebook['metadata']['svm_log_hog_hsv']['code_hidden_in_payload'])
        self.assertTrue(all(not c['outputs'] and c['execution_count'] is None
                            for c in notebook['cells'] if c['cell_type'] == 'code'))
        assembled = {}
        for source in sources:
            if source.startswith('%%writefile'):
                header, body = source.split('\n', 1)
                filename = header.rsplit('/', 1)[-1].rstrip('"')
                assembled[filename] = assembled.get(filename, '') + body
            else:
                ast.parse(source)
        for name in ['shared_features.py', 'svm_protocol.py', 'svm_run.py']:
            self.assertEqual(assembled[name], (ROOT / name).read_text(encoding='utf-8'))
        source = next(s for s in sources if s.startswith('PROTOCOL_DATA ='))
        node = next(x for x in ast.parse(source).body if isinstance(x, ast.Assign) and any(
            isinstance(y, ast.Name) and y.id == 'PROTOCOL_DATA' for y in x.targets))
        payload = base64.b64decode(ast.literal_eval(node.value))
        self.assertEqual(hashlib.sha256(payload).hexdigest(), notebook['metadata']['svm_log_hog_hsv']['protocol_sha256'])
        with zipfile.ZipFile(io.BytesIO(lzma.decompress(payload))) as archive:
            self.assertIsNone(archive.testzip())
            self.assertTrue(all(name.startswith('protocol/') and not name.endswith('.py') for name in archive.namelist()))
            for item in (ROOT / 'protocol').iterdir():
                self.assertEqual(archive.read('protocol/' + item.name), item.read_bytes())

    def test_package_checksums(self):
        entries = (ROOT / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines()
        self.assertGreater(len(entries), 30)
        for entry in entries:
            digest, relative = entry.split('  ', 1)
            self.assertEqual(sha_file(ROOT / relative), digest, relative)


if __name__ == '__main__':
    unittest.main()
