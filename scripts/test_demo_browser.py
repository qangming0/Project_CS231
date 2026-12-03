"""Exercise the real Streamlit UI: 5 dataset + 25 archived-web + fresh web uploads.

Optional dependency: playwright (and `python -m playwright install chromium`).
Start frontend.py separately; pass --url, --fresh-manifest and --output.
Images/checkpoints stay local; only a JSON result and screenshots are written.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1] / 'CS231_Demo_Compact'
METHODS = ['Edge-KNN Grayscale', 'Edge-KNN RGB + Alignment', 'LoG + SVM',
           'HOG + SVM', 'HSV + SVM', 'SimpleCNN', 'ResNet18']


def run(url, fresh_manifest, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT / 'data/web100/manifest.csv')
    official = pd.read_csv(ROOT / 'data/protocol/split_manifest.csv')
    official = official[official.split.eq('test')]
    cases = []
    for label in ['Abarth', 'Audi', 'BMW', 'Toyota', 'Volvo']:
        row = official[official.label.eq(label)].iloc[0]
        cases.append(dict(origin='Official test', label=label, filename=row.relative_path, source_url='VLR-40 official test'))
    for label in sorted(manifest.label.unique())[:25]:
        row = manifest[manifest.label.eq(label)].iloc[0]
        cases.append(dict(origin='Web 100', label=label, filename=row.filename,
                          source_url=row.source_url, image_url=row.image_url))
    if fresh_manifest:
        for row in json.loads(fresh_manifest.read_text()):
            cases.append(dict(row, origin='Tải ảnh lên', filename=Path(row['path']).name))
    records = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={'width':1440, 'height':1000})
        def settle():
            page.wait_for_timeout(250)
            page.wait_for_function("document.querySelector('[data-testid=stApp]')?.getAttribute('data-test-script-state') === 'notRunning'", timeout=45000)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.goto(url)
        page.get_by_role('heading', name='So sánh dự đoán', exact=True).wait_for(timeout=45000)
        for method in METHODS:
            button = page.get_by_role('button', name=method, exact=True)
            if button.get_attribute('aria-pressed') != 'true':
                button.click()
                settle()
        for i, case in enumerate(cases, 1):
            start = perf_counter()
            try:
                radio = page.get_by_role('radio', name=case['origin'], exact=True)
                if not radio.is_checked():
                    page.get_by_role('radiogroup', name='Nguồn ảnh', exact=True).get_by_text(case['origin'], exact=True).click()
                    settle()
                if case['origin'] == 'Tải ảnh lên':
                    page.locator('input[type=file]').set_input_files(case['path'])
                else:
                    combo = page.get_by_role('combobox', name='Hãng thật', exact=True)
                    if combo.input_value() != case['label']:
                        combo.fill(case['label'])
                        page.get_by_role('option', name=case['label'], exact=True).click()
                page.get_by_text(Path(case['filename']).name+'  ·', exact=False).wait_for(timeout=45000)
                settle()
                page.wait_for_function("document.querySelectorAll('.resultline').length === 7", timeout=45000)
                lines = page.locator('.resultline').evaluate_all('nodes => nodes.map(n => n.innerText)')
                exceptions = page.locator('[data-testid=stException]').all_inner_texts()
                alerts = page.locator('[data-testid=stAlert]').all_inner_texts()
                assert not exceptions, exceptions
                assert not any('Không thể xử lý dữ liệu' in a for a in alerts), alerts
                assert len(lines) == 7, lines
                record = dict(case, number=i, status='PASS', results=lines,
                              seconds=round(perf_counter()-start,3), alerts=alerts)
                if i in (1,5,6,30,len(cases)):
                    page.screenshot(path=str(output/f'case_{i:02d}.png'), full_page=True)
            except Exception as e:
                record = dict(case, number=i, status='FAIL', error=str(e),
                              body=page.locator('body').inner_text()[-5000:])
                page.screenshot(path=str(output/f'case_{i:02d}_FAIL.png'), full_page=True)
            records.append(record)
            print(i,case['origin'],case['label'],record['status'],flush=True)
            (output/'browser_results.json').write_text(json.dumps(dict(cases=records,page_errors=errors),ensure_ascii=False,indent=2))
        browser.close()
    assert all(r['status']=='PASS' for r in records), 'Some image cases failed; inspect browser_results.json'
    assert not errors, errors


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8513')
    parser.add_argument('--fresh-manifest',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.url,args.fresh_manifest,args.output)
