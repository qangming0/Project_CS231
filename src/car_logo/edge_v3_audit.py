"""Independent VLR-40 scan and controlled perceptual screening, not a classifier."""
from pathlib import Path
from hashlib import sha256
from itertools import combinations
from io import StringIO
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .audit import compute_dhash


def write_locked(path, payload):
    """Never silently change an existing manifest or its audit inputs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Frozen file differs: {path}. Use a new version directory.')
    else:
        with path.open('xb') as handle:
            handle.write(payload)


def verify_locked_table(path, frame):
    """Compare every stable field; historical absolute paths are not image identity."""
    identity = frame.drop(columns='path', errors='ignore')
    if path.exists():
        saved = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns='path', errors='ignore')
        current = pd.read_csv(StringIO(identity.to_csv(index=False)), dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(saved, current, check_exact=True)
    else:
        write_locked(path, identity.to_csv(index=False).encode())


def runtime_paths(frame, data_root):
    """Attach image locations in memory, never read the historical path column."""
    return frame.assign(path=frame.relative_path.map(lambda relative: str(data_root / relative)))


def phash(image):
    gray = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    block = cv2.dct(gray)[:8, :8].ravel()
    bits = block > np.median(block[1:])
    bits[0] = False  # DC is excluded from threshold and distance.
    return sum(int(b) << i for i, b in enumerate(bits))


def scan_originals(data_root):
    rows = []
    for split in ('train', 'test'):
        for path in sorted((data_root / split).rglob('*')):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
                continue
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert('RGB')
                image.load()  # Corrupt files fail here; no silent dropping.
                rows.append(dict(relative_path=path.relative_to(data_root).as_posix(),
                    label=path.parent.name, source_split=split,
                    width=image.width, height=image.height,
                    sha256=sha256(path.read_bytes()).hexdigest(),
                    pixel_sha256=sha256(str(image.size).encode()+image.tobytes()).hexdigest(),
                    dhash=f'{compute_dhash(image):016x}', phash=f'{phash(image):016x}'))
    frame = pd.DataFrame(rows)
    assert len(frame) == 4000 and frame.relative_path.is_unique
    assert frame.label.nunique() == 40
    assert frame.groupby(['source_split', 'label']).size().eq(50).all()
    for col in ('sha256', 'pixel_sha256'):
        conflicts = frame.groupby(col).label.nunique()
        if conflicts.max() > 1:
            raise ValueError(f'Conflicting exact labels: {col}; preserve sources and review')
    return frame


def screen_pairs(raw, dhash_limit=5, phash_limit=6):
    dh = np.array([int(x,16) for x in raw.dhash], dtype=np.uint64)
    ph = np.array([int(x,16) for x in raw.phash], dtype=np.uint64)
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    rows = []
    for i in range(len(raw)-1):
        dd = lut[np.bitwise_xor(dh[i],dh[i+1:]).view(np.uint8).reshape(-1,8)].sum(1)
        pdist = lut[np.bitwise_xor(ph[i],ph[i+1:]).view(np.uint8).reshape(-1,8)].sum(1)
        # All pairs, including same-class test-test, are screened; no pair cap.
        for offset in np.flatnonzero((dd <= dhash_limit) | (pdist <= phash_limit)):
            j = i+1+int(offset)
            a,b = raw.iloc[i],raw.iloc[j]
            rows.append(dict(relative_a=a.relative_path, relative_b=b.relative_path,
                             dhash_distance=int(dd[offset]), phash_distance=int(pdist[offset]),
                             same_label=a.label==b.label, split_pair='-'.join(sorted([a.source_split,b.source_split]))))
    # Include hash equality even if a perceptual implementation were to miss it.
    pairs = {(r['relative_a'],r['relative_b']):r for r in rows}
    for col in ('sha256','pixel_sha256'):
        for _,group in raw.groupby(col):
            for a,b in combinations(group.itertuples(),2):
                key=tuple(sorted((a.relative_path,b.relative_path)))
                if key not in pairs:
                    pairs[key]=dict(relative_a=key[0],relative_b=key[1],
                        dhash_distance=(int(a.dhash,16)^int(b.dhash,16)).bit_count(),
                        phash_distance=(int(a.phash,16)^int(b.phash,16)).bit_count(),
                        same_label=a.label==b.label,split_pair='-'.join(sorted([a.source_split,b.source_split])))
    return pd.DataFrame(pairs.values()).sort_values(['relative_a','relative_b']).reset_index(drop=True)


def make_audit(raw, candidates, project, out):
    """Apply identity-bound decisions; candidates without review remain unresolved."""
    previous=pd.read_csv(project/'edge_knn_results/cs231_v2/audit.csv',keep_default_na=False)
    overrides=pd.read_csv(project/'configs/vlr40_edge_audit_v3.csv',keep_default_na=False)
    lookup=raw.set_index('relative_path')
    old={tuple(sorted((r.relative_a,r.relative_b))):r._asdict() for r in previous.itertuples(index=False)}
    updates={tuple(sorted((r.relative_a,r.relative_b))):r._asdict() for r in overrides.itertuples(index=False)}
    pairs={tuple(sorted((r.relative_a,r.relative_b))) for r in candidates.itertuples()} | set(old) | set(updates)
    records=[]
    for a,b in sorted(pairs):
        left,right=lookup.loc[a],lookup.loc[b]
        item=updates.get((a,b),old.get((a,b)))
        if item:
            # Decision identity cannot silently attach to changed source pixels.
            assert item['sha256_a']==left.sha256 and item['sha256_b']==right.sha256
            relation=item['relation'];reason=item['reason'];method=item['reviewer']
        else:
            relation='uncertain'; reason='New perceptual candidate; visual confirmation not yet completed.'; method='screening_only'
        if left.sha256==right.sha256 or left.pixel_sha256==right.pixel_sha256:
            relation='exact_duplicate';reason='Recomputed file/pixel hashes equal, including decoded size.';method='exact_hash'
        record=dict(relative_a=a,relative_b=b,relation=relation,reason=reason,reviewer=method,
                    dhash_distance=(int(left.dhash,16)^int(right.dhash,16)).bit_count(),
                    phash_distance=(int(left.phash,16)^int(right.phash,16)).bit_count(),
                    evidence=f'audit_evidence/{sha256((a+"|"+b).encode()).hexdigest()[:16]}.png')
        for side,row in [('a',left),('b',right)]:
            for col in ['label','source_split','width','height','sha256','pixel_sha256']:
                record[f'{col}_{side}']=row[col]
        records.append(record)
    return pd.DataFrame(records)


def make_manifest(raw, decisions, project, out):
    # Groups are explicit dependencies/precautions, not a claim of duplicate identity.
    def graph():
        parent={p:p for p in raw.relative_path}
        def root(p):
            while parent[p]!=p:
                parent[p]=parent[parent[p]];p=parent[p]
            return p
        def union(a,b):
            x,y=root(a),root(b);parent[max(x,y)]=min(x,y)
        return root,union
    er,eu=graph();fr,fu=graph();gr,gu=graph();br,bu=graph()
    for r in decisions.itertuples():
        if r.relation=='exact_duplicate':eu(r.relative_a,r.relative_b)
        if r.relation in ('exact_duplicate','near_duplicate'):fu(r.relative_a,r.relative_b)
        if r.relation!='distinct':
            bu(r.relative_a,r.relative_b)  # Bootstrap dependency groups include test.
            if r.source_split_a==r.source_split_b=='train':gu(r.relative_a,r.relative_b)
    raw=raw.assign(exact_id=raw.relative_path.map(er),family_id=raw.relative_path.map(fr),
                   group_id=raw.relative_path.map(gr),bootstrap_group=raw.relative_path.map(br))
    reasons={}
    for _,g in raw.groupby('exact_id'):
        assert g.label.nunique()==1
        train=sorted(g.loc[g.source_split.eq('train'),'relative_path'])
        for p in (train if g.source_split.eq('test').any() else train[1:]):reasons[p]='exact_duplicate'
    test_families=set(raw.loc[raw.source_split.eq('test'),'family_id'])
    for r in raw[raw.source_split.eq('train')].itertuples():
        if r.family_id in test_families and r.relative_path not in reasons:reasons[r.relative_path]='confirmed_near_duplicate_with_test'
    raw=raw.assign(exclusion_reason=raw.relative_path.map(reasons).fillna(''))
    manifest=raw.loc[raw.exclusion_reason.eq('')].copy()
    manifest.loc[:, 'split']=np.where(manifest.source_split.eq('test'),'test','development')
    # Official test stays intact. CV assignments replace the v2 train/val holdout.
    assert manifest[manifest.source_split.eq('test')].shape[0]==2000
    for col in ('sha256','pixel_sha256'):
        assert manifest.groupby(col).source_split.nunique().max()==1
    previous=pd.read_csv(project/'edge_knn_results/cs231_v2/split_manifest.csv')
    before=set(previous.relative_path);after=set(manifest.relative_path)
    changes=pd.DataFrame([(p,'restored') for p in sorted(after-before)]+[(p,'excluded') for p in sorted(before-after)],columns=['relative_path','change'])
    decisions=decisions.assign(action=[
        'exclude_confirmed_development_copy' if r.relation in ('exact_duplicate','near_duplicate') and (r.relative_a in reasons or r.relative_b in reasons)
        else 'keep_group_for_CV' if r.source_split_a==r.source_split_b=='train' and r.relation!='distinct'
        else 'keep_unverified_report_limitation' if r.relation=='uncertain' else 'keep' for r in decisions.itertuples()])
    for name,frame in [('raw_metadata.csv',raw),('audit.csv',decisions),('split_manifest.csv',manifest),('manifest_changes_v2.csv',changes)]:
        verify_locked_table(out/name,frame)
    report=dict(raw_images=len(raw),retained=len(manifest),exclusions=pd.Series(reasons).value_counts().to_dict(),
                counts=manifest.split.value_counts().to_dict(),unresolved=int(decisions.relation.eq('uncertain').sum()),
                new_unreviewed=int(decisions.reviewer.eq('screening_only').sum()),
                manifest_sha256=sha256((out/'split_manifest.csv').read_bytes()).hexdigest(),
                source_sha256=sha256(raw[['relative_path','sha256','pixel_sha256']].to_csv(index=False).encode()).hexdigest())
    write_locked(out/'audit_summary.json',(json.dumps(report,indent=2)+'\n').encode())
    return manifest,decisions,report


def render_evidence(decisions,data_root,out):
    from PIL import ImageDraw
    folder=out/'audit_evidence';folder.mkdir(exist_ok=True)
    for r in decisions.itertuples():
        images=[]
        for relative in (r.relative_a,r.relative_b):
            with Image.open(data_root/relative) as opened:images.append(ImageOps.exif_transpose(opened).convert('RGB'))
        a,b=images
        canvas=Image.new('RGB',(a.width+b.width,max(a.height,b.height)+50),'white')
        canvas.paste(a,(0,50));canvas.paste(b,(a.width,50));draw=ImageDraw.Draw(canvas)
        draw.text((4,2),r.relative_a,fill='black');draw.text((a.width+4,2),r.relative_b,fill='black')
        draw.text((4,20),f'{r.relation} | dHash={r.dhash_distance}, pHash={r.phash_distance}',fill='black')
        destination=out/r.evidence
        if not destination.exists():canvas.save(destination)
