"""Full byte/pixel/dHash audit and transitive duplicate-component split."""
import argparse, hashlib, random
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageOps
from .common import *
def audit(root=DATA, out=ART, distance=4):
    rows=[]; broken=[]; counts=Counter(); parent=[]; buckets=defaultdict(list); thumbnails=[]
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    exact={}; pixels={}; near_pairs=0
    for label in CLASSES:
        for p in sorted((root/label).rglob('*')):
            if not p.is_file(): continue
            counts[label]+=1
            try:
                with Image.open(p) as im:
                    im.load(); im=ImageOps.exif_transpose(im).convert('RGB')
                    pix=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                    gray=np.asarray(im.convert('L').resize((9,8)),dtype=np.int16)
                    h=int(''.join('1' if x else '0' for x in (gray[:,1:]>gray[:,:-1]).flat),2)
                    size=list(im.size); thumb=np.asarray(im.convert('L').resize((32,32)),dtype=np.float32)/255.
                sha=hashlib.sha256(p.read_bytes()).hexdigest(); i=len(rows); parent.append(i)
                for table,key in [(exact,sha),(pixels,pix)]:
                    if key in table: union(i,table[key])
                    else: table[key]=i
                # Five disjoint chunks guarantee a shared chunk for Hamming distance <=4.
                candidates=set()
                for k in range(5): candidates.update(buckets[(k,(h>>(k*13))&8191)])
                for j in candidates:
                    if (h^int(rows[j]['dhash'],16)).bit_count()<=distance and float(np.abs(thumb-thumbnails[j]).mean())<=.025:
                        union(i,j); near_pairs+=1
                for k in range(5): buckets[(k,(h>>(k*13))&8191)].append(i)
                thumbnails.append(thumb)
                rows.append(dict(path=p.relative_to(root).as_posix(),label=label,sha256=sha,pixel_hash=pix,dhash=f'{h:016x}',size=size))
            except (OSError,ValueError,Image.DecompressionBombError) as e: broken.append(dict(path=p.relative_to(root).as_posix(),error=str(e)))
    groups=defaultdict(list)
    for i,row in enumerate(rows): groups[find(i)].append(row)
    conflicts=[]
    for key,items in groups.items():
        conflict=len({x['label'] for x in items})>1
        if conflict: conflicts.append([x['path'] for x in items])
        for row in items: row.update(group=f'g{key:06}',excluded=conflict)
    report=dict(total=sum(counts.values()),valid=len(rows),class_counts=dict(counts),broken=broken,
        byte_duplicate_excess=len(rows)-len(exact),pixel_duplicate_excess=len(rows)-len(pixels),near_pairs=near_pairs,
        duplicate_groups=sum(len(x)>1 for x in groups.values()),largest_group=max(map(len,groups.values()),default=0),
        conflicting_groups=conflicts,excluded_count=sum(r['excluded'] for r in rows),conflicting_group_count=len(conflicts),hash_method='64-bit dHash <=4 AND 32x32 grayscale MAE <=0.025; transitive components; heuristic, not patient identity',
        official_test_recoverable=False,patient_ids_available=False,rows=rows)
    save(out/'audit.json',report); return report

def split(report, out=ART, seed=42):
    rng=random.Random(seed); grouped=defaultdict(list)
    for row in report['rows']:
        if not row['excluded']: grouped[row['group']].append(row)
    parts={k:[] for k in ['train','selection','calibration','threshold','test']}
    fractions=dict(train=.60,selection=.10,calibration=.075,threshold=.075,test=.15)
    for label in CLASSES:
        gs=[v for v in grouped.values() if v[0]['label']==label]; rng.shuffle(gs); gs.sort(key=len,reverse=True)
        total=sum(map(len,gs)); used=Counter()
        for g in gs:
            dest=max(parts,key=lambda k: fractions[k]*total-used[k])
            parts[dest].extend(g); used[dest]+=len(g)
    for name,items in parts.items():
        if set(x['label'] for x in items)!=set(CLASSES): raise ValueError(f'{name}: insufficient independent groups for all classes')
    manifest=dict(protocol='custom-image-group-split-v1',seed=seed,patient_level=False,official_test=False,parts=parts,
                  audit_fingerprint=hashlib.sha256(json.dumps(report['rows'],sort_keys=True).encode()).hexdigest())
    save(out/'manifest.json',manifest); return manifest
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=DATA); p.add_argument('--out',type=Path,default=ART); a=p.parse_args()
    r=audit(a.data,a.out); m=split(r,a.out); print({k:v for k,v in r.items() if k not in ['rows','conflicting_groups']}); print({k:len(v) for k,v in m['parts'].items()})

