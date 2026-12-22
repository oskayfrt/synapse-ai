"""Prepare the user's Colab upload and import only validated training artifacts."""
import argparse,hashlib,io,json,re,shutil,tempfile,textwrap,zipfile,inspect
from pathlib import Path
from .common import ROOT,ART,CLASSES,read,save
OUTPUT=ROOT/'output'/'colab'

from .balanced import notebook


def prepare():
    from .balanced import DATASET, package_dataset
    from .train import verify_manifest
    verify_manifest()
    print(package_dataset(DATASET / 'images', DATASET / 'artifacts'))


def import_results(archive,run_names):
    import torch
    from .models import build
    allowed=re.compile(r'artifacts/runs/([a-z0-9_-]+)/(model\.pt|result\.json|predictions\.json)$')
    expected_manifest=(ART/'manifest.json').read_bytes(); manifest_hash=hashlib.sha256(expected_manifest).hexdigest()
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        if len({i.filename for i in entries})!=len(entries): raise ValueError('Duplicate archive entries')
        if sum(i.file_size for i in entries)>4_000_000_000: raise ValueError('Archive too large')
        for i in entries:
            if i.filename!='artifacts/manifest.json' and not allowed.fullmatch(i.filename): raise ValueError(f'Unexpected archive entry: {i.filename}')
        if z.read('artifacts/manifest.json')!=expected_manifest: raise ValueError('Manifest differs from the local audited dataset')
        names=sorted({allowed.fullmatch(i.filename).group(1) for i in entries if allowed.fullmatch(i.filename)})
        if not names: raise ValueError('No completed training runs in archive')
        if not set(run_names)<=set(names): raise ValueError(f'Requested runs missing. Available: {names}')
        ART.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ART,prefix='import-') as tmp:
            staged=[]
            for name in names:
                folder=Path(tmp)/name;folder.mkdir()
                for filename in ['model.pt','result.json','predictions.json']:
                    (folder/filename).write_bytes(z.read(f'artifacts/runs/{name}/{filename}'))
                result=read(folder/'result.json'); cfg=result['config']
                if result['smoke'] or cfg['manifest_sha256']!=manifest_hash or cfg['classes']!=CLASSES: raise ValueError('Invalid run metadata')
                if cfg['name'] not in ['resnet18','densenet121'] or name!=f"{cfg['name']}-{cfg['variant']}-{cfg['seed']}": raise ValueError('Run name mismatch')
                if hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()!=result['checkpoint_sha256']: raise ValueError('Checkpoint hash mismatch')
                ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
                if not ck.get('trained') or ck.get('smoke') or ck['config']!=cfg: raise ValueError('Invalid checkpoint metadata')
                if cfg.get('no_pretrained') or not cfg.get('pretrained'): raise ValueError('Research run must use ImageNet pretraining')
                target=next(t for t in cfg['thresholds'] if t['target']==.95)
                if not target['achieved'] or target['threshold'] is None: raise ValueError('No valid tumor decision threshold')
                build(cfg['name'],False).load_state_dict(ck['state_dict'],strict=True)
                dest=ART/'runs'/name
                if dest.exists():
                    if not (dest/'model.pt').exists() or hashlib.sha256((dest/'model.pt').read_bytes()).hexdigest()!=result['checkpoint_sha256']:
                        raise ValueError(f'Existing run differs: {name}; not overwritten')
                staged.append((name,folder,dest,cfg))
            # All runs have passed validation before any model is activated.
            selected={}
            for name,folder,dest,cfg in staged:
                if not dest.exists():
                    dest.parent.mkdir(parents=True,exist_ok=True); shutil.copytree(folder,dest)
                if name in run_names:
                    if cfg['name'] in selected: raise ValueError('Choose one run per architecture')
                    selected[cfg['name']]=name
            for architecture,name in selected.items():
                save(ART/f'{architecture}.json',dict(checkpoint=f'runs/{name}/model.pt',version=f'colab-{name}'))
            print('Imported:',', '.join(names));print('Activated:',selected)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True);sub.add_parser('prepare')
    imp=sub.add_parser('import');imp.add_argument('archive',type=Path);imp.add_argument('--runs',nargs='+',default=['resnet18-baseline-42','densenet121-baseline-42'])
    a=p.parse_args()
    if a.action=='prepare': prepare()
    else: import_results(a.archive,a.runs)
if __name__=='__main__': main()
