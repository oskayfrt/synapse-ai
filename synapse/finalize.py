"""Final fixed-protocol evaluation of saved DenseNet checkpoints; no training/tuning."""
import argparse,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from torch.utils.data import DataLoader
from .common import ART,CLASSES,read,save
from .models import build
from .train import Images,infer,verify_manifest
from .evaluation import metrics,bootstrap,paired

def validate_run(art,name,manifest_hash):
    folder=art/'runs'/name; r=read(folder/'result.json'); cfg=r['config']
    if r.get('smoke') or cfg.get('classes')!=CLASSES or cfg.get('manifest_sha256')!=manifest_hash:
        raise ValueError(f'Invalid run metadata: {name}')
    if cfg.get('name')!='densenet121' or name!=f"densenet121-{cfg['variant']}-{cfg['seed']}": raise ValueError('Run name mismatch')
    expected=dict(epochs=15,batch_size=16,lr=.0001,freeze=False,pretrained=True,temperature=1.)
    if any(cfg.get(k)!=v for k,v in expected.items()): raise ValueError('Training or calibration protocol differs')
    if cfg['variant']=='lr_earlystop' and (cfg.get('early_stopping_patience')!=4 or not cfg.get('scheduler')): raise ValueError('Candidate protocol differs')
    for target in [.9,.95,.99]:
        ts=[x for x in cfg['thresholds'] if x['target']==target]
        if len(ts)!=1 or not ts[0]['achieved'] or ts[0]['threshold'] is None: raise ValueError('Validation threshold missing')
    if hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()!=r['checkpoint_sha256']: raise ValueError('Checkpoint hash differs')
    ck=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    if not ck.get('trained') or ck.get('smoke') or ck['config']!=cfg: raise ValueError('Checkpoint configuration differs')
    return r,ck

def finalize(art=ART,seeds=(42,123,2026),device='cuda',repeats=1000):
    art=Path(art);torch.set_num_threads(2)
    manifest=verify_manifest(); rows=manifest['parts']['test']
    mh=hashlib.sha256((art/'manifest.json').read_bytes()).hexdigest()
    names=[f'densenet121-{variant}-{seed}' for seed in seeds for variant in ['baseline','lr_earlystop']]
    # Validate every checkpoint before evaluating any of them.
    for name in names: validate_run(art,name,mh)
    plan=dict(manifest_sha256=mh,seeds=list(seeds),methods=['baseline','lr_earlystop'],primary_target=.95,
              deployment_candidate='densenet121-lr_earlystop-42',selection_basis='validation only; seed 42 fixed before final test')
    lock=art/'final_evaluation_plan.json'
    if lock.exists() and read(lock)!=plan: raise ValueError('Final evaluation plan differs')
    save(lock,plan)
    y=np.array([CLASSES.index(r['label']) for r in rows]);groups=[r['group'] for r in rows];paths=[r['path'] for r in rows]
    loader=DataLoader(Images(rows),batch_size=16,shuffle=False,num_workers=0)
    probabilities={};thresholds={};summary=[]
    for name in names:
        print('\nTEST DEĞERLENDİRMESİ:',name,flush=True)
        folder=art/'runs'/name;r,ck=validate_run(art,name,mh);cfg=r['config']
        cache=folder/'predictions.json'
        if cache.exists():
            pred=read(cache)
            if pred['paths']!=paths or pred['groups']!=groups or pred['y']!=y.tolist(): raise ValueError('Cached test membership differs')
            p=np.array(pred['probabilities']);seconds=r.get('inference_seconds')
            print('Sabit checkpoint için mevcut test tahminleri kullanılıyor.',flush=True)
        else:
            model=build('densenet121',False).to(device);model.load_state_dict(ck['state_dict']);model.eval()
            z,actual,seconds=infer(model,loader,torch.device(device))
            if not np.array_equal(actual,y): raise ValueError('Test order mismatch')
            p=softmax(z/cfg['temperature'],axis=1);del model
            save(cache,dict(paths=paths,groups=groups,y=y.tolist(),probabilities=p.tolist()))
        if p.shape!=(len(y),4) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5): raise ValueError('Invalid test probabilities')
        probabilities[name]=p
        if not (folder/'pre_final_result.json').exists(): save(folder/'pre_final_result.json',r)
        r.update(evaluation_scope='final_test',evaluations=[],uncalibrated=metrics(y,p),fixed_threshold=metrics(y,p,.5))
        if seconds is not None:r.update(inference_seconds=seconds,inference_ms_per_image=seconds/len(y)*1000)
        for entry in cfg['thresholds']:
            t=entry['threshold'];m=metrics(y,p,t)
            item=dict(target=entry['target'],threshold=t,metrics=m)
            if entry['target']==.95:
                print('Birincil ölçüt için grup bootstrap güven aralıkları hesaplanıyor...',flush=True)
                item['ci']=bootstrap(y,p,t,groups,repeats,cfg['seed']);thresholds[name]=t
                summary.append(dict(name=name,accuracy=m['accuracy'],macro_f1=m['macro_f1'],fpr=m['fpr'],sensitivity=m['sensitivity'],ci=item['ci']))
            r['evaluations'].append(item)
        save(folder/'result.json',r)
    comparisons=[]
    for seed in seeds:
        a=f'densenet121-baseline-{seed}';b=f'densenet121-lr_earlystop-{seed}'
        comparison=paired(y,probabilities[a],probabilities[b],thresholds[a],thresholds[b],groups,repeats)
        comparison['fpr_difference_lr_minus_baseline_ci']=comparison.pop('fpr_difference_densenet_minus_resnet_ci')
        comparisons.append(dict(seed=seed,**comparison))
    save(art/'dense_method_test_comparison.json',dict(plan=plan,summary=summary,paired=comparisons,
        limitation='Single image-group cohort reused across seeds; seeds are not independent patient cohorts. External validation still needed.'))
    print('\nSON TEST SONUÇLARI - AYARLAR DEĞİŞTİRİLMEDİ',flush=True)
    for r in summary:
        print(r['name'],'| accuracy %',round(r['accuracy']*100,3),'| macro-F1',round(r['macro_f1'],4),
              '| FPR %',round(r['fpr']*100,3),'| duyarlılık %',round(r['sensitivity']*100,3),flush=True)
    archive=art.parent/'synapse-final-models.zip'
    export_names=list(names)
    if (art/'runs/resnet18-baseline-42/predictions.json').exists(): export_names.append('resnet18-baseline-42')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        z.write(art/'manifest.json','artifacts/manifest.json')
        for name in export_names:
            for filename in ['model.pt','result.json','predictions.json']:
                z.write(art/'runs'/name/filename,f'artifacts/runs/{name}/{filename}')
    print('PAKET HAZIR:',archive,flush=True)
    return archive

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--bootstrap',type=int,default=1000);a=p.parse_args()
    finalize(device=a.device,repeats=a.bootstrap)
