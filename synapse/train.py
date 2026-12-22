"""Reproducible training; selection/calibration/threshold/test are disjoint."""
import argparse,copy,hashlib,platform,random,time,os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from .common import *
from .models import build,transform
from .evaluation import temperature,threshold,metrics,bootstrap
class Images(Dataset):
    def __init__(self,rows,augment=False): self.rows=rows; self.tf=transform(augment)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        row=self.rows[i]
        with Image.open(DATA/row['path']) as im: x=self.tf(im)
        return x,CLASSES.index(row['label'])

def infer(model,loader,device):
    model.eval(); logits=[]; ys=[]
    if device.type=='cuda': torch.cuda.synchronize()
    started=time.perf_counter()
    with torch.no_grad():
        for x,y in loader: logits.append(model(x.to(device)).cpu()); ys.append(y)
    if device.type=='cuda': torch.cuda.synchronize()
    return torch.cat(logits).numpy(),torch.cat(ys).numpy(),time.perf_counter()-started

def run(args,name,seed,variant):
    os.environ.setdefault('TORCH_HOME',str(ART/'torch-cache'))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
    manifest=load_manifest(); parts=manifest['parts']; smoke=args.smoke
    validation_only=getattr(args,'validation_only',False)
    # Smoke uses real train/validation images, never the final test.
    if smoke:
        parts={k:sum(([r for r in rows if r['label']==c][:2] for c in CLASSES),[]) for k,rows in parts.items()}
    device=torch.device(args.device)
    output=ART/('smoke' if smoke else 'runs')/f'{name}-{variant}-{seed}'
    output.mkdir(parents=True,exist_ok=True)
    manifest_hash=hashlib.sha256((ART/'manifest.json').read_bytes()).hexdigest()
    signature=dict(name=name,seed=seed,variant=variant,manifest=manifest_hash,
                   lr=args.lr,batch_size=args.batch_size,freeze=args.freeze,pretrained=not args.no_pretrained)
    robust=variant=='robust'
    if (robust or name=='efficientnet_b3') and not (validation_only or smoke):
        raise ValueError('V2 experiments require --validation-only')
    augment=variant=='augmentation'; weighted=variant=='class_weights'; calibrated=robust or variant=='temperature'
    loaders={k:DataLoader(Images(v,('robust' if robust else augment) if k=='train' else False),batch_size=args.batch_size,shuffle=k=='train',num_workers=0) for k,v in parts.items() if not((smoke or validation_only) and k=='test')}
    model=build(name,pretrained=not args.no_pretrained).to(device)
    if args.freeze:
        for p in model.parameters(): p.requires_grad=False
        head=model.fc if name=='resnet18' else model.classifier
        for p in head.parameters(): p.requires_grad=True
    weights=None
    if weighted:
        counts=np.bincount([CLASSES.index(r['label']) for r in parts['train']],minlength=4)
        weights=torch.tensor(counts.sum()/(4*counts),dtype=torch.float32,device=device)
    lossfn=torch.nn.CrossEntropyLoss(weight=weights); optim=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,factor=.5,patience=2) if robust else None
    best=float('inf'); history=[]; state=None; first_epoch=0; previous_seconds=0.
    progress=output/'progress.pt'
    if getattr(args,'resume',False) and progress.exists():
        saved=torch.load(progress,map_location='cpu',weights_only=True)
        if saved['signature']!=signature: raise ValueError('Resume configuration or manifest differs')
        model.load_state_dict(saved['model']); optim.load_state_dict(saved['optimizer'])
        if scheduler: scheduler.load_state_dict(saved['scheduler'])
        best=saved['best']; state=saved['best_state']; history=saved['history']; first_epoch=saved['epoch']+1
        random.setstate(saved['random']); np.random.set_state(('MT19937',np.array(saved['numpy'],dtype=np.uint32),saved['numpy_pos'],saved['numpy_gauss'],saved['numpy_cached']))
        torch.set_rng_state(saved['torch_rng'])
        if device.type=='cuda' and saved['cuda_rng']: torch.cuda.set_rng_state_all(saved['cuda_rng'])
        previous_seconds=saved['training_seconds']
        print(f'Resuming {name} / seed {seed}: epoch {first_epoch+1}',flush=True)
    started=time.perf_counter()
    for epoch in range(first_epoch,args.epochs):
        if robust and history and epoch-min(history,key=lambda row:row['val_loss'])['epoch']>=6:
            break
        model.train()
        if args.freeze:
            # Frozen backbone BatchNorm statistics remain fixed.
            model.eval(); (model.fc if name=='resnet18' else model.classifier).train()
        total=0.; correct=0; seen=0
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); optim.zero_grad(); z=model(x); loss=lossfn(z,y)
            if not torch.isfinite(loss): raise ValueError('Non-finite training loss; run aborted')
            loss.backward(); optim.step()
            total+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); seen+=len(y)
        z,y,_=infer(model,loaders['selection'],device); val=float(torch.nn.functional.cross_entropy(torch.tensor(z),torch.tensor(y)))
        history.append(dict(epoch=epoch+1,train_loss=total/seen,val_loss=val,train_accuracy=correct/seen,val_accuracy=float((z.argmax(1)==y).mean())))
        if scheduler:
            history[-1]['lr']=optim.param_groups[0]['lr']
            scheduler.step(val)
        if val<best: best=val; state=copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
        rng=np.random.get_state()
        torch.save(dict(signature=signature,model=model.state_dict(),optimizer=optim.state_dict(),scheduler=scheduler.state_dict() if scheduler else None,best=best,best_state=state,
            history=history,epoch=epoch,random=random.getstate(),numpy=rng[1].tolist(),numpy_pos=rng[2],numpy_gauss=rng[3],numpy_cached=rng[4],
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            training_seconds=previous_seconds+time.perf_counter()-started),output/'progress.tmp')
        (output/'progress.tmp').replace(progress)
        save(output/'history.json',history)
        print(f'{name} | {variant} | seed {seed} | epoch {epoch+1}/{args.epochs} | loss {total/seen:.4f} | val_loss {val:.4f}',flush=True)
    training_seconds=previous_seconds+time.perf_counter()-started; model.load_state_dict(state)
    cz,cy,_=infer(model,loaders['calibration'],device); temp=temperature(cz,cy) if calibrated else 1.
    vz,vy,_=infer(model,loaders['threshold'],device)
    from scipy.special import softmax
    vp=softmax(vz/temp,axis=1); thresholds=[threshold(vy,vp,t) for t in [.90,.95,.99]]
    output=ART/('smoke' if smoke else 'runs')/f'{name}-{variant}-{seed}'; output.mkdir(parents=True,exist_ok=True)
    config=vars(args)|dict(name=name,seed=seed,variant=variant,classes=CLASSES,temperature=temp,thresholds=thresholds,
        manifest_sha256=hashlib.sha256((ART/'manifest.json').read_bytes()).hexdigest(),
        torch_version=str(torch.__version__),python=platform.python_version(),pretrained=not args.no_pretrained)
    if robust:
        ranked=np.sort(vp,axis=1)
        config['margin_cutoff']=float(np.quantile(ranked[:,-1]-ranked[:,-2],.05))
    checkpoint=dict(state_dict=state,config=config,trained=not smoke,smoke=smoke)
    torch.save(checkpoint,output/'model.pt')
    result=dict(config=config,history=history,training_seconds=training_seconds,smoke=smoke,checkpoint=str(output/'model.pt'),checkpoint_sha256=hashlib.sha256((output/'model.pt').read_bytes()).hexdigest())
    result['evaluation_scope']='smoke' if smoke else ('validation_only' if validation_only else 'final_test')
    if validation_only:
        sz,sy,_=infer(model,loaders['selection'],device)
        result['selection_metrics']=metrics(sy,softmax(sz/temp,axis=1))
        if robust:
            save(output/'selection.json',dict(y=sy.tolist(),probabilities=softmax(sz/temp,axis=1).tolist()))
    if not smoke and not validation_only:
        tz,ty,seconds=infer(model,loaders['test'],device); tp=softmax(tz/temp,axis=1); groups=[r['group'] for r in parts['test']]
        result.update(inference_seconds=seconds,inference_ms_per_image=seconds/len(ty)*1000,uncalibrated=metrics(ty,softmax(tz,axis=1)),fixed_threshold=metrics(ty,tp,.5),evaluations=[])
        for t in thresholds:
            if t['achieved']:
                val=t['threshold']
                result['evaluations'].append(dict(target=t['target'],threshold=val,metrics=metrics(ty,tp,val),ci=bootstrap(ty,tp,val,groups,args.bootstrap,seed)))
        save(output/'predictions.json',dict(paths=[r['path'] for r in parts['test']],groups=groups,y=ty.tolist(),probabilities=tp.tolist()))
    save(output/'result.json',result); print(f'Completed {output}',flush=True)

def load_manifest():
    manifest = read(ART / 'manifest.json')
    if (manifest.get('protocol') != 'supplied-testing-group-split-7200-v1'
            or manifest.get('supplied_test') is not True
            or set(manifest['parts']) != {'train', 'selection', 'calibration', 'threshold', 'test'}):
        raise ValueError('Expected the balanced7200 manifest. Run python -m synapse.balanced prepare archive.zip')
    return manifest


def verify_manifest():
    from collections import Counter
    manifest = load_manifest()
    root = DATA.resolve()
    files = {p.relative_to(DATA).as_posix() for p in DATA.rglob('*') if p.is_file()}
    expected = {(c, split): size for c in CLASSES for split, size in [('Training', 1400), ('Testing', 400)]}
    if Counter(tuple(p.split('/')[:2]) for p in files) != expected:
        raise ValueError('Expected 7200 images with 1400 Training and 400 Testing per class')
    seen=set(); group_parts={}
    for part,rows in manifest['parts'].items():
        for row in rows:
            split = 'Testing' if part == 'test' else 'Training'
            if row['path'] not in files or row['path'].split('/')[:2] != [row['label'], split]:
                raise ValueError('Manifest class or source split mismatch')
            path=(DATA/row['path']).resolve()
            if not path.is_relative_to(root) or row['path'] in seen: raise ValueError('Unsafe or overlapping manifest path')
            seen.add(row['path'])
            if row['group'] in group_parts and group_parts[row['group']]!=part: raise ValueError('Duplicate group crosses partitions')
            group_parts[row['group']]=part
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']: raise ValueError(f"Dataset changed: {row['path']}; rerun audit and restart experiments")
    return manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--models',nargs='+',default=['resnet18','densenet121'],choices=['resnet18','densenet121','efficientnet_b3']); p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2026]); p.add_argument('--variants',nargs='+',default=['baseline'],choices=['baseline','class_weights','augmentation','threshold','temperature','robust']); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--device',default='cpu',choices=['cpu','cuda']); p.add_argument('--threads',type=int,default=4); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--freeze',action='store_true'); p.add_argument('--validation-only',action='store_true'); p.add_argument('--resume',action='store_true'); p.add_argument('--smoke',action='store_true'); p.add_argument('--no-pretrained',action='store_true'); a=p.parse_args()
    if a.no_pretrained and not a.smoke: p.error('--no-pretrained only allowed for smoke tests')
    if min(a.epochs,a.batch_size,a.bootstrap,a.threads)<1: p.error('Positive parameters required')
    verify_manifest()
    for seed in a.seeds:
        for name in a.models:
            for variant in a.variants: run(a,name,seed,variant)
if __name__=='__main__': main()
