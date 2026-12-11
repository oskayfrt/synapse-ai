# Mevcut Colab notebook'unda tek yeni hücre olarak çalıştırın.
import os, sys, subprocess, json, ast
from pathlib import Path
PROJECT=Path('/content/synapse_ai')
ARTIFACTS=Path('/content/drive/MyDrive/SynapseAI/synapse-v1/artifacts')
CLEAN=Path('/content/synapse_clean_packages')
if not (CLEAN/'numpy').exists() or not (PROJECT/'synapse/train.py').exists():
    raise RuntimeError('Colab geçici ortamı yok. Önce son veri artırma hücresinin ortam hazırlığını tamamlayın.')
BASELINE=ARTIFACTS/'runs/densenet121-baseline-42/result.json'
if not BASELINE.exists(): raise RuntimeError('Drive üzerinde ilk model bulunamadı.')
base=json.loads(BASELINE.read_text())
if any(base['config'].get(k)!=v for k,v in dict(epochs=15,batch_size=16,lr=.0001,freeze=False,seed=42).items()):
    raise RuntimeError('İlk eğitim koşulları bu deneyden farklı.')
os.environ['PYTHONPATH']=os.pathsep.join([str(CLEAN),str(PROJECT)])
os.environ['SYNAPSE_ARTIFACTS']=str(ARTIFACTS)
os.environ['TORCH_HOME']='/content/synapse_torch_cache'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.chdir(PROJECT)

def patch_trainer(source):
    source=source.replace('\r\n','\n')
    def change(old,new):
        nonlocal source
        if source.count(old)!=1: raise ValueError('Unsupported trainer version: '+old[:70])
        source=source.replace(old,new,1)
    if '--validation-only' not in source:
        change("p=argparse.ArgumentParser();", "p=argparse.ArgumentParser(); p.add_argument('--validation-only',action='store_true');")
        change("if not(smoke and k=='test')", "if not((smoke or getattr(args,'validation_only',False)) and k=='test')")
        change("    if not smoke:\n", "    if not smoke and not getattr(args,'validation_only',False):\n")
        change("    save(output/'result.json',result);", "    result['evaluation_scope']='validation_only' if getattr(args,'validation_only',False) else 'final_test'\n    save(output/'result.json',result);")
    change("choices=['baseline','class_weights','augmentation','threshold','temperature']", "choices=['baseline','class_weights','augmentation','threshold','temperature','lr_earlystop']")
    change("    best=float('inf');", "    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optim,mode='min',factor=.5,patience=1,threshold=0.,min_lr=1e-6)\n    bad_epochs=0\n    best=float('inf');")
    change("        previous_seconds=saved['training_seconds']", "        scheduler.load_state_dict(saved['scheduler']); bad_epochs=saved['bad_epochs']\n        previous_seconds=saved['training_seconds']")
    change("    for epoch in range(first_epoch,args.epochs):", "    for epoch in range(first_epoch,args.epochs if bad_epochs<4 else first_epoch):")
    change("        if val<best: best=val; state=copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})", "        history[-1]['learning_rate']=float(optim.param_groups[0]['lr'])\n        if val<best:\n            best=val; state=copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()}); bad_epochs=0\n        else: bad_epochs+=1\n        scheduler.step(val)")
    change("history=history,epoch=epoch,random=", "history=history,epoch=epoch,scheduler=scheduler.state_dict(),bad_epochs=bad_epochs,random=")
    change("    training_seconds=previous_seconds+time.perf_counter()-started; model.load_state_dict(state)", "        print(f'Learning rate for next epoch: {optim.param_groups[0][\"lr\"]:.7f} | no improvement: {bad_epochs}/4',flush=True)\n        if bad_epochs>=4:\n            print('Early stopping: best validation checkpoint retained.',flush=True); break\n    training_seconds=previous_seconds+time.perf_counter()-started; model.load_state_dict(state)")
    change("        manifest_sha256=hashlib.sha256", "        scheduler='ReduceLROnPlateau(factor=0.5,patience=1,min_lr=1e-6)',early_stopping_patience=4,\n        manifest_sha256=hashlib.sha256")
    import ast
    ast.parse(source)
    return source


source=patch_trainer((PROJECT/'synapse/train.py').read_text(encoding='utf-8-sig'))
(PROJECT/'synapse/train_lr_selection.py').write_text(source,encoding='utf-8')
candidate=ARTIFACTS/'runs/densenet121-lr_earlystop-42/result.json'
if not candidate.exists():
    cmd=[sys.executable,'-u','-m','synapse.train_lr_selection','--models','densenet121',
         '--variants','lr_earlystop','--seeds','42','--epochs','15','--batch-size','16',
         '--lr','0.0001','--device','cuda','--threads','2','--resume','--validation-only']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
        for line in p.stdout: print(line,end='',flush=True)
        if p.wait()!=0: raise RuntimeError('Deney durdu. Yukarıdaki hata mesajını gönderin.')
print('\nSADECE DOĞRULAMA KARŞILAŞTIRMASI')
for name in ['densenet121-baseline-42','densenet121-lr_earlystop-42']:
    r=json.loads((ARTIFACTS/'runs'/name/'result.json').read_text())
    if 'lr_earlystop' in name and r.get('evaluation_scope')!='validation_only':
        raise RuntimeError('Deney türü beklenen koşulla eşleşmiyor.')
    b=min(r['history'],key=lambda x:x['val_loss'])
    print(name,'| epoch:',b['epoch'],'| val_loss:',round(b['val_loss'],5),
          '| doğrulama doğruluğu: %'+str(round(b['val_accuracy']*100,2)))
print('Deneme tamamlandı. Test sonuçları hesaplanmadı; uygulama modeli değiştirilmedi.')
