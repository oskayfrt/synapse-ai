# Colab'da yeni hücreye yapıştırın. Önceki modeller değiştirilmez.
import os, sys, json, subprocess, statistics, hashlib
from pathlib import Path

PROJECT=Path('/content/synapse_ai')
ARTIFACTS=Path('/content/drive/MyDrive/SynapseAI/synapse-v1/artifacts')
CLEAN=Path('/content/synapse_clean_packages')
if not (CLEAN/'numpy').exists():
    raise RuntimeError('Colab geçici ortamı değişmiş. Önce son ortam hazırlama hücresini çalıştırın.')
for module in ['train_selection','train_lr_selection']:
    p=PROJECT/'synapse'/f'{module}.py'
    if not p.exists() or '--validation-only' not in p.read_text():
        raise RuntimeError('Önce önceki veri artırma ve öğrenme hızı hücreleri bu oturumda hazırlanmalı.')
os.environ['PYTHONPATH']=os.pathsep.join([str(CLEAN),str(PROJECT)])
os.environ['SYNAPSE_ARTIFACTS']=str(ARTIFACTS)
os.environ['TORCH_HOME']='/content/synapse_torch_cache'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.chdir(PROJECT)
manifest_hash=hashlib.sha256((ARTIFACTS/'manifest.json').read_bytes()).hexdigest()

def kontrol(r,seed,variant):
    expected=dict(name='densenet121',seed=seed,variant=variant,epochs=15,batch_size=16,lr=.0001,freeze=False,pretrained=True,manifest_sha256=manifest_hash)
    if r.get('smoke') or any(r['config'].get(k)!=v for k,v in expected.items()):
        raise RuntimeError(f'Eski sonuç ayarları farklı: {variant}/{seed}. Üzerine yazılmadı.')
    if not (seed==42 and variant=='baseline') and r.get('evaluation_scope')!='validation_only':
        raise RuntimeError('Bu deney yalnız doğrulama değerlendirmesi kullanmalı.')

for seed in [123,2026]:
    for variant,module in [('baseline','train_selection'),('lr_earlystop','train_lr_selection')]:
        name=f'densenet121-{variant}-{seed}'
        result=ARTIFACTS/'runs'/name/'result.json'
        if result.exists():
            kontrol(json.loads(result.read_text()),seed,variant)
            print('Tamamlanmış deney korunuyor:',name,flush=True)
            continue
        print('\nBAŞLIYOR:',name,flush=True)
        cmd=[sys.executable,'-u','-m',f'synapse.{module}','--models','densenet121',
             '--variants',variant,'--seeds',str(seed),'--epochs','15','--batch-size','16',
             '--lr','0.0001','--device','cuda','--threads','2','--resume','--validation-only']
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
            for line in p.stdout: print(line,end='',flush=True)
            if p.wait()!=0: raise RuntimeError('Deney durdu. Yukarıdaki hata mesajını gönderin.')
        kontrol(json.loads(result.read_text()),seed,variant)

summary=[]
print('\nÜÇ SEED - SADECE DOĞRULAMA KARŞILAŞTIRMASI')
for seed in [42,123,2026]:
    for variant in ['baseline','lr_earlystop']:
        r=json.loads((ARTIFACTS/'runs'/f'densenet121-{variant}-{seed}'/'result.json').read_text())
        kontrol(r,seed,variant)
        b=min(r['history'],key=lambda x:x['val_loss'])
        row=dict(seed=seed,variant=variant,best_epoch=b['epoch'],val_loss=b['val_loss'],val_accuracy=b['val_accuracy'])
        summary.append(row)
        print(seed,variant,'| epoch:',b['epoch'],'| val_loss:',round(b['val_loss'],5),
              '| doğrulama doğruluğu: %'+str(round(b['val_accuracy']*100,2)))
for variant in ['baseline','lr_earlystop']:
    rows=[r for r in summary if r['variant']==variant]
    acc=[r['val_accuracy']*100 for r in rows]
    print(variant,'| Ortalama doğruluk: %'+str(round(statistics.mean(acc),3)),
          '| seed standart sapması:',round(statistics.stdev(acc),3),'yüzde puan',
          '| Ortalama val_loss:',round(statistics.mean(r['val_loss'] for r in rows),5))
(ARTIFACTS/'validation_seed_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print('Dört yeni deney tamamlandı. Test kümesi değerlendirilmedi; uygulama modeli değiştirilmedi.')
