# Mevcut Colab notebook'unda tek yeni hücre olarak çalıştırın.
import os,sys,subprocess,hashlib,shutil,zipfile,stat
from pathlib import Path,PurePosixPath
from google.colab import drive,files

drive.mount('/content/drive')
PROJECT=Path('/content/synapse_ai')
ARTIFACTS=Path('/content/drive/MyDrive/SynapseAI/synapse-v1/artifacts')
CLEAN=Path('/content/synapse_clean_packages')
if not (ARTIFACTS/'manifest.json').is_file():
    raise RuntimeError('Bu Drive hesabında SynapseAI/synapse-v1/artifacts/manifest.json bulunamadı. Eğitimleri kaydettiğiniz Google hesabına bağlanın.')
missing=[f'densenet121-{variant}-{seed}/{filename}'
         for seed in (42,123,2026) for variant in ('baseline','lr_earlystop')
         for filename in ('model.pt','result.json')
         if not (ARTIFACTS/'runs'/f'densenet121-{variant}-{seed}'/filename).is_file()]
if missing:
    raise RuntimeError('Drive üzerinde eksik eğitim dosyaları var: '+', '.join(missing))

def check_archive(archive):
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist())>2_000_000_000:
            raise ValueError('Veri paketi beklenen boyuttan büyük.')
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            if (p.is_absolute() or '..' in p.parts or '\\' in info.filename
                    or ':' in info.filename or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('Veri paketinde geçersiz dosya yolu var.')
        z.getinfo('synapse/train.py')
        if hashlib.sha256(z.read('artifacts/manifest.json')).digest()!=hashlib.sha256((ARTIFACTS/'manifest.json').read_bytes()).digest():
            raise ValueError('Veri paketi kayıtlı eğitimlerin veri listesiyle eşleşmiyor.')

if not (PROJECT/'synapse/train.py').is_file():
    archive=None
    candidates=[Path('/content/synapse-colab-data.zip')]
    candidates+=sorted((ARTIFACTS.parent.parent).rglob('synapse-colab-data.zip'))
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            check_archive(candidate)
        except (ValueError,KeyError,zipfile.BadZipFile):
            print('Bu veri paketi kullanılamadı:',candidate,flush=True)
            continue
        archive=candidate
        break
    if archive is None:
        print('Bilgisayarınızdaki synapse-colab-data.zip dosyasını seçin.',flush=True)
        uploaded=files.upload()
        if set(uploaded)!={'synapse-colab-data.zip'}:
            raise ValueError('Lütfen yalnızca synapse-colab-data.zip dosyasını seçin.')
        archive=Path('/content/synapse-colab-data.zip')
        archive.write_bytes(uploaded['synapse-colab-data.zip'])
        uploaded.clear()
        check_archive(archive)
        cache=ARTIFACTS.parent.parent/'synapse-colab-data.zip'
        if not cache.exists():
            print('Veri paketi sonraki oturumlar için Drive üzerine kaydediliyor...',flush=True)
            shutil.copy2(archive,cache)
    print('Geçici proje ortamı veri paketinden hazırlanıyor...',flush=True)
    PROJECT.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(PROJECT)

if not all((CLEAN/name).is_dir() for name in ('numpy','scipy','sklearn','PIL')):
    print('Eksik paketler kuruluyor. Kayıtlı modeller korunuyor...',flush=True)
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet','--upgrade',
        '--target',str(CLEAN),'--only-binary=:all:',
        'numpy==2.2.6','scipy==1.15.3','scikit-learn==1.6.1','pillow==11.2.1'])
os.environ['PYTHONPATH']=os.pathsep.join([str(CLEAN),str(PROJECT)])
os.environ['SYNAPSE_ARTIFACTS']=str(ARTIFACTS)
os.environ['TORCH_HOME']='/content/synapse_torch_cache'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.chdir(PROJECT)
subprocess.run([sys.executable,'-c',
    'import numpy,torch; '
    'assert torch.cuda.is_available(), "Colab çalışma zamanı ayarlarından T4 GPU seçin ve hücreyi yeniden çalıştırın."; '
    'print("GPU:",torch.cuda.get_device_name(0)); '
    'from synapse.train import verify_manifest; verify_manifest(); '
    'print("ORTAM HAZIR - Kayıtlı modellerin test değerlendirmesi başlayacak.")'],check=True)

WORKER = '"""Final fixed-protocol evaluation of saved DenseNet checkpoints; no training/tuning."""\nimport argparse,hashlib,json,zipfile\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom scipy.special import softmax\nfrom torch.utils.data import DataLoader\nfrom .common import ART,CLASSES,read,save\nfrom .models import build\nfrom .train import Images,infer,verify_manifest\nfrom .evaluation import metrics,bootstrap,paired\n\ndef validate_run(art,name,manifest_hash):\n    folder=art/\'runs\'/name; r=read(folder/\'result.json\'); cfg=r[\'config\']\n    if r.get(\'smoke\') or cfg.get(\'classes\')!=CLASSES or cfg.get(\'manifest_sha256\')!=manifest_hash:\n        raise ValueError(f\'Invalid run metadata: {name}\')\n    if cfg.get(\'name\')!=\'densenet121\' or name!=f"densenet121-{cfg[\'variant\']}-{cfg[\'seed\']}": raise ValueError(\'Run name mismatch\')\n    expected=dict(epochs=15,batch_size=16,lr=.0001,freeze=False,pretrained=True,temperature=1.)\n    if any(cfg.get(k)!=v for k,v in expected.items()): raise ValueError(\'Training or calibration protocol differs\')\n    if cfg[\'variant\']==\'lr_earlystop\' and (cfg.get(\'early_stopping_patience\')!=4 or not cfg.get(\'scheduler\')): raise ValueError(\'Candidate protocol differs\')\n    for target in [.9,.95,.99]:\n        ts=[x for x in cfg[\'thresholds\'] if x[\'target\']==target]\n        if len(ts)!=1 or not ts[0][\'achieved\'] or ts[0][\'threshold\'] is None: raise ValueError(\'Validation threshold missing\')\n    if hashlib.sha256((folder/\'model.pt\').read_bytes()).hexdigest()!=r[\'checkpoint_sha256\']: raise ValueError(\'Checkpoint hash differs\')\n    ck=torch.load(folder/\'model.pt\',map_location=\'cpu\',weights_only=True)\n    if not ck.get(\'trained\') or ck.get(\'smoke\') or ck[\'config\']!=cfg: raise ValueError(\'Checkpoint configuration differs\')\n    return r,ck\n\ndef finalize(art=ART,seeds=(42,123,2026),device=\'cuda\',repeats=1000):\n    art=Path(art);torch.set_num_threads(2)\n    manifest=verify_manifest(); rows=manifest[\'parts\'][\'test\']\n    mh=hashlib.sha256((art/\'manifest.json\').read_bytes()).hexdigest()\n    names=[f\'densenet121-{variant}-{seed}\' for seed in seeds for variant in [\'baseline\',\'lr_earlystop\']]\n    # Validate every checkpoint before evaluating any of them.\n    for name in names: validate_run(art,name,mh)\n    plan=dict(manifest_sha256=mh,seeds=list(seeds),methods=[\'baseline\',\'lr_earlystop\'],primary_target=.95,\n              deployment_candidate=\'densenet121-lr_earlystop-42\',selection_basis=\'validation only; seed 42 fixed before final test\')\n    lock=art/\'final_evaluation_plan.json\'\n    if lock.exists() and read(lock)!=plan: raise ValueError(\'Final evaluation plan differs\')\n    save(lock,plan)\n    y=np.array([CLASSES.index(r[\'label\']) for r in rows]);groups=[r[\'group\'] for r in rows];paths=[r[\'path\'] for r in rows]\n    loader=DataLoader(Images(rows),batch_size=16,shuffle=False,num_workers=0)\n    probabilities={};thresholds={};summary=[]\n    for name in names:\n        print(\'\\nTEST DEĞERLENDİRMESİ:\',name,flush=True)\n        folder=art/\'runs\'/name;r,ck=validate_run(art,name,mh);cfg=r[\'config\']\n        cache=folder/\'predictions.json\'\n        if cache.exists():\n            pred=read(cache)\n            if pred[\'paths\']!=paths or pred[\'groups\']!=groups or pred[\'y\']!=y.tolist(): raise ValueError(\'Cached test membership differs\')\n            p=np.array(pred[\'probabilities\']);seconds=r.get(\'inference_seconds\')\n            print(\'Sabit checkpoint için mevcut test tahminleri kullanılıyor.\',flush=True)\n        else:\n            model=build(\'densenet121\',False).to(device);model.load_state_dict(ck[\'state_dict\']);model.eval()\n            z,actual,seconds=infer(model,loader,torch.device(device))\n            if not np.array_equal(actual,y): raise ValueError(\'Test order mismatch\')\n            p=softmax(z/cfg[\'temperature\'],axis=1);del model\n            save(cache,dict(paths=paths,groups=groups,y=y.tolist(),probabilities=p.tolist()))\n        if p.shape!=(len(y),4) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5): raise ValueError(\'Invalid test probabilities\')\n        probabilities[name]=p\n        if not (folder/\'pre_final_result.json\').exists(): save(folder/\'pre_final_result.json\',r)\n        r.update(evaluation_scope=\'final_test\',evaluations=[],uncalibrated=metrics(y,p),fixed_threshold=metrics(y,p,.5))\n        if seconds is not None:r.update(inference_seconds=seconds,inference_ms_per_image=seconds/len(y)*1000)\n        for entry in cfg[\'thresholds\']:\n            t=entry[\'threshold\'];m=metrics(y,p,t)\n            item=dict(target=entry[\'target\'],threshold=t,metrics=m)\n            if entry[\'target\']==.95:\n                print(\'Birincil ölçüt için grup bootstrap güven aralıkları hesaplanıyor...\',flush=True)\n                item[\'ci\']=bootstrap(y,p,t,groups,repeats,cfg[\'seed\']);thresholds[name]=t\n                summary.append(dict(name=name,accuracy=m[\'accuracy\'],macro_f1=m[\'macro_f1\'],fpr=m[\'fpr\'],sensitivity=m[\'sensitivity\'],ci=item[\'ci\']))\n            r[\'evaluations\'].append(item)\n        save(folder/\'result.json\',r)\n    comparisons=[]\n    for seed in seeds:\n        a=f\'densenet121-baseline-{seed}\';b=f\'densenet121-lr_earlystop-{seed}\'\n        comparison=paired(y,probabilities[a],probabilities[b],thresholds[a],thresholds[b],groups,repeats)\n        comparison[\'fpr_difference_lr_minus_baseline_ci\']=comparison.pop(\'fpr_difference_densenet_minus_resnet_ci\')\n        comparisons.append(dict(seed=seed,**comparison))\n    save(art/\'dense_method_test_comparison.json\',dict(plan=plan,summary=summary,paired=comparisons,\n        limitation=\'Single image-group cohort reused across seeds; seeds are not independent patient cohorts. External validation still needed.\'))\n    print(\'\\nSON TEST SONUÇLARI - AYARLAR DEĞİŞTİRİLMEDİ\',flush=True)\n    for r in summary:\n        print(r[\'name\'],\'| accuracy %\',round(r[\'accuracy\']*100,3),\'| macro-F1\',round(r[\'macro_f1\'],4),\n              \'| FPR %\',round(r[\'fpr\']*100,3),\'| duyarlılık %\',round(r[\'sensitivity\']*100,3),flush=True)\n    archive=art.parent/\'synapse-final-models.zip\'\n    export_names=list(names)\n    if (art/\'runs/resnet18-baseline-42/predictions.json\').exists(): export_names.append(\'resnet18-baseline-42\')\n    with zipfile.ZipFile(archive,\'w\',compression=zipfile.ZIP_STORED) as z:\n        z.write(art/\'manifest.json\',\'artifacts/manifest.json\')\n        for name in export_names:\n            for filename in [\'model.pt\',\'result.json\',\'predictions.json\']:\n                z.write(art/\'runs\'/name/filename,f\'artifacts/runs/{name}/{filename}\')\n    print(\'PAKET HAZIR:\',archive,flush=True)\n    return archive\n\nif __name__==\'__main__\':\n    p=argparse.ArgumentParser();p.add_argument(\'--device\',choices=[\'cpu\',\'cuda\'],default=\'cuda\');p.add_argument(\'--bootstrap\',type=int,default=1000);a=p.parse_args()\n    finalize(device=a.device,repeats=a.bootstrap)\n'

(PROJECT/'synapse/finalize.py').write_text(WORKER,encoding='utf-8')
cmd=[sys.executable,'-u','-m','synapse.finalize','--device','cuda','--bootstrap','1000']
with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as p:
    for line in p.stdout: print(line,end='',flush=True)
    if p.wait()!=0: raise RuntimeError('Değerlendirme durdu. Yukarıdaki hata çıktısını gönderin.')
from google.colab import files
files.download(str(ARTIFACTS.parent/'synapse-final-models.zip'))
