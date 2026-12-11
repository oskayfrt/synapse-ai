"""Prepare the user's Colab upload and import only validated training artifacts."""
import argparse,hashlib,io,json,re,shutil,tempfile,textwrap,zipfile,inspect
from pathlib import Path
from .common import ROOT,ART,CLASSES,read,save
OUTPUT=ROOT/'output'/'colab'

def notebook():
    cells=[]
    def md(s): cells.append(dict(cell_type='markdown',metadata={},source=inspect.cleandoc(s).splitlines(True)))
    def code(s): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=inspect.cleandoc(s).splitlines(True)))
    md('''# Synapse AI — Colab GPU eğitimi
    Önce tümör var/yok, pozitifse glioma / meningioma / hipofiz kategorisi.
    Bu bir araştırma prototipidir; klinik tanı üretmez.

    **Başlamadan:** Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU (ör. T4).
    Hücreleri sırayla çalıştırın. Yerel bilgisayarda hazırlanan `synapse-colab-data.zip` paketini 3. hücrede yükleyeceksiniz.
    Google Drive bağlantısı eğitim çıktılarınızı korur; yetkilendirmeyi siz yaparsınız.
    GPU tahsisi ve oturum süresi garanti değildir: https://research.google.com/colaboratory/faq.html
    ''')
    code('''import sys, subprocess, os
    # Colab'ın hazır bilimsel paketlerini değiştirmeyin: oturumda yüklü
    # NumPy üzerine pip kurulumu yapmak eski/yeni modülleri karıştırabilir.
    try:
        import numpy, scipy, sklearn, PIL, torch, torchvision
    except (ImportError, AttributeError) as exc:
        raise RuntimeError('Bilimsel paketler yüklenemedi. Çalışma zamanı > Oturumu yeniden başlat seçin; paket kurulumunu yeniden çalıştırmayın.') from exc
    print('Python:',sys.version.split()[0],'NumPy:',numpy.__version__)
    print('PyTorch:',torch.__version__,'torchvision:',torchvision.__version__)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU seçilmemiş. Çalışma zamanı türünü GPU yapıp yeniden başlayın.')
    print('GPU:',torch.cuda.get_device_name(0))
    ''')
    md('''## Paketi yükle ve aç
    Bilgisayarınızdaki `output/colab/synapse-colab-data.zip` dosyasını seçin. Diğer ZIP dosyalarını seçmeyin.
    Paket yalnız eğitim kodunu, 7.700 görüntüyü ve denetlenmiş manifesti içerir; eski modeller ve kurulu bağımlılıklar dahil değildir.
    ''')
    code('''from google.colab import files
    import os
    os.chdir('/content')
    from pathlib import Path, PurePosixPath
    import os, zipfile
    uploaded=files.upload()
    if list(uploaded)!=['synapse-colab-data.zip']:
        raise ValueError('Yalnız synapse-colab-data.zip dosyasını yükleyin.')
    PROJECT=Path('/content/synapse_ai'); PROJECT.mkdir(exist_ok=True)
    with zipfile.ZipFile('/content/synapse-colab-data.zip') as z:
        if sum(i.file_size for i in z.infolist())>2_000_000_000: raise ValueError('Beklenmeyen paket boyutu')
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            if p.is_absolute() or '..' in p.parts or '\\\\' in info.filename or ':' in info.filename:
                raise ValueError('Güvensiz arşiv yolu')
        z.extractall(PROJECT)
    uploaded.clear()
    os.chdir(PROJECT)
    sys.path.insert(0,str(PROJECT))
    print('Paket hazır:',PROJECT)
    ''')
    md('''## Kalıcı sonuç klasörü
    Drive bağlantısını onaylayın. Aynı veri ve aynı deney için `EXPERIMENT` adını değiştirmeyin;
    bağlantı kesilirse bu hücrelerden yeniden başlayarak kaldığınız epoch'tan devam edebilirsiniz.
    Yeni bir bilimsel protokol veya değişmiş veri için yeni ad kullanın.
    ''')
    code('''from google.colab import drive
    from pathlib import Path
    import os, sys, subprocess, shutil, hashlib
    PROJECT=Path('/content/synapse_ai')
    if not (PROJECT/'synapse/train.py').exists():
        raise FileNotFoundError('Veri paketi bu oturumda yok. Paket yükleme hücresini çalıştırın.')
    os.chdir(PROJECT)
    if str(PROJECT) not in sys.path: sys.path.insert(0,str(PROJECT))
    drive.mount('/content/drive')
    EXPERIMENT='synapse-v1'
    ARTIFACTS=Path('/content/drive/MyDrive/SynapseAI')/EXPERIMENT/'artifacts'
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    for name in ['manifest.json','audit.json']:
        source=PROJECT/'artifacts'/name; target=ARTIFACTS/name
        if target.exists() and hashlib.sha256(target.read_bytes()).digest()!=hashlib.sha256(source.read_bytes()).digest():
            raise ValueError('Drive manifesti farklı. Yeni deney adı seçin; mevcut sonuçları değiştirmeyin.')
        if not target.exists(): shutil.copy2(source,target)
    os.environ['SYNAPSE_ARTIFACTS']=str(ARTIFACTS)
    os.environ['TORCH_HOME']='/content/synapse_torch_cache'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    subprocess.run([sys.executable,'-c',
        'from synapse.train import verify_manifest; m=verify_manifest(); '
        'print("Dosya hashleri ve gruplar doğrulandı."); '
        'print({k:len(v) for k,v in m["parts"].items()})'],check=True,cwd=PROJECT)
    print('Sonuç klasörü:',ARTIFACTS)
    ''')
    md('''## Eğitim ayarları
    Başlangıç: **ResNet18 + DenseNet121, seed 42, 15 epoch**. Bu ilk gerçek eğitimdir; kısa smoke testi değildir.
    GPU belleği yetmezse iki mimaride de `BATCH_SIZE=8` seçin. Başlanmış koşunun batch boyutunu değiştirirseniz yeni deney adı kullanın.
    Bilimsel rapor için sonradan `SEEDS=[42,123,2026]` seçebilirsiniz. Tamamlanan aynı koşular yeniden eğitilmez.
    Test başarısına bakarak model veya ayar seçmeyin. Önceden belirlenen başlangıç modeli ResNet18/seed42'dir.
    ''')
    code('''MODELS=['resnet18','densenet121']
    SEEDS=[42]  # Tam bilimsel tekrar: [42,123,2026]
    EPOCHS=15
    BATCH_SIZE=16
    FREEZE=False  # Tam ince ayar. Değiştirirseniz iki mimaride de aynı olsun.
    VARIANTS=['baseline']
    # Ayrı DenseNet ablation koşuları için sonraki aşamada:
    # MODELS=['densenet121']; VARIANTS=['class_weights','augmentation','temperature']
    ''')
    code('''import json
    for seed in SEEDS:
        for name in MODELS:
            for variant in VARIANTS:
                folder=ARTIFACTS/'runs'/f'{name}-{variant}-{seed}'
                report=folder/'result.json'
                if report.exists():
                    cfg=json.loads(report.read_text())['config']
                    expected=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,freeze=FREEZE,seed=seed,name=name,variant=variant,lr=1e-4)
                    if any(cfg.get(k)!=v for k,v in expected.items()):
                        raise ValueError(f'{folder.name}: eski sonuç ayarları farklı. Yeni deney adı seçin.')
                    print('Tamamlanmış koşu korunuyor:',folder.name); continue
                command=[sys.executable,'-u','-m','synapse.train','--models',name,'--seeds',str(seed),
                    '--variants',variant,'--epochs',str(EPOCHS),'--batch-size',str(BATCH_SIZE),
                    '--device','cuda','--threads','2','--resume']
                if FREEZE: command.append('--freeze')
                subprocess.run(command,check=True)
    print('Seçilen eğitim koşuları tamamlandı. Sonuçlar Drive üzerinde.')
    ''')
    md('''## Sonuçları incele
    Test FPR ve duyarlılığı raporlanır; bu değerler yeni bir klinik doğrulama anlamına gelmez.
    Dört sınıflı model önce `1 - P(tümör yok)` ile var/yok kararı verir. Pozitifse üç tümör sınıfından en yüksek olasılıklı kategori seçilir.
    Model seçimi için test tablosunu kullanmayın. Eşik doğrulama alt kümesinde seçilmiştir.
    ''')
    code('''from IPython.display import display
    import pandas as pd
    rows=[]
    for path in sorted((ARTIFACTS/'runs').glob('*/result.json')):
        r=json.loads(path.read_text())
        if r.get('evaluation_scope')=='validation_only': continue
        e=next(x for x in r['evaluations'] if x['target']==.95)
        rows.append(dict(model=r['config']['name'],seed=r['config']['seed'],variant=r['config']['variant'],
            FPR=e['metrics']['fpr'],duyarlilik=e['metrics']['sensitivity'],macro_F1=e['metrics']['macro_f1'],
            ECE=e['metrics']['ece'],Brier=e['metrics']['brier']))
    print(json.dumps(rows,ensure_ascii=False,indent=2))
    ''')
    md('''## Sonuç paketini indir
    Bu paket **tüm tamamlanmış** koşuları içerir; model seçimini test skoruna göre yapmaz.
    Eğitim ilerleme dosyaları Drive'da kalır; indirilecek pakete dahil edilmez.
    Bilgisayara döndüğünüzde aşağıdaki rehberdeki içe aktarma komutunu çalıştırın.
    ''')
    code('''bundle=PROJECT/'synapse-trained-models.zip'
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_STORED) as z:
        z.write(ARTIFACTS/'manifest.json','artifacts/manifest.json')
        for result_path in sorted((ARTIFACTS/'runs').glob('*/result.json')):
            if json.loads(result_path.read_text()).get('evaluation_scope')=='validation_only': continue
            for name in ['model.pt','result.json','predictions.json']:
                p=result_path.parent/name
                if not p.exists(): raise FileNotFoundError(p)
                z.write(p,'artifacts/'+p.relative_to(ARTIFACTS).as_posix())
    print('Boyut:',round(bundle.stat().st_size/1024**2,1),'MB')
    files.download(str(bundle))
    ''')
    return dict(nbformat=4,nbformat_minor=5,metadata=dict(colab=dict(name='Synapse_AI_Colab.ipynb'),accelerator='GPU',kernelspec=dict(name='python3',display_name='Python 3'),language_info=dict(name='python')),cells=cells)

def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    save(OUTPUT/'Synapse_AI_Colab.ipynb',notebook())
    archive=OUTPUT/'synapse-colab-data.zip'
    sources=list((ROOT/'synapse').glob('*.py'))+[ROOT/'artifacts/manifest.json',ROOT/'artifacts/audit.json']
    data=ROOT/'MRI-Brain-Tumor-Detection-main/mri-images'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        for path in sources: z.write(path,path.relative_to(ROOT).as_posix())
        for path in sorted(data.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(ROOT).as_posix())
    print(f'Colab notebook: {OUTPUT / "Synapse_AI_Colab.ipynb"}')
    print(f'Dataset archive: {archive} ({archive.stat().st_size/1024**2:.1f} MB)')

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
