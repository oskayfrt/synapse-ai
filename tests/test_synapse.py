import io
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from synapse.api import app
from synapse.audit import audit,split
from synapse.common import CLASSES
from synapse.evaluation import threshold,metrics,temperature,paired

def test_threshold_preserves_target_and_maximizes_specificity():
    y=np.array([0,1,3,2,2]);p=np.array([[.8,.1,.05,.05],[.1,.7,.1,.1],[.1,.1,.2,.6],[.1,.1,.7,.1],[.1,.1,.5,.3]])
    r=threshold(y,p,.95); assert r['achieved']; assert r['threshold']==pytest.approx(.8)
    m=metrics(y,p,r['threshold']);assert m['sensitivity']==1;assert m['fpr']==0
    assert threshold(np.array([2]),np.array([[0,0,1,0]]),.95)['achieved'] is False

def test_metrics_and_temperature():
    y=np.array([0,1,2,3]); p=np.eye(4)*.97+.03/4
    m=metrics(y,p);assert m['accuracy']==1;assert m['fpr']==0;assert m['roc_auc']==1
    assert m['brier']>=0; assert temperature(np.log(p),y)>0
    r=paired(y,p,p,.5,.5,list('abcd'),10);assert r['mcnemar_all']['p']==1

def test_audit_detects_duplicates_and_conflicts(tmp_path):
    for c in CLASSES: (tmp_path/c).mkdir()
    rng=np.random.default_rng(4)
    for c in CLASSES:
        for i in range(24): Image.fromarray(rng.integers(0,255,(64,64,3),dtype=np.uint8)).save(tmp_path/c/f'{i}.png')
    (tmp_path/'glioma/copy.png').write_bytes((tmp_path/'glioma/0.png').read_bytes())
    (tmp_path/'pituitary/conflict.png').write_bytes((tmp_path/'meningioma/0.png').read_bytes())
    (tmp_path/'notumor/bad.jpg').write_bytes(b'broken')
    r=audit(tmp_path,tmp_path/'out'); assert r['byte_duplicate_excess']==2; assert len(r['broken'])==1;assert r['conflicting_groups']
    m=split(r,tmp_path/'out'); sets=[{r['group'] for r in rows} for rows in m['parts'].values()]
    for i,a in enumerate(sets):
        for b in sets[i+1:]: assert not a&b
    assert not any(r['excluded'] for rows in m['parts'].values() for r in rows)

def test_api_upload_validation_and_absent_models(tmp_path,monkeypatch):
    monkeypatch.setattr('synapse.api.ART',tmp_path)
    client=TestClient(app); assert client.get('/api/health').status_code==200
    assert client.get('/api/dashboard').status_code==200
    assert client.post('/api/analyze',files={'file':('a.jpg',b'broken','image/jpeg')}).status_code==422
    assert client.post('/api/analyze',files={'file':('a.pdf',b'%PDF','application/pdf')}).status_code==415
    b=io.BytesIO();Image.linear_gradient('L').resize((64,64)).convert('RGB').save(b,'PNG')
    response=client.post('/api/analyze',files={'file':('a.png',b.getvalue(),'image/png')});assert response.status_code==200
    assert all(not m['available'] for m in response.json()['models'])
    assert all('probabilities' not in m for m in response.json()['models'])
    assert client.post('/api/analyze',files={'file':('a.jpg',b'x'*(10*1024*1024+1),'image/jpeg')}).status_code==413

def test_architectures_gradcam():
    import torch
    from synapse.models import build,gradcam
    torch.set_num_threads(2)
    for name in ['resnet18','densenet121']:
        m=build(name,False).eval();x=torch.randn(1,3,224,224)
        with torch.no_grad(): assert m(x).shape==(1,4)
        cam=gradcam(m,x,name,0); assert cam.shape==(224,224);assert np.isfinite(cam).all()

def test_real_manifest_has_no_overlap():
    from synapse.common import ART,read
    m=read(ART/'manifest.json');groups={};paths=set()
    for part,rows in m['parts'].items():
        assert {r['label'] for r in rows}==set(CLASSES)
        for r in rows:
            assert r['path'] not in paths;paths.add(r['path'])
            assert not r['excluded']
            assert groups.get(r['group'],part)==part
            groups[r['group']]=part

def test_pdf_and_static_frontend():
    client=TestClient(app)
    b=io.BytesIO();Image.linear_gradient('L').resize((224,224)).convert('RGB').save(b,'PNG')
    response=client.post('/api/report',files={'file':('scan.png',b.getvalue(),'image/png')})
    assert response.status_code==200; assert response.headers['content-type']=='application/pdf';assert response.content.startswith(b'%PDF')
    from synapse.common import ART
    (ART/'report-test.pdf').write_bytes(response.content)
    assert client.get('/').status_code==200
    assert 'Synapse' in client.get('/').text

def test_checkpoint_inference_and_smoke_rejection(tmp_path,monkeypatch):
    import torch
    import synapse.api as api
    from synapse.models import build
    from synapse.common import save
    torch.set_num_threads(2);monkeypatch.setattr(api,'ART',tmp_path);api.CACHE.clear()
    folder=tmp_path/'runs'/'synthetic-test-fixture';folder.mkdir(parents=True)
    config=dict(classes=CLASSES,temperature=1.,thresholds=[dict(target=.95,threshold=.5)])
    model=build('resnet18',False)
    # Random weights are explicitly isolated test fixtures, never research results.
    checkpoint=dict(state_dict=model.state_dict(),config=config,trained=True,smoke=False)
    torch.save(checkpoint,folder/'model.pt')
    save(tmp_path/'resnet18.json',dict(checkpoint='runs/synthetic-test-fixture/model.pt',version='SYNTHETIC-TEST-ONLY'))
    client=TestClient(api.app);b=io.BytesIO();Image.linear_gradient('L').resize((224,224)).convert('RGB').save(b,'PNG')
    r=client.post('/api/analyze',files={'file':('scan.png',b.getvalue(),'image/png')})
    assert r.status_code==200
    m=r.json()['models'][0];assert m['available'];assert abs(sum(m['probabilities'].values())-1)<1e-5;assert m['heatmap'].startswith('data:image/png;base64,')
    ready, missing = client.get('/api/health').json()['models']
    assert ready['available'] and ready['message'] == m['message'] == 'Model analize hazır.'
    assert not missing['available'] and missing['message'] != ready['message']
    assert m['predicted_class'] == m['heatmap_class'] == max(m['probabilities'],key=m['probabilities'].get)
    assert 'threshold' not in m
    checkpoint.update(trained=False,smoke=True);torch.save(checkpoint,folder/'model.pt');api.CACHE.clear()
    r=client.post('/api/analyze',files={'file':('scan.png',b.getvalue(),'image/png')})
    assert not r.json()['models'][0]['available'];assert 'probabilities' not in r.json()['models'][0]
    api.CACHE.clear()

@pytest.mark.parametrize('scores,label', [
    ([.25,.20,.40,.15], 'notumor'),
    ([.388,.233,.378,.001], 'glioma'),
    ([.995,.002,.003,0], 'glioma'),
    ([.1,.7,.1,.1], 'meningioma'),
    ([.1,.1,.1,.7], 'pituitary'),
])
def test_single_class_decision(scores,label):
    from synapse.api import decision
    result=decision(scores)
    assert result['predicted_class']==result['raw_predicted_class']==label
    assert result['tumor_positive']==(label!='notumor')
    assert result['tumor_subtype']==(None if label=='notumor' else label)


def test_invalid_class_scores():
    from synapse.api import decision
    for scores in ([0,0,float('nan'),0],[.1,.1,.1,.1],[-1,1,1,0],[.5,.5]):
        with pytest.raises(ValueError): decision(scores)


def test_colab_notebook_code_compiles():
    from synapse.colab import notebook
    for i,cell in enumerate(notebook()['cells']):
        if cell['cell_type']=='code': compile(''.join(cell['source']),f'colab_cell_{i}','exec')

def test_colab_import_rejects_unsafe_entries(tmp_path,monkeypatch):
    import zipfile
    import synapse.colab as colab
    monkeypatch.setattr(colab,'ART',tmp_path)
    (tmp_path/'manifest.json').write_text('{}')
    archive=tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z: z.writestr('../escape.py','print(1)')
    with pytest.raises(ValueError,match='Unexpected archive'): colab.import_results(archive,[])

def test_colab_import_valid_checkpoint(tmp_path,monkeypatch):
    import hashlib,zipfile,torch
    import synapse.colab as colab
    from synapse.models import build
    from synapse.common import save,read
    monkeypatch.setattr(colab,'ART',tmp_path/'local');colab.ART.mkdir()
    manifest=b'{"parts":{}}';(colab.ART/'manifest.json').write_bytes(manifest)
    name='resnet18-baseline-42'
    config=dict(name='resnet18',variant='baseline',seed=42,classes=CLASSES,pretrained=True,no_pretrained=False,
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),temperature=1.,thresholds=[dict(target=.95,achieved=True,threshold=.5)])
    checkpoint=tmp_path/'synthetic.pt'
    # This synthetic fixture tests portability only; it is not a trained research model.
    torch.save(dict(trained=True,smoke=False,config=config,state_dict=build('resnet18',False).state_dict()),checkpoint)
    result=dict(smoke=False,config=config,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    result_path=tmp_path/'result.json';save(result_path,result)
    archive=tmp_path/'results.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('artifacts/manifest.json',manifest)
        z.write(checkpoint,f'artifacts/runs/{name}/model.pt')
        z.write(result_path,f'artifacts/runs/{name}/result.json')
        z.writestr(f'artifacts/runs/{name}/predictions.json','{}')
    colab.import_results(archive,[name])
    assert read(colab.ART/'resnet18.json')['checkpoint']==f'runs/{name}/model.pt'
    assert (colab.ART/'runs'/name/'model.pt').exists()

def test_validation_only_never_loads_test_images(tmp_path,monkeypatch):
    import argparse,torch
    import synapse.train as training
    from synapse.common import save,read
    data=tmp_path/'images';data.mkdir();art=tmp_path/'artifacts';art.mkdir()
    rows=[]
    for i,c in enumerate(CLASSES):
        path=data/f'{i}.png';Image.new('RGB',(40,40),(40+i*40,60,90)).save(path)
        rows.append(dict(path=path.name,label=c,group=str(i)))
    parts={name:list(rows) for name in ['train','selection','calibration','threshold']}
    parts['test']=[dict(path='DO_NOT_READ.png',label='notumor',group='test')]
    save(art/'manifest.json',dict(protocol='supplied-testing-group-split-7200-v1',supplied_test=True,parts=parts))
    monkeypatch.setattr(training,'ART',art);monkeypatch.setattr(training,'DATA',data)
    monkeypatch.setattr(training,'build',lambda *a,**kw:torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,4)))
    args=argparse.Namespace(smoke=False,no_pretrained=True,threads=1,device='cpu',batch_size=4,freeze=False,lr=1e-4,resume=False,epochs=1,bootstrap=10,validation_only=True)
    training.run(args,'resnet18',42,'augmentation')
    folder=art/'runs/resnet18-augmentation-42'
    result=read(folder/'result.json')
    assert result['evaluation_scope']=='validation_only'
    assert result['selection_metrics']['accuracy']>=0
    assert 'evaluations' not in result and not (folder/'predictions.json').exists()

def test_old_manifest_rejected(tmp_path,monkeypatch):
    import pytest
    import synapse.train as training
    from synapse.common import save
    monkeypatch.setattr(training,'ART',tmp_path)
    save(tmp_path/'manifest.json',dict(protocol='custom-image-group-split-v1',parts={}))
    with pytest.raises(ValueError,match='balanced7200'):
        training.verify_manifest()


def test_lr_early_stop_and_resume(tmp_path,monkeypatch):
    import argparse,torch
    import synapse.train as module
    from synapse.common import save,read
    for key in ('DATA','ART','build','infer'):
        monkeypatch.setattr(module,key,getattr(module,key))
    data=tmp_path/'images';data.mkdir();art=tmp_path/'artifacts';art.mkdir()
    rows=[]
    for i,c in enumerate(CLASSES):
        path=data/f'{i}.png';Image.new('RGB',(40,40),(40+i*40,60,90)).save(path)
        rows.append(dict(path=path.name,label=c,group=str(i)))
    parts={name:list(rows) for name in ['train','selection','calibration','threshold']}
    parts['test']=[dict(path='DO_NOT_READ.png',label='notumor',group='test')]
    save(art/'manifest.json',dict(protocol='supplied-testing-group-split-7200-v1',supplied_test=True,parts=parts))
    module.DATA=data;module.ART=art
    module.build=lambda *a,**kw:torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,4))
    module.infer=lambda *a,**kw:(np.zeros((4,4),dtype=np.float32),np.arange(4),0.)
    args=argparse.Namespace(smoke=False,no_pretrained=True,threads=1,device='cpu',batch_size=4,freeze=False,lr=1e-4,resume=False,epochs=15,bootstrap=10,validation_only=True)
    module.run(args,'resnet18',42,'robust')
    folder=art/'runs/resnet18-robust-42';result=read(folder/'result.json')
    assert len(result['history'])==7
    assert result['history'][-1]['lr']<result['history'][0]['lr']
    assert result['evaluation_scope']=='validation_only' and not (folder/'predictions.json').exists()
    saved=torch.load(folder/'progress.pt',weights_only=True)
    assert len(saved['history'])==7 and 'scheduler' in saved
    args.resume=True
    module.run(args,'resnet18',42,'robust')
    assert len(read(folder/'result.json')['history'])==7

def test_final_evaluation_saved_checkpoints_only(tmp_path,monkeypatch):
    import hashlib,torch
    import synapse.finalize as final
    import synapse.train as training
    from synapse.common import save,read
    art=tmp_path/'artifacts';art.mkdir();data=tmp_path/'images';data.mkdir();rows=[]
    for i,c in enumerate(CLASSES):
        path=data/f'{i}.png';Image.new('RGB',(40,40),(40+i*40,60,90)).save(path)
        rows.append(dict(path=path.name,label=c,group=str(i),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save(art/'manifest.json',dict(parts=dict(test=rows)))
    mh=hashlib.sha256((art/'manifest.json').read_bytes()).hexdigest()
    monkeypatch.setattr(training,'ART',art);monkeypatch.setattr(training,'DATA',data)
    def tiny(*a,**kw):return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,4))
    monkeypatch.setattr(final,'build',tiny)
    monkeypatch.setattr(final,'verify_manifest',lambda: read(art/'manifest.json'))
    # Deliberately synthetic fixtures: test the evaluator, not model performance.
    for variant in ['baseline','lr_earlystop']:
        name=f'densenet121-{variant}-42';folder=art/'runs'/name;folder.mkdir(parents=True)
        cfg=dict(name='densenet121',seed=42,variant=variant,epochs=15,batch_size=16,lr=.0001,freeze=False,pretrained=True,temperature=1.,classes=CLASSES,manifest_sha256=mh,
            thresholds=[dict(target=t,threshold=.5,achieved=True) for t in [.9,.95,.99]])
        if variant=='lr_earlystop':cfg.update(scheduler='test fixture',early_stopping_patience=4)
        torch.save(dict(trained=True,smoke=False,config=cfg,state_dict=tiny().state_dict()),folder/'model.pt')
        save(folder/'result.json',dict(config=cfg,smoke=False,evaluation_scope='validation_only',history=[dict(epoch=1,val_loss=.2,val_accuracy=.5)],checkpoint_sha256=hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()))
    archive=final.finalize(art,seeds=(42,),device='cpu',repeats=3)
    assert archive.exists()
    report=read(art/'dense_method_test_comparison.json')
    assert len(report['summary'])==2 and report['plan']['deployment_candidate']=='densenet121-lr_earlystop-42'
    for variant in ['baseline','lr_earlystop']:
        folder=art/'runs'/f'densenet121-{variant}-42'
        assert read(folder/'result.json')['evaluation_scope']=='final_test'
        assert read(folder/'pre_final_result.json')['evaluation_scope']=='validation_only'
    # A retry reuses saved predictions; no model inference is permitted.
    monkeypatch.setattr(final,'build',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Unexpected repeat inference')))
    final.finalize(art,seeds=(42,),device='cpu',repeats=3)
