"""Isolated preparation and Colab workflow for a supplied Training/Testing archive."""
import argparse
import copy
import hashlib
import json
import random
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from .common import ROOT, CLASSES, read, save

DATASET = ROOT / 'datasets' / 'balanced7200'
OUTPUT = ROOT / 'output' / 'colab'


def overlap_counts(rows):
    result = {}
    for field in ['sha256', 'pixel_hash', 'group']:
        grouped = defaultdict(list)
        for row in rows:
            if field in row:
                grouped[row[field]].append(row)
        crosses = [group for group in grouped.values() if {row['source_split'] for row in group} == {'Training', 'Testing'}]
        result[field] = dict(groups=len(crosses),
                             training_images=sum(row['source_split'] == 'Training' for group in crosses for row in group),
                             testing_images=sum(row['source_split'] == 'Testing' for group in crosses for row in group))
    return result


def extract(archive, destination):
    """Validate the complete archive before writing any image; never overwrite data."""
    destination = Path(destination)
    entries = []
    names = set()
    with zipfile.ZipFile(archive) as bundle:
        if sum(info.file_size for info in bundle.infolist()) > 2_000_000_000:
            raise ValueError('Archive exceeds the preparation size limit')
        for info in bundle.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename.replace('\\', '/'))
            if path.is_absolute() or '..' in path.parts or ':' in str(path):
                raise ValueError('Unsafe archive path')
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Archive symlinks are not accepted')
            if len(path.parts) != 3 or path.parts[0] not in ['Training', 'Testing'] or path.parts[1] not in CLASSES:
                raise ValueError(f'Unexpected dataset layout: {path}')
            if path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                raise ValueError(f'Unexpected image type: {path}')
            target = destination / path.parts[1] / path.parts[0] / path.name
            key = target.as_posix().casefold()
            if key in names:
                raise ValueError('Duplicate archive destination')
            names.add(key)
            if target.exists() and hashlib.sha256(target.read_bytes()).digest() != hashlib.sha256(bundle.read(info)).digest():
                raise ValueError(f'Existing dataset differs: {target.name}')
            entries.append((info, target))
        for info, target in entries:
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(bundle.read(info))
    return len(entries)


def fixed_split(report, out, seed=42):
    """Keep supplied Testing membership; remove any matching Training groups."""
    report = copy.deepcopy(report)
    grouped = defaultdict(list)
    for row in report['rows']:
        row['source_split'] = PurePosixPath(row['path']).parts[1]
        grouped[row['group']].append(row)
    reasons = Counter()
    for rows in grouped.values():
        crosses = {row['source_split'] for row in rows} == {'Training', 'Testing'}
        for row in rows:
            if row['excluded']:
                row['exclusion_reason'] = 'conflicting_labels'
            elif crosses and row['source_split'] == 'Training':
                row['excluded'] = True
                row['exclusion_reason'] = 'similar_to_supplied_test'
            if row['excluded']:
                reasons[row['exclusion_reason']] += 1
    report['excluded_count'] = sum(row['excluded'] for row in report['rows'])
    report['exclusion_reasons'] = dict(reasons)
    report['training_testing_overlap'] = overlap_counts(report['rows'])
    report['supplied_test_preserved'] = not any(row['excluded'] and row['source_split'] == 'Testing' for row in report['rows'])
    report['source_split_counts'] = {key: sum(row['source_split'] == key for row in report['rows']) for key in ['Training', 'Testing']}
    parts = {key: [] for key in ['train', 'selection', 'calibration', 'threshold', 'test']}
    fractions = {'train': .75, 'selection': .10, 'calibration': .075, 'threshold': .075}
    rng = random.Random(seed)
    for label in CLASSES:
        groups = []
        for rows in grouped.values():
            eligible = [row for row in rows if not row['excluded'] and row['label'] == label]
            testing = [row for row in eligible if row['source_split'] == 'Testing']
            parts['test'].extend(testing)
            training = [row for row in eligible if row['source_split'] == 'Training']
            if training:
                groups.append(training)
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        total = sum(map(len, groups))
        used = Counter()
        for group in groups:
            dest = max(fractions, key=lambda key: fractions[key] * total - used[key])
            parts[dest].extend(group)
            used[dest] += len(group)
    for key, rows in parts.items():
        if {row['label'] for row in rows} != set(CLASSES):
            raise ValueError(f'{key}: insufficient independent groups for all classes')
    owners = {}
    for key, rows in parts.items():
        for row in rows:
            if row['group'] in owners and owners[row['group']] != key:
                raise ValueError('Duplicate group crosses partitions')
            owners[row['group']] = key
    manifest = dict(protocol='supplied-testing-group-split-7200-v1', seed=seed, patient_level=False,
                    official_test=False, supplied_test=True, parts=parts,
                    training_pool_fractions=fractions,
                    audit_fingerprint=hashlib.sha256(json.dumps(report['rows'], sort_keys=True).encode()).hexdigest(),
                    limitation='Supplied Testing membership is not independently verified as official or patient-disjoint. Similarity grouping is heuristic.')
    report['partition_class_counts'] = {key: dict(Counter(row['label'] for row in rows)) for key, rows in parts.items()}
    save(Path(out) / 'audit.json', report)
    save(Path(out) / 'manifest.json', manifest)
    return report, manifest


def notebook():
    from .colab import notebook as original_notebook
    nb = original_notebook()
    # Reuse the established installation/upload/resume guards with isolated names.
    for cell in nb['cells']:
        text = ''.join(cell['source'])
        text = text.replace('synapse-colab-data.zip', 'synapse-7200-data.zip').replace('7.700', '7.200')
        text = text.replace("EXPERIMENT='synapse-v1'", "EXPERIMENT='synapse-balanced7200-v1'")
        text = text.replace("PROJECT=Path('/content/synapse_ai')", "PROJECT=Path('/content/synapse_7200')")
        text = text.replace("os.environ['SYNAPSE_ARTIFACTS']=str(ARTIFACTS)", "os.environ['SYNAPSE_ARTIFACTS']=str(ARTIFACTS)\nos.environ['SYNAPSE_DATA']=str(PROJECT/'datasets/balanced7200/images')")
        text = text.replace("'--device','cuda','--threads','2','--resume'", "'--device','cuda','--threads','2','--resume','--validation-only'")
        text = text.replace("lr=1e-4)", "lr=1e-4,validation_only=True)")
        text = text.replace("lr=1e-4,validation_only=True)", "lr=1e-4,validation_only=True,manifest_sha256=hashlib.sha256((ARTIFACTS/'manifest.json').read_bytes()).hexdigest())")
        cell['source'] = text.splitlines(True)
    def md(text):
        return dict(cell_type='markdown', metadata={}, source=text.splitlines(True))
    def code(text):
        return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.splitlines(True))
    nb['cells'][0] = md('''# Synapse AI — Yeni 7.200 görüntülük veri seti

**T4 GPU seçin. Hücreleri sırayla çalıştırın.** Bu notebook eski deneyden ayrıdır.
İlk eğitim ImageNet ön eğitimli ResNet18 ve DenseNet121, seed 42, 15 epoch ile başlar.
Training havuzundan seçim/kalibrasyon/eşik bölümleri ayrılmıştır. Benzer gruplar bölünmez.
Testing görüntüleri eğitime taşınmaz. Teste benzeyen Training görüntüleri dışlanır.
Nihai sayılar ZIP içindeki `artifacts/audit.json` denetimine bağlıdır; denge zorla oluşturulmaz.
Hasta düzeyinde ayrım doğrulanmamıştır. Klinik tanı için değildir.
''')
    nb['cells'][2] = md('''## 2. Yeni veri paketini yükleyin
Yalnız **synapse-7200-data.zip** seçin. İndirdiğiniz ham `archive.zip` veya eski 7.700 görüntülük paketi seçmeyin.
Paket yeni veri, denetim, sabit manifest ve eğitim kodunu içerir. Eski model ağırlıkları içermez.
''')
    # Replace test reporting/export with validation reporting and an explicit final gate.
    index = next(i for i, cell in enumerate(nb['cells']) if '## Sonuçları incele' in ''.join(cell['source']))
    nb['cells'] = nb['cells'][:index]
    nb['cells'].extend([
        md('''## 6. Eğitim sonuçları — yalnız doğrulama
Bu aşamada son test değerlendirilmez. Ayar değişikliği gerekiyorsa yalnız seçim kaybını kullanın.
Bu başlangıç karşılaştırması tek seed içerir; üç seed tekrarı yerine geçmez.
Baseline koşusunda sıcaklık 1’dir; kalibrasyon varyantı ayrıca planlanabilir.
'''),
        code("""for path in sorted((ARTIFACTS/'runs').glob('*/result.json')):
    r=json.loads(path.read_text())
    best=min(r['history'],key=lambda epoch:epoch['val_loss'])
    print(path.parent.name, '| en iyi epoch:', best['epoch'], '| seçim kaybı:',round(best['val_loss'],5), '| seçim doğruluğu:',round(best['val_accuracy']*100,3))
print('Eğitim tamamlandıysa bu çıktıyı paylaşın. Son test hücresini henüz açmayın.')
"""),
        md('''## 7. Son test — şimdilik KAPALI
Eğitim ayarları ve adaylar kesinleşince `RUN_FINAL_TEST=True` yapın.
Bu hücre yeniden eğitim yapmaz; sabit checkpointleri değerlendirir. Test sonuçlarıyla ayar/model seçmeyin.
İlk deneme için iki mimari, baseline ve seed42 önceden belirlenmiştir.
'''),
        code("""RUN_FINAL_TEST=False
if RUN_FINAL_TEST:
    if MODELS!=['resnet18','densenet121'] or SEEDS!=[42] or VARIANTS!=['baseline']:
        raise ValueError('Bu final planı yalnız iki baseline / seed42 içindir. Yeni deney için ayrı plan hazırlayın.')
    subprocess.run([sys.executable,'-u','-m','synapse.balanced','evaluate','--device','cuda'],check=True)
else:
    print('Test kapalı. Önce eğitim çıktısını inceleyelim.')
"""),
        md('''## 8. Tamamlanmış sonuç paketini indirin
Yalnız son test tamamlandıktan sonra çalışır. Eğitim ilerlemeleri Drive’da kalır.
Dosyayı bilgisayarda açmayın veya eski modellerin üzerine kopyalamayın; yeni veri için ayrı içe aktarım yapılacak.
'''),
        code("""bundle=ARTIFACTS.parent/'synapse-7200-trained-models.zip'
if not bundle.exists():
    print('Henüz sonuç paketi yok. Eğitim bitince önce eğitim çıktısını paylaşın; son test daha sonra açılacak.')
else:
    files.download(str(bundle))
"""),
    ])
    nb['metadata']['colab']['name'] = 'Synapse_AI_7200.ipynb'
    return nb


def prepare(archive):
    from .audit import audit
    images = DATASET / 'images'
    artifacts = DATASET / 'artifacts'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    count = extract(archive, images)
    if count != 7200:
        raise ValueError(f'Expected 7200 images, found {count}')
    counts = Counter(tuple(path.relative_to(images).parts[:2]) for path in images.rglob('*') if path.is_file())
    expected = {(label, split): 1400 if split == 'Training' else 400 for label in CLASSES for split in ['Training', 'Testing']}
    if counts != expected:
        raise ValueError('Dataset class/split counts differ; use a fresh dataset directory')
    print('Görüntüler ayrı klasöre açıldı. Piksel ve yakın tekrar denetimi başlıyor...', flush=True)
    report = audit(images, artifacts)
    if report['broken']:
        raise ValueError('Broken images found; inspect the separate dataset audit before continuing')
    report['source_archive_sha256'] = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    report, manifest = fixed_split(report, artifacts)
    summary = {key: report[key] for key in ['total', 'valid', 'class_counts', 'broken', 'byte_duplicate_excess', 'pixel_duplicate_excess', 'near_pairs', 'excluded_count', 'exclusion_reasons', 'training_testing_overlap', 'supplied_test_preserved', 'partition_class_counts']}
    save(artifacts / 'summary.json', summary)
    package = package_dataset(images, artifacts)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print('Notebook:', OUTPUT / 'Synapse_AI_7200.ipynb')
    print('Paket:', package, '| MB:', round(package.stat().st_size / 1024**2, 1))


def package_dataset(images, artifacts):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT / 'Synapse_AI_7200.ipynb', notebook())
    package = OUTPUT / 'synapse-7200-data.zip'
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_STORED) as bundle:
        for source in sorted((ROOT / 'synapse').glob('*.py')):
            bundle.write(source, 'synapse/' + source.name)
        for name in ['audit.json', 'manifest.json', 'summary.json']:
            bundle.write(artifacts / name, 'artifacts/' + name)
        for source in sorted(images.rglob('*')):
            if source.is_file():
                bundle.write(source, 'datasets/balanced7200/images/' + source.relative_to(images).as_posix())
    return package


def evaluate(device='cuda'):
    import torch
    import numpy as np
    from scipy.special import softmax
    from torch.utils.data import DataLoader
    from .common import ART
    from .train import Images, infer, verify_manifest
    from .models import build
    from .evaluation import metrics, bootstrap
    torch.set_num_threads(2)
    manifest = verify_manifest()
    if manifest.get('protocol') != 'supplied-testing-group-split-7200-v1':
        raise ValueError('Wrong dataset protocol')
    manifest_hash = hashlib.sha256((ART / 'manifest.json').read_bytes()).hexdigest()
    names = [f'{name}-baseline-42' for name in ['resnet18', 'densenet121']]
    plan = dict(manifest_sha256=manifest_hash, runs=names, primary_target=.95, selection_basis='two architectures and seed42 fixed before final test')
    lock = ART / 'final_evaluation_plan_7200.json'
    if lock.exists() and read(lock) != plan:
        raise ValueError('Final evaluation plan differs')
    validated = []
    for name in names:
        folder = ART / 'runs' / name
        result = read(folder / 'result.json')
        cfg = result['config']
        if cfg.get('manifest_sha256') != manifest_hash or cfg.get('classes') != CLASSES or result.get('smoke'):
            raise ValueError('Checkpoint protocol mismatch')
        expected = dict(seed=42, variant='baseline', epochs=15, lr=1e-4, batch_size=16, freeze=False, pretrained=True, validation_only=True)
        if any(cfg.get(key) != value for key, value in expected.items()) or name != f"{cfg['name']}-baseline-42":
            raise ValueError('Training settings differ from the fixed final plan')
        if hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest() != result['checkpoint_sha256']:
            raise ValueError('Checkpoint hash mismatch')
        checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
        if checkpoint['config'] != cfg or not checkpoint.get('trained') or checkpoint.get('smoke'):
            raise ValueError('Invalid checkpoint')
        validated.append((folder, result, checkpoint))
    save(lock, plan)
    rows = manifest['parts']['test']
    loader = DataLoader(Images(rows), batch_size=16, shuffle=False, num_workers=0)
    groups = [row['group'] for row in rows]
    for folder, result, checkpoint in validated:
        cfg = result['config']
        if result.get('evaluation_scope') == 'final_test' and (folder / 'predictions.json').exists():
            print('Tamamlanmış test korunuyor:', folder.name, flush=True)
            continue
        model = build(cfg['name'], False).to(device)
        model.load_state_dict(checkpoint['state_dict'])
        z, y, seconds = infer(model, loader, torch.device(device))
        assert np.array_equal(y, [CLASSES.index(row['label']) for row in rows])
        p = softmax(z / cfg['temperature'], axis=1)
        if not (folder / 'pre_final_result.json').exists():
            save(folder / 'pre_final_result.json', result)
        result.update(evaluation_scope='final_test', inference_seconds=seconds, inference_ms_per_image=seconds / len(y) * 1000,
                      uncalibrated=metrics(y, softmax(z, axis=1)), fixed_threshold=metrics(y, p, .5), evaluations=[])
        for entry in cfg['thresholds']:
            if entry['achieved']:
                value = entry['threshold']
                result['evaluations'].append(dict(target=entry['target'], threshold=value, metrics=metrics(y, p, value),
                    ci=bootstrap(y, p, value, groups, 1000, 42) if entry['target'] == .95 else None))
        save(folder / 'predictions.json', dict(paths=[row['path'] for row in rows], groups=groups, y=y.tolist(), probabilities=p.tolist()))
        save(folder / 'result.json', result)
        print('Son test tamamlandı:', folder.name, flush=True)
        del model
    package = ART.parent / 'synapse-7200-trained-models.zip'
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_STORED) as bundle:
        bundle.write(ART / 'manifest.json', 'artifacts/manifest.json')
        for name in names:
            for filename in ['model.pt', 'result.json', 'predictions.json']:
                bundle.write(ART / 'runs' / name / filename, f'artifacts/runs/{name}/{filename}')
    print('Sonuç paketi:', package, flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('archive', type=Path)
    final = sub.add_parser('evaluate')
    final.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.archive)
    else:
        evaluate(args.device)


if __name__ == '__main__':
    main()
