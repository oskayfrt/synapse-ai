"""Compatibility helper for the original Colab trainer only."""
from pathlib import Path

edits=[
    ("p=argparse.ArgumentParser();", "p=argparse.ArgumentParser(); p.add_argument('--validation-only',action='store_true');"),
    ("if not(smoke and k=='test')", "if not((smoke or getattr(args,'validation_only',False)) and k=='test')"),
    ("    if not smoke:\n", "    if not smoke and not getattr(args,'validation_only',False):\n"),
    ("    save(output/'result.json',result);", "    result['evaluation_scope']='validation_only' if getattr(args,'validation_only',False) else 'final_test'\n    save(output/'result.json',result);"),
]

def validation_trainer(source):
    source=source.replace('\r\n','\n')
    if '--validation-only' not in source:
        for old,new in edits:
            if source.count(old)!=1:
                raise ValueError('Unsupported legacy trainer')
            source=source.replace(old,new,1)
    compile(source,'validation_trainer','exec')
    return source

if __name__=='__main__':
    folder=Path('/content/synapse_ai/synapse')
    code=validation_trainer((folder/'train.py').read_text(encoding='utf-8-sig'))
    (folder/'train_validation.py').write_text(code,encoding='utf8')
    print('python -m synapse.train_validation --models densenet121 --variants augmentation --validation-only')
