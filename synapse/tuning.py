"""Build an isolated selection-only LR/early-stop experiment from a known trainer."""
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
