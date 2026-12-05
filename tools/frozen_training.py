"""Checkpoint selection exclusively by validation cross-entropy."""
import json
from pathlib import Path
import torch
from torch import nn
from tools.frozen_models import BaseWaveformClassifier

@torch.no_grad()
def evaluate_classifier(model, loader, device):
    model.eval(); total=correct=0; loss_sum=0.
    for x,y in loader:
        x,y=x.to(device).float(),y.to(device)
        logits=model(x)
        if not torch.isfinite(logits).all(): raise ValueError('Nonfinite logits')
        loss_sum += nn.functional.cross_entropy(logits,y,reduction='sum').item()
        correct += (logits.argmax(1)==y).sum().item(); total += y.numel()
    if not total: raise ValueError('Empty split')
    return {'accuracy':correct/total,'loss':loss_sum/total,'n':total}


def train_base_model(train_loader, validation_loader, cfg, device):
    t=cfg['training']; path=Path(t['checkpoint']); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(f'Refusing to overwrite checkpoint: {path}')
    model=BaseWaveformClassifier(weights=t['weights']).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=t['lr'])
    best=float('inf'); stale=0; history=[]
    for epoch in range(1,t['epochs']+1):
        model.train()
        for x,y in train_loader:
            x,y=x.to(device).float(),y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(x),y)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); opt.step()
        val=evaluate_classifier(model,validation_loader,device)
        history.append({'epoch':epoch,**val}); print(history[-1],flush=True)
        if val['loss'] < best:
            best=val['loss']; stale=0
            torch.save({'architecture':'mobilenet_v2','state_dict':model.state_dict(),'epoch':epoch,'validation':val,'seed':cfg['seed']},path)
        else: stale+=1
        if stale>=t['patience']: break
    path.with_suffix('.training.json').write_text(json.dumps(history,indent=2))
    return path
