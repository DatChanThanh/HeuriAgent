"""Adaptive Grad-CAM masks; no fixed spatial boxes, no LLM image interpretation.
The frequency axis and magnitude source MUST match the SPWVD export convention.
"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
TEMPLATES=json.loads((ROOT/'prompts/xai_feedback.json').read_text())
PRIORITY=('low_frequency','temporal_edge','general')


def balanced_indices(targets, n=5, seed=0, classes=12):
    rng=np.random.default_rng(seed); out=[]
    for c in range(classes):
        ids=np.flatnonzero(np.asarray(targets)==c)
        if len(ids)<n: raise ValueError(f'Class {c} has fewer than {n} validation samples')
        out.extend(sorted(rng.choice(ids,n,replace=False).tolist()))
    return out


def normalize_cam(cam):
    cam=np.asarray(cam,dtype=np.float64)
    if cam.ndim!=2 or not np.isfinite(cam).all(): return None
    spread=cam.max()-cam.min()
    if spread<=1e-8: return None
    return (cam-cam.min())/spread


def frequency_axis(kind,h):
    # pixel centers correspond to exported frequency ordering; confirm exporter.
    if kind=='low_at_bottom': return np.linspace(1,0,h)
    if kind=='low_at_top': return np.linspace(0,1,h)
    if kind=='centered_signed': return np.abs(np.linspace(-1,1,h))
    raise ValueError('Set xai.frequency_axis to confirmed SPWVD convention')


def focus_pattern(cam,magnitude,axis,threshold=.5):
    if cam is None: return None
    mag=np.asarray(magnitude,dtype=np.float64)
    if mag.shape!=cam.shape or not np.isfinite(mag).all() or (mag<0).any() or mag.sum()<=1e-8: return None
    mask=cam>=threshold
    if not mask.any(): return None
    f=frequency_axis(axis,cam.shape[0])[:,None]
    weights=cam*mask
    act=float((weights*f).sum()/weights.sum())
    ref=float((mag*f).sum()/mag.sum())
    # Mutually exclusive labels, low-frequency priority.
    if act<ref: label='low_frequency'
    elif mask[:,0].any() or mask[:,-1].any(): label='temporal_edge'
    else: label='general'
    return {'pattern':label,'activation_centroid':act,'reference_centroid':ref,'mask_fraction':float(mask.mean())}


def aggregate(observations,classes=12):
    counts={c:{p:0 for p in PRIORITY} for c in range(classes)}
    for c,row in observations:
        if row is not None: counts[c][row['pattern']]+=1
    if any(sum(v.values())==0 for v in counts.values()):
        return {'rule':'fallback','rates':None,'class_counts':counts,'feedback':TEMPLATES['fallback']}
    rates={p:sum(v[p]/sum(v.values()) for v in counts.values())/classes for p in PRIORITY}
    rule=max(PRIORITY,key=lambda p:rates[p]) # fixed tie priority
    return {'rule':rule,'rates':rates,'class_counts':counts,'feedback':TEMPLATES[rule]}


def last_conv(model):
    conv=[m for m in model.cnn_backbone.modules() if isinstance(m,torch.nn.Conv2d)]
    if not conv: raise ValueError('No convolutional layer')
    return conv[-1]


class XAIFeedbackEngine:
    def __init__(self, model, target_layer=None):
        self.model=model.eval(); self.target_layer=target_layer or last_conv(model)

    @torch.enable_grad()
    def cam(self,x,y):
        capture={}
        def hook(m,i,o):
            # Gradient at frozen feature layer; no weight updates or heuristic backprop.
            a=o.detach().requires_grad_(True); capture['a']=a; return a
        handle=self.target_layer.register_forward_hook(hook)
        try:
            logits=self.model(x.float()); a=capture['a']
            g=torch.autograd.grad(logits.gather(1,y[:,None]).sum(),a)[0]
            raw=F.relu((g.mean((-2,-1),keepdim=True)*a).sum(1,keepdim=True))
            raw=F.interpolate(raw,size=x.shape[-2:],mode='bilinear',align_corners=False)
            return normalize_cam(raw[0,0].detach().cpu().numpy())
        finally: handle.remove()


def load_magnitude(dataset,index,x,cfg):
    xc=cfg['xai']; source=xc['magnitude_source']
    if source=='sidecar':
        path=Path(dataset.samples[index][0]).with_suffix(xc['magnitude_suffix'])
        mag=np.load(path,allow_pickle=False)
        if mag.shape!=(224,224): raise ValueError(f'{path}: expected original magnitude 224x224')
        return np.abs(mag)
    if source=='grayscale_proxy':
        # Only valid if grayscale intensity is a verified monotonic magnitude encoding.
        mean=torch.tensor(cfg['data']['mean'])[:,None,None]
        std=torch.tensor(cfg['data']['std'])[:,None,None]
        return (x.cpu()*std+mean).clamp(0,1).mean(0).numpy()
    raise ValueError('Unknown magnitude source')


def run_feedback(model,dataset,indices,cfg,device):
    engine=XAIFeedbackEngine(model); obs=[]; rows=[]
    for idx in indices:
        c=int(dataset.targets[idx]); row=None; error=None
        try:
            x,y=dataset[idx]; mag=load_magnitude(dataset,idx,x,cfg)
            cam=engine.cam(x[None].to(device),torch.tensor([y],device=device))
            row=focus_pattern(cam,mag,cfg['xai']['frequency_axis'],cfg['xai']['activation_threshold'])
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        obs.append((c,row)); rows.append({'index':idx,'class':c,'focus':row,'error':error})
    return {**aggregate(obs),'observations':rows}
