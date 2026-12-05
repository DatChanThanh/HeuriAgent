"""Search entry point. Requires an existing MobileNetV2 checkpoint; never opens test data."""
import argparse,json,random,os
from pathlib import Path
import numpy as np
import torch

def read_config(path):
    path = Path(path)
    cfg = json.loads(path.read_text())
    # Resolve only the live configuration; saved run configs remain self-contained.
    dataset_file = cfg.pop('dataset_config', None)
    if dataset_file is not None:
        import yaml
        dataset = yaml.safe_load((path.parent / dataset_file).read_text())
        cfg['data'] = {**dataset['data'], **cfg.get('data', {})}
        cfg['dataset_metadata'] = {k:v for k,v in dataset.items() if k != 'data'}
    return cfg
def device_for(): return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def main():
    from graph.evolution_cycle import run_evolution,CONFIGS
    from tools.real_env import validate_paths
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.json'); p.add_argument('--run-dir',required=True); p.add_argument('--configuration',choices=CONFIGS); p.add_argument('--seed',type=int)
    for split in ('train','validation','test'): p.add_argument('--'+split)
    p.add_argument('--checkpoint'); p.add_argument('--allow-generated-code',action='store_true',help='Only run in isolated research environment. AST checks are not a security sandbox.')
    a=p.parse_args(); cfg=read_config(a.config)
    for split in ('train','validation','test'):
        if getattr(a,split): cfg['data'][split]=getattr(a,split)
    if a.checkpoint: cfg['training']['checkpoint']=a.checkpoint
    if a.configuration: cfg['configuration']=a.configuration
    if a.seed is not None: cfg['seed']=a.seed
    validate_paths(cfg)
    if not a.allow_generated_code: p.error('Run inside an isolated environment, then explicitly pass --allow-generated-code')
    if cfg['configuration'] in ('full','no_roles','mixed_rag') and cfg['xai']['frequency_axis'] not in ('low_at_bottom','low_at_top','centered_signed'): p.error('Set xai.frequency_axis based on actual SPWVD exporter')
    seed_everything(cfg['seed']); print(run_evolution(cfg,a.run_dir,device_for()))
if __name__=='__main__': main()
