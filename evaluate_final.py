"""Evaluate the user-supplied final heuristic with a compatible MobileNetV2 checkpoint.
Separate from search: results are new measurements, not the historical paper values.
"""
import argparse,json,hashlib,time
from pathlib import Path
import torch
from main import read_config,device_for,seed_everything
from tools.real_env import make_loader,validate_paths
from tools.frozen_models import load_frozen,FrozenEnhancedClassifier
from tools.frozen_training import evaluate_classifier
from tools.final_heuristic import HeuristicEnhancer,estimate_heuristic_flops
from tools.flops_budget import check_heuristic,BudgetedHeuristic

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/default.json');p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--output',required=True);p.add_argument('--checkpoint');a=p.parse_args()
    cfg=read_config(a.config)
    if a.checkpoint: cfg['training']['checkpoint']=a.checkpoint
    validate_paths(cfg); seed_everything(cfg['seed']); device=device_for()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    loader=make_loader(cfg,a.split);base=load_frozen(cfg['training']['checkpoint'],device)
    gate=check_heuristic(HeuristicEnhancer(),device=device,max_flops=cfg['search']['flops_limit'])
    enhanced=FrozenEnhancedClassifier(BudgetedHeuristic(HeuristicEnhancer().to(device),cfg['search']['flops_limit']),base).to(device).eval()
    results={'split':a.split,'baseline':evaluate_classifier(base,loader,device),'enhanced':evaluate_classifier(enhanced,loader,device),'operator_gate':gate,'original_analytical_flops':estimate_heuristic_flops(),'device':str(device)}
    with open(cfg['training']['checkpoint'],'rb') as f: results['checkpoint_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    (out/'results.json').write_text(json.dumps(results,indent=2));print(results)
if __name__=='__main__':main()
