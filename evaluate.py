"""Held-out evaluation only after freezing selection; no use of test accuracy for search."""
import argparse,ast,json,hashlib
from pathlib import Path
from main import read_config,device_for
from tools.real_env import validate_paths,make_loader
from tools.frozen_models import load_frozen
from tools.frozen_training import evaluate_classifier
from graph.evolution_cycle import worker

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',required=True); p.add_argument('--output',required=True); p.add_argument('--allow-generated-code',action='store_true'); a=p.parse_args()
    root=Path(a.run_dir); cfg=read_config(root/'config.json'); metrics=json.loads((root/'metrics.json').read_text()); validate_paths(cfg)
    if not a.allow_generated_code: p.error('Use isolated environment and --allow-generated-code')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    expected=json.loads((root/'baseline.json').read_text())['checkpoint_sha256']
    with open(cfg['training']['checkpoint'],'rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=expected: raise ValueError('Checkpoint changed after search')
    device=device_for(); model=load_frozen(cfg['training']['checkpoint'],device)
    baseline=evaluate_classifier(model,make_loader(cfg,'test'),device); del model
    result={'baseline_test':baseline,'selection_metric':metrics['best_validation_accuracy_pct']}
    if metrics['selected_heuristic']:
        code=(root/'best_heuristic.py').read_text(); result['enhanced_test']=worker(cfg,code,out/'enhanced','test'); result['heuristic_sha256']=hashlib.sha256(code.encode()).hexdigest()
    else: result['enhanced_test']=baseline; result['note']='No candidate exceeded baseline validation accuracy'
    (out/'test_metrics.json').write_text(json.dumps(result,indent=2)); print(result)
if __name__=='__main__':main()
