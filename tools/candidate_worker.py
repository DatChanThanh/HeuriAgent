"""Run reviewed candidate in a disposable process. Not an OS-level sandbox."""
import argparse,json,traceback
from pathlib import Path
import torch
from tools.candidate_validation import compile_candidate
from tools.real_env import make_loader,make_dataset
from tools.frozen_models import load_frozen,FrozenEnhancedClassifier
from tools.frozen_training import evaluate_classifier
from tools.xai_engine import run_feedback

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--code',required=True); p.add_argument('--output',required=True); p.add_argument('--mode',choices=['validation','xai','test'],required=True); p.add_argument('--indices'); a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text()); result={'valid':False,'executable':False}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        heuristic,gate=compile_candidate(Path(a.code).read_text(),cfg,device); result.update(valid=True,gate=gate)
        # Persist gate result separately so timeout does not destroy this evidence.
        Path(a.output).write_text(json.dumps(result,indent=2))
        model=FrozenEnhancedClassifier(heuristic,load_frozen(cfg['training']['checkpoint'],device)).to(device).eval()
        if a.mode=='xai':
            ds=make_dataset(cfg,'validation'); result['xai']=run_feedback(model,ds,json.loads(Path(a.indices).read_text()),cfg,device)
        else:
            result.update(evaluate_classifier(model,make_loader(cfg,a.mode),device))
        result['executable']=True
    except Exception as e: result['error']=f'{type(e).__name__}: {e}'
    Path(a.output).write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
