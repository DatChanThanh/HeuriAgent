"""Three paths required; test is deliberately not loaded during training."""
import argparse
from main import read_config, seed_everything, device_for
from tools.real_env import validate_paths, make_loader
from tools.frozen_training import train_base_model

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/default.json')
    for split in ('train','validation','test'): p.add_argument('--'+split)
    p.add_argument('--checkpoint'); p.add_argument('--seed',type=int); args=p.parse_args()
    cfg=read_config(args.config)
    for split in ('train','validation','test'):
        if getattr(args,split): cfg['data'][split]=getattr(args,split)
    if args.checkpoint: cfg['training']['checkpoint']=args.checkpoint
    if args.seed is not None: cfg['seed']=args.seed
    validate_paths(cfg); seed_everything(cfg['seed'])
    train_base_model(make_loader(cfg,'train'),make_loader(cfg,'validation'),cfg,device_for())
    print('Test held out. Use evaluate.py after locking the selected heuristic.')
if __name__=='__main__': main()
