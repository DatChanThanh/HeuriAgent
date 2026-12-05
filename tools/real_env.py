"""Three independent SPWVD ImageFolder splits; keep the original class IDs."""
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

EXPECTED_CLASSES = ['B-FM','DSBAM','BPSK','QPSK','16-QAM','PAM4','GFSK','CPFSK','LFM','Rect','Barker','StepFM']
FOLDER_MAPPING = {c:c for c in EXPECTED_CLASSES}
FOLDER_MAPPING['DSB-AM'] = 'DSBAM'

class StrictMappedImageFolder(datasets.ImageFolder):
    def find_classes(self, directory):
        names = sorted(p.name for p in Path(directory).iterdir() if p.is_dir())
        mapped = [FOLDER_MAPPING.get(n) for n in names]
        if len(names) != 12 or set(mapped) != set(EXPECTED_CLASSES):
            raise ValueError(f'{directory}: expected exactly the 12 waveform classes, got {names}')
        return names, {n:EXPECTED_CLASSES.index(FOLDER_MAPPING[n]) for n in names}


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)


def make_dataset(cfg, split):
    if split not in ('train','validation','test'):
        raise ValueError(split)
    root = Path(cfg['data'][split]).expanduser().resolve(strict=True)
    steps = []
    if cfg['data'].get('image_mode') == 'grayscale_rgb':
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps += [transforms.Resize(tuple(cfg['data'].get('image_size', [224,224]))), transforms.ToTensor(),
              transforms.Normalize(cfg['data']['mean'], cfg['data']['std'])]
    transform = transforms.Compose(steps)
    return StrictMappedImageFolder(root, transform=transform)


def validate_paths(cfg):
    paths = [Path(cfg['data'][s]).expanduser().resolve(strict=True) for s in ('train','validation','test')]
    for i,a in enumerate(paths):
        for b in paths[i+1:]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError('Train, validation and test must have distinct, non-nested roots')
    for name,path in zip(('train','validation','test'),paths): cfg['data'][name]=str(path)
    return paths


def make_loader(cfg, split):
    ds = make_dataset(cfg, split)
    workers = cfg['data']['workers']
    return DataLoader(ds, batch_size=cfg['data']['batch_size'], shuffle=split=='train',
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers>0, worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(cfg['seed']))


def get_real_dataloaders(cfg):
    """Explicit three-way loader for external scripts. Search never calls this."""
    validate_paths(cfg)
    return tuple(make_loader(cfg,s) for s in ('train','validation','test'))
