from pathlib import Path
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class BaseWaveformClassifier(nn.Module):
    def __init__(self, num_classes=12, weights=None):
        super().__init__()
        self.cnn_backbone = mobilenet_v2(weights=MobileNet_V2_Weights[weights] if weights else None)
        self.cnn_backbone.classifier[1] = nn.Linear(self.cnn_backbone.last_channel, num_classes)
    def forward(self,x): return self.cnn_backbone(x)


def load_frozen(path, device):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt.get('architecture') != 'mobilenet_v2':
        raise ValueError('Expected a new MobileNetV2 checkpoint, not a legacy LightweightCNN checkpoint')
    model = BaseWaveformClassifier()
    model.load_state_dict(ckpt['state_dict'], strict=True)
    return model.to(device).eval().requires_grad_(False)

class FrozenEnhancedClassifier(nn.Module):
    def __init__(self, heuristic, backbone):
        super().__init__()
        self.heuristic = heuristic.eval().requires_grad_(False)
        self.cnn_backbone = backbone.eval().requires_grad_(False)
    def forward(self,x):
        y = self.heuristic(x.float())
        if not isinstance(y,torch.Tensor) or y.shape != x.shape or y.dtype != torch.float32:
            raise ValueError('Heuristic must preserve shape and float32 dtype')
        if not torch.isfinite(y).all(): raise ValueError('Nonfinite heuristic output')
        return self.cnn_backbone(y)
