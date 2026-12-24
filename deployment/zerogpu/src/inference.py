import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import Lock
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF
from matplotlib import colormaps
from .architecture import MQLGNet, calculate_mask_quality
from setup_models import sha256
from .baselines import GLOBAL_MODELS, build_global, cam_layer

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['COVID', 'Normal', 'Lung_Opacity', 'Viral Pneumonia']
DISPLAY_CLASSES = ['COVID-19', 'Normal', 'Lung Opacity', 'Viral Pneumonia']
SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
LOCK = Lock()
torch.set_num_threads(2)

@lru_cache(maxsize=1)
def load_model(experiment):
    config_path = ROOT / 'model_config.json'
    if not config_path.is_file():
        raise ValueError('Model files are not configured. Run setup_models.py first.')
    registry = json.loads(config_path.read_text(encoding='utf-8'))
    cfg = registry[experiment]
    path = ROOT / cfg['file']
    if not path.is_file() or sha256(path) != cfg['sha256']:
        raise ValueError('Model checkpoint missing or integrity check failed.')
    model = (build_global(experiment) if experiment in GLOBAL_MODELS else
             MQLGNet(fusion_mode=cfg['mode'], num_classes=4, pretrained=False, classifier_dropout=0.2))
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()

def prepare(image, mask):
    if image is None or mask is None:
        raise ValueError('Upload both a chest X-ray and its matching lung mask.')
    # Match the recovered grayscale evaluation representation in the notebook.
    image = np.array(image.convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    mask = (np.array(mask.convert('L').resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 127).astype(np.uint8)
    lung = (image * mask).astype(np.uint8)
    def normalize(a):
        return TF.normalize(TF.to_tensor(Image.fromarray(a).convert('RGB')), MEAN, STD)
    q = calculate_mask_quality(mask)
    planes = torch.from_numpy(q)[:, None, None].expand(4, SIZE, SIZE)
    packed = torch.cat([normalize(image), normalize(lung), planes]).unsqueeze(0)
    return packed, image, mask, lung, q

def overlay(base, raw):
    # Each branch is normalized independently; intensities are not comparable across branches.
    lo, hi = float(raw.min()), float(raw.max())
    if hi - lo <= 1e-8:
        return Image.fromarray(base).convert('RGB'), True
    cam = (raw - lo) / (hi - lo)
    colors = (colormaps['jet'](cam)[..., :3] * 255).astype(np.uint8)
    rgb = np.repeat(base[..., None], 3, axis=2)
    return Image.fromarray(np.uint8(np.clip(.6 * rgb + .4 * colors, 0, 255))), False

def predict(experiment, image, mask=None, explain=False, device="cpu"):
    if experiment in GLOBAL_MODELS:
        return predict_global(experiment, image, explain, device=device)
    x, original, binary, lung, q = prepare(image, mask)
    with LOCK:
        # Keep the verified cached checkpoint on CPU. GPU copies live only
        # during the current allocated callback; never cache CUDA tensors.
        model = load_model(experiment)
        if str(device) != "cpu":
            model = deepcopy(model).to(device)
        x = x.to(device)
        cams = None
        if explain:
            captured = {}
            def hook(_module, _inputs, output):
                captured['activation'] = output
            handle = model.features[-1].register_forward_hook(hook)
            try:
                with torch.enable_grad():
                    details = model(x.requires_grad_(True), return_details=True)
                    logits = details['logits']
                    pred = int(logits.argmax(dim=1).item())
                    activation = captured['activation']
                    grad = torch.autograd.grad(logits[0, pred], activation)[0]
                    cam = torch.relu((grad.mean((2, 3), keepdim=True) * activation).sum(1))
                    cams = F.interpolate(cam[:, None], size=(SIZE, SIZE), mode='bilinear', align_corners=False)[:, 0].detach().cpu().numpy()
                    assert cams.shape[0] == 2
            finally:
                handle.remove()
        else:
            with torch.inference_mode():
                details = model(x, return_details=True)
        probabilities = torch.softmax(details['logits'].detach().float(), dim=1)[0].cpu().numpy()
        alpha = float(details['alpha'].detach().item())
    pred = int(probabilities.argmax())
    warning = []
    if q[3] == 0:
        warning.append('Mask coverage is outside the original model’s validity rule. Its prediction may be unreliable.')
    heatmaps = (None, None)
    if cams is not None:
        g, gd = overlay(original, cams[0]); l, ld = overlay(lung, cams[1])
        heatmaps = (g, l)
        if gd or ld:
            warning.append('At least one branch has a flat Grad-CAM map; it is displayed without a heatmap.')
    return {'prediction_id': pred, 'probabilities': probabilities, 'alpha': alpha, 'quality': q,
            'mask': Image.fromarray(binary * 255), 'lung': Image.fromarray(lung),
            'global_cam': heatmaps[0], 'lung_cam': heatmaps[1], 'warnings': warning}


def predict_global(experiment, image, explain=False, device="cpu"):
    if image is None:
        raise ValueError('Upload a chest radiograph first.')
    original = np.asarray(image.convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    x = TF.normalize(TF.to_tensor(Image.fromarray(original).convert('RGB')), MEAN, STD).unsqueeze(0)
    heatmap = None
    warnings = []
    with LOCK:
        # Keep the verified cached checkpoint on CPU. GPU copies live only
        # during the current allocated callback; never cache CUDA tensors.
        model = load_model(experiment)
        if str(device) != "cpu":
            model = deepcopy(model).to(device)
        x = x.to(device)
        if explain:
            captured = {}
            def hook(_module, _inputs, output):
                captured['activation'] = output
            handle = cam_layer(model, experiment).register_forward_hook(hook)
            try:
                with torch.enable_grad():
                    logits = model(x.requires_grad_(True))
                    pred = int(logits.argmax(dim=1).item())
                    activation = captured['activation']
                    grad = torch.autograd.grad(logits[0, pred], activation)[0]
                    raw = torch.relu((grad.mean((2, 3), keepdim=True) * activation).sum(1))
                    raw = F.interpolate(raw[:, None], size=(SIZE, SIZE), mode='bilinear', align_corners=False)[0, 0].detach().cpu().numpy()
                    heatmap, flat = overlay(original, raw)
                    if flat:
                        warnings.append('Flat Grad-CAM map; displayed without a heatmap.')
            finally:
                handle.remove()
        else:
            with torch.inference_mode():
                logits = model(x)
        probabilities = torch.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
    return dict(prediction_id=int(probabilities.argmax()), probabilities=probabilities,
                alpha=None, quality=None, mask=None, lung=None,
                global_cam=heatmap, lung_cam=None, warnings=warnings)
