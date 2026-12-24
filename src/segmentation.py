"""Candidate automatic frontal chest radiograph lung segmentation (CPU)."""
from functools import lru_cache
from threading import Lock
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

SIZE = 512
SEG_LOCK = Lock()


@lru_cache(maxsize=1)
def load_segmenter():
    # The upstream constructor obtains its pretrained weights on first use.
    from torchxrayvision.baseline_models.chestx_det import PSPNet
    model = PSPNet().cpu().eval()
    targets = [str(t).strip().casefold() for t in model.targets]
    indices = [targets.index('left lung'), targets.index('right lung')]
    return model, indices


def generate_lung_mask(image):
    if image is None:
        raise ValueError('Upload a frontal chest X-ray first.')
    image = image.convert('L')
    if min(image.size) < 32:
        raise ValueError('Image is too small for this prototype.')
    # Keep the complete field of view. A square radiograph requires no padding.
    w, h = image.size
    scale = SIZE / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = Image.new('L', (SIZE, SIZE), 0)
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    pixels = np.asarray(canvas, dtype=np.float32)
    if float(pixels.max() - pixels.min()) < 1:
        raise ValueError('Constant-intensity image is not a usable radiograph.')
    # TorchXRayVision convention: one channel, intensity range [-1024, 1024].
    x = torch.from_numpy(pixels / 255.0 * 2048.0 - 1024.0)[None, None]
    with SEG_LOCK, torch.inference_mode():
        model, indices = load_segmenter()
        logits = model(x)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 4 or logits.shape[0] != 1 or max(indices) >= logits.shape[1]:
            raise RuntimeError('Unexpected PSPNet output shape; inspect installed model API.')
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite segmentation output.')
        # PSPNet raw per-structure logits; sigmoid >= 0.5 is logit >= 0.
        # Confirm this contract against the installed upstream version.
        scores = F.interpolate(logits[:, indices].float(), size=(SIZE, SIZE), mode='bilinear', align_corners=False)
        union = (scores[0] >= 0).any(dim=0).cpu().numpy().astype(np.uint8) * 255
    mask = Image.fromarray(union).crop((left, top, left + nw, top + nh))
    return mask.resize(image.size, Image.Resampling.NEAREST)


def mask_coverage(mask):
    # Same resolution and threshold as the existing classifier preprocessing.
    a = np.asarray(mask.convert('L').resize((224, 224), Image.Resampling.NEAREST))
    return float((a > 127).mean())


def usable_automatic_mask(mask):
    # Only a coarse geometric guard, not a clinical quality assessment.
    return 0.10 <= mask_coverage(mask) <= 0.85
