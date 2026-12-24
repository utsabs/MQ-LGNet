"""Single-image perturbation lab, using the V3.2 research settings."""
import time
import cv2
import numpy as np
from PIL import Image
from .inference import SIZE, DISPLAY_CLASSES
from .baselines import GLOBAL_MODELS

CONDITIONS = [
    ('Original (control)', 'original'), ('Mild erosion (5 × 5)', 'erosion_mild'),
    ('Severe erosion (15 × 15)', 'erosion_severe'), ('Mild dilation (5 × 5)', 'dilation_mild'),
    ('Severe dilation (15 × 15)', 'dilation_severe'), ('Mild shift (8 pixels)', 'shift_mild'),
    ('Severe shift (20 pixels)', 'shift_severe'), ('Half mask (left image half removed)', 'half_mask'),
    ('Empty mask', 'empty_mask'), ('Background blur', 'background_blur'),
    ('Constant background (127)', 'background_constant'), ('Background noise (seed 42)', 'background_noise')]


def canonical(image, mask):
    image = np.array(image.convert('L').resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    mask = (np.array(mask.convert('L').resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 127).astype(np.uint8)
    return image, mask


def perturb(image, mask, condition):
    if condition not in dict((v,k) for k,v in CONDITIONS):
        raise ValueError('Unknown perturbation.')
    x, m = image.copy(), mask.copy()
    if condition.startswith(('erosion', 'dilation')):
        size = 5 if condition.endswith('mild') else 15
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size))
        operation = cv2.erode if condition.startswith('erosion') else cv2.dilate
        m = operation(m, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    elif condition.startswith('shift'):
        distance = 8 if condition.endswith('mild') else 20
        m = cv2.warpAffine(m, np.float32([[1,0,distance],[0,1,0]]), (m.shape[1],m.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    elif condition == 'half_mask':
        m[:,:m.shape[1]//2] = 0
    elif condition == 'empty_mask':
        m[:] = 0
    elif condition.startswith('background_'):
        if condition == 'background_blur':
            altered = cv2.GaussianBlur(x,(31,31),0)
        elif condition == 'background_constant':
            altered = np.full_like(x,127)
        else:
            noise = np.random.default_rng(42).normal(0,35,x.shape)
            altered = np.clip(x.astype(np.float32)+noise,0,255).astype(np.uint8)
        x = np.where(m==1,x,altered).astype(np.uint8)
    return x,m


def mask_iou(a,b):
    union = np.count_nonzero((a>0)|(b>0))
    return np.count_nonzero((a>0)&(b>0))/union if union else None


# Ignore changes smaller than the table's displayed precision (percentage points).
DISPLAY_TOLERANCE_PP = 0.005
SENSITIVITY_DROP_PP = 5.0  # Descriptive pilot warning, not a validated clinical threshold.


def response_flags(ca, pa, aa, cb, pb, ab, delta, condition):
    """Describe research-only outputs. Never promote a perturbed prediction."""
    if condition == 'original':
        if ca != cb or abs(delta) > DISPLAY_TOLERANCE_PP or aa != ab:
            return 'Control mismatch: investigate repeatability'
        return 'Control unchanged (correctness unknown)'
    flags = []
    if ca != cb:
        flags.append('Class changed')
    else:
        flags.append('Class stable (correctness unknown)')
    if 100*(pb-pa) > DISPLAY_TOLERANCE_PP:
        flags.append('Top score increased after perturbation')
    if delta > DISPLAY_TOLERANCE_PP and ca != cb:
        flags.append('Original-class score increased')
    if not aa and ab:
        flags.append('Upward threshold crossing; no promotion')
    elif aa and not ab:
        flags.append('Downward threshold crossing')
    if delta <= -SENSITIVITY_DROP_PP:
        flags.append('Original-class score drop ≥ 5 pp')
    return '; '.join(flags)


def run_pairs(image, mask, condition, models, names, predict, decide, explain_model=None):
    original, binary = canonical(image,mask)
    if not binary.any():
        raise ValueError('The original mask is empty. Supply a usable original reference mask.')
    changed, changed_mask = perturb(original,binary,condition)
    orig_image, new_image = Image.fromarray(original),Image.fromarray(changed)
    orig_mask,new_mask = Image.fromarray(binary*255),Image.fromarray(changed_mask*255)
    rows, scores, cam = [],[],[None]*4
    failures = 0
    start = time.perf_counter()
    cam_note = 'No Grad-CAM requested.'
    for exp in models:
        try:
            global_only = exp in GLOBAL_MODELS
            explain = exp == explain_model
            a = predict(exp,orig_image,None if global_only else orig_mask,explain=explain)
            # Global models never receive a mask. Same image for mask-only tests.
            b = predict(exp,new_image,None if global_only else new_mask,explain=explain)
            ca,pa,aa = decide(a['probabilities']); cb,pb,ab = decide(b['probabilities'])
            ref = int(np.argmax(a['probabilities']))
            delta = 100*(float(b['probabilities'][ref])-float(a['probabilities'][ref]))
            fa = '—' if a['alpha'] is None else f"{a['alpha']:.2%}"
            fb = '—' if b['alpha'] is None else f"{b['alpha']:.2%}"
            reference = f'{ca} (score rule)' if aa else 'Withheld'
            flags = response_flags(ca,pa,aa,cb,pb,ab,delta,condition)
            rows.append([names[exp],ca,cb,'Yes' if ca!=cb else 'No',f'{pa:.2%}',f'{pb:.2%}',f'{delta:+.2f}',reference,'Pass (research only)' if ab else 'Fail (research only)',fa,fb,'Research only — no final class',flags])
            scores.extend([[names[exp],c,f'{float(x):.4%}',f'{float(y):.4%}',f'{100*(float(y)-float(x)):+.2f}'] for c,x,y in zip(DISPLAY_CLASSES,a['probabilities'],b['probabilities'])])
            if explain:
                cam = [a['global_cam'],b['global_cam'],a['lung_cam'],b['lung_cam']]
                cam_note = f'{names[exp]}: original target {ca}; perturbed target {cb}. Each map independently normalized. Different targets are not like-for-like explanations.'
                warnings = a.get('warnings',[])+b.get('warnings',[])
                if warnings: cam_note += ' ' + ' '.join(dict.fromkeys(warnings))
        except Exception as e:
            failures += 1
            print('Robustness model error:',exp,type(e).__name__,str(e),flush=True)
            rows.append([names[exp],'Unavailable',*(['—']*11)])
    iou = mask_iou(binary,changed_mask)
    note = f"{dict((v,k) for k,v in CONDITIONS)[condition]} · mask IoU {iou:.4f} · original coverage {binary.mean():.2%} · changed coverage {changed_mask.mean():.2%} · {len(models)-failures}/{len(models)} models completed · {time.perf_counter()-start:.3f} s (paired inference, excludes mask generation). Research only: the original reference decision is not overridden."
    return [note,orig_image,new_image,orig_mask,new_mask,rows,scores,cam_note,*cam]
