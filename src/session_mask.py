"""Per-session, content-keyed mask reuse. No shared image cache."""
import hashlib
from PIL import Image
from .segmentation import generate_lung_mask, mask_coverage, usable_automatic_mask

MAX_PIXELS = 4_194_304
MAX_SIDE = 4096


def validate_image(image):
    if not isinstance(image, Image.Image):
        raise ValueError('Upload a frontal chest X-ray first.')
    w, h = image.size
    if min(w, h) < 32 or max(w, h) > MAX_SIDE or w*h > MAX_PIXELS:
        raise ValueError('Use an image between 32 and 4096 pixels per side, at most 4.19 megapixels.')
    image = image.convert('L')
    lo, hi = image.getextrema()
    if lo == hi:
        raise ValueError('Constant-intensity input is not a usable radiograph.')
    return image


def fingerprint(image):
    image = validate_image(image)
    h = hashlib.sha256(f'{image.width}x{image.height}:L:'.encode())
    h.update(image.tobytes())
    return h.hexdigest()


def resolve_mask(image, manual, source, cache, force=False):
    image = validate_image(image)
    key = fingerprint(image)
    if source == 'Manual':
        if not isinstance(manual, Image.Image):
            raise ValueError('Upload the matching manual lung mask.')
        w,h = manual.size
        if min(w,h) < 1 or max(w,h)>MAX_SIDE or w*h>MAX_PIXELS:
            raise ValueError('Manual mask is too large or invalid.')
        mask = manual.convert('L')
        coverage = mask_coverage(mask)
        return image, mask, cache, f'Manual mask · coverage {coverage:.2%}. Verify image-mask correspondence.', True
    if source != 'Automatic':
        raise ValueError('Choose Automatic or Manual mask mode.')
    reused = (not force and isinstance(cache, dict) and cache.get('key') == key and isinstance(cache.get('mask'), Image.Image))
    mask = cache['mask'] if reused else generate_lung_mask(image)
    cache = {'key': key, 'mask': mask}
    accepted = usable_automatic_mask(mask)
    note = f"{'Reused session mask' if reused else 'Generated new mask'} · coverage {mask_coverage(mask):.2%}."
    note += ' Passed coverage guard; inspect alignment.' if accepted else ' Failed coverage guard; prediction blocked.'
    return image, mask, cache, note, accepted
