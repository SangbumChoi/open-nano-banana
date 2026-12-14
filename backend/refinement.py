"""Snap coarse mask boundaries to image edges and synthesize missing texture."""
import cv2
import numpy as np
from PIL import Image


def snap(source, mask):
    box = mask.getbbox()
    if not box or min(mask.size) < 128:
        return mask
    radius = max(3, min(18, round(max(mask.size) / 110)))
    x, y, r, b = box
    roi = (max(0, x-3*radius), max(0, y-3*radius),
           min(mask.width, r+3*radius), min(mask.height, b+3*radius))
    crop = mask.crop(roi)
    scale = min(1, 1200/max(crop.size))
    size = tuple(max(1,round(s*scale)) for s in crop.size)
    binary = np.array(crop.resize(size, Image.Resampling.NEAREST))
    band = max(2, round(radius*scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*band+1,)*2)
    # A segmentation model often captures low-contrast trim better than
    # foreground color clustering. Anchor that interior close to the contour.
    inner = min(band, 4)
    inside = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*inner+1,)*2))
    outside = cv2.dilate(binary, kernel)
    if not inside.any() or outside.all():
        return mask
    rgb = np.array(source.crop(roi).convert('RGB').resize(size))
    labels = np.where(binary, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[inside > 0] = cv2.GC_FGD
    labels[outside == 0] = cv2.GC_BGD
    cv2.grabCut(rgb, labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    refined = (labels & 1)*255
    # Reject unstable corrections on thin or low-contrast instances.
    if np.count_nonzero(refined != binary) > .25*np.count_nonzero(binary):
        return mask
    result = mask.copy()
    result.paste(Image.fromarray(refined).resize(crop.size, Image.Resampling.NEAREST), roi)
    return result


def texture(rgb, holes):
    """Quilt overlapping intact patches, choosing donors by local color and context.

    A low-frequency fill guides tile matching. Never sample another missing
    object, and fall back to the smooth estimate if the surroundings disagree.
    """
    smooth = cv2.inpaint(rgb, holes, 3, cv2.INPAINT_TELEA)
    h,w = holes.shape
    if min(w,h)<96 or np.count_nonzero(holes)<500:
        return smooth
    step = max(12, min(w,h)//18)
    size = 2*step
    known = cv2.boxFilter((holes>0).astype(np.float32), -1, (size,size), anchor=(0,0), normalize=False)
    ys,xs = np.where(known[:h-size+1,:w-size+1]<.5)
    if not len(xs):
        return smooth
    stride = max(1,len(xs)//3500)
    ys,xs = ys[::stride],xs[::stride]
    # Match local appearance on a sparse grid of patch samples.
    offsets = np.linspace(1,size-2,5,dtype=int)
    dy,dx = np.meshgrid(offsets,offsets)
    dy,dx=dy.ravel(),dx.ravel()
    candidates = rgb[ys[:,None]+dy,xs[:,None]+dx].astype(np.float32)
    result = np.zeros_like(rgb, dtype=np.float32)
    total = np.zeros((h,w,1),np.float32)
    window = np.maximum(cv2.createHanningWindow((size,size),cv2.CV_32F),.005)[:,:,None]
    rng = np.random.default_rng(13)
    for y in list(range(0,h-size,step))+[h-size]:
        for x in list(range(0,w-size,step))+[w-size]:
            sl = np.s_[y:y+size,x:x+size]
            if not holes[sl].any():
                continue
            # Prefer nearby samples but avoid cloning the same tile repeatedly.
            dist = (ys-y)**2+(xs-x)**2
            subset = np.argpartition(dist, min(len(dist)-1,384))[:384]
            target = smooth[y+dy,x+dx].astype(np.float32)
            diff = candidates[subset]-target
            score = (diff*diff).mean(axis=(1,2))
            j = subset[np.argmin(score*rng.uniform(.7,1.3,len(score)) + dist[subset]*.002)]
            sy,sx = ys[j],xs[j]
            patch = rgb[sy:sy+size,sx:sx+size].astype(np.float32)
            shift = smooth[sl].mean(axis=(0,1))-patch.mean(axis=(0,1))
            mix = np.clip(1-np.max(np.abs(shift))/75,0,1)
            result[sl] += (smooth[sl]*(1-mix)+(patch+shift)*mix)*window
            total[sl] += window
    quilt = np.clip(result/np.maximum(total, .001),0,255).astype(np.uint8)
    # Match the boundary in gradient space using a multiscale relaxation.
    # Only the hole pixels are ever used in the resulting background.
    delta = rgb.astype(np.float32)-quilt
    delta[holes>0] = 0
    for sigma in (14, 7, 3, 1):
        delta[holes>0] = cv2.GaussianBlur(delta, (0,0), sigma)[holes>0]
    return np.clip(quilt+delta,0,255).astype(np.uint8)


def extend(image, padding, method='texture'):
    """Estimate a border around an RGB image, preserving its original pixels."""
    if not 0 < padding <= min(image.size)//2:
        raise ValueError('Padding must be positive and at most half the short side.')
    rgb = np.asarray(image.convert('RGB'))
    if method not in ('reflect', 'texture', 'replicate'):
        raise ValueError('Unknown extension method')
    border = cv2.BORDER_REPLICATE if method == 'replicate' else cv2.BORDER_REFLECT_101
    expanded = cv2.copyMakeBorder(rgb, padding, padding, padding, padding, border)
    if method == 'texture':
        mask = np.full(expanded.shape[:2], 255, np.uint8)
        mask[padding:-padding,padding:-padding] = 0
        expanded = texture(expanded, mask)
        expanded[mask==0] = rgb.reshape(-1,3)
    return Image.fromarray(expanded)
