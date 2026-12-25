"""Recover a missed contour when the unpainted backdrop is uniform."""

import cv2 as cv
import numpy as np
from scipy.special import ndtr


def _distance(mask):
    return cv.distanceTransform(mask.astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_5)


def run(output, alpha, rgb, paint, radius):
    from .refine_arc_opacity import _bridges_foreground_banks

    if radius > 145 or np.count_nonzero(paint) < 80:
        return 0
    inside = alpha >= .5
    distance_to_paint = _distance(~paint)
    outside_weight = _distance(~inside)
    inside_weight = _distance(inside)
    local = distance_to_paint <= 18
    backdrop = local & ~paint & (outside_weight > 4)
    subject = local & (inside_weight > 5)
    if min(np.count_nonzero(backdrop),np.count_nonzero(subject))<65:
        return 0

    # Fit both brightness and chroma. A consistency check on unpainted
    # samples prevents a low-order model bridging real gradients or shade.
    lab = cv.cvtColor(rgb,cv.COLOR_RGB2Lab)/100
    lab *= np.array([.54,1,1],np.float32)
    y,x = np.indices(alpha.shape,dtype=np.float32)
    design = np.dstack((np.ones_like(y),y/max(alpha.shape),x/max(alpha.shape)))
    fit = np.linalg.lstsq(design[backdrop][::2],lab[backdrop][::2],rcond=None)[0]
    difference = lab-design@fit
    background_fit = np.linalg.norm(difference,axis=2)
    bg_noise = background_fit[backdrop]
    noise = np.quantile(bg_noise,.94)
    if noise>.027:
        return 0
    axis = np.median(difference[subject],axis=0)
    if np.linalg.norm(axis[1:]) > max(.095, noise*6):
        axis[0] = 0
        difference[...,0] = 0
    length = np.linalg.norm(axis)
    if length < max(.085,noise*6):
        return 0
    ramp = difference@axis/(length*length)
    perpendicular = np.linalg.norm(difference-ramp[...,None]*axis,axis=2)
    strong = (ramp>.57) & (perpendicular<.041+.32*ramp*length)
    photo = (ramp>.42) & (perpendicular<.036+.35*ramp*length)
    photo = cv.morphologyEx(photo.astype(np.uint8),cv.MORPH_OPEN,
                            cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))!=0
    limit = min(radius*.46,28.)
    candidate = photo & ~inside & (outside_weight<limit) & local

    _, labels, stats, _ = cv.connectedComponentsWithStats(candidate.astype(np.uint8))
    count = 0
    for label in np.unique(labels[candidate & paint]):
        px,py,w,h,n = stats[label]
        if not 16<=n<=min(850,.25*np.count_nonzero(paint)):
            continue
        view = np.s_[max(0,py-8):py+h+8,max(0,px-8):px+w+8]
        shape = labels[view] == label
        authority = paint[view]
        core = strong[view][shape]
        prior = alpha[view]
        bank = inside[view]
        if np.mean(core)<.70 or not np.all(authority[shape]):
            continue
        if _bridges_foreground_banks(shape,prior):
            # A deep omission can appear to split foreground in a narrow
            # crop, while both banks already connect farther away.
            # A fresh connection must attach to a sole established subject.
            _, connected = cv.connectedComponents(inside.astype(np.uint8))
            contact = cv.dilate(shape.astype(np.uint8),np.ones((7,7),np.uint8))!=0
            attached = np.unique(connected[view][contact & bank])
            anchored = np.unique(connected[~paint & inside])
            separate = np.setdiff1d(attached, anchored)
            sizes = np.bincount(connected.ravel())
            if (len(np.intersect1d(attached, anchored)) != 1 or noise > .015
                    or np.mean(core)<.87 or np.sum(sizes[separate]) > .24*n):
                continue
        neighborhood = cv.dilate(shape.astype(np.uint8),np.ones((7,7),np.uint8))!=0
        touch = neighborhood & bank
        if np.count_nonzero(touch)<8 or np.mean(photo[view][touch])<.72:
            continue
        if np.any(shape & (_distance(authority)<2)) or np.any(shape & (outside_weight[view]>limit-1)):
            continue
        union = shape | bank
        _, holes, hole_stats, _ = cv.connectedComponentsWithStats((~union).astype(np.uint8))
        exterior = np.unique(np.concatenate((holes[0],holes[-1],holes[:,0],holes[:,-1])))
        small = np.flatnonzero((hole_stats[:,cv.CC_STAT_AREA] <= 5))
        for gap in np.setdiff1d(small,exterior):
            pin = holes==gap
            if (authority[pin].all() and np.mean(ramp[view][pin])>.23
                    and np.any(cv.dilate(pin.astype(np.uint8),np.ones((3,3),np.uint8))&shape)):
                union[pin] = True
        distance = _distance(union)-_distance(~union)
        antialias = ndtr(distance/1.05)
        carried = output[view]
        if np.mean(abs(carried[shape]-prior[shape])>.10)>.18:
            continue
        influence = neighborhood & authority & (photo[view] | (ramp[view]>.18) | (union & ~bank))
        carried[influence] = np.maximum(carried[influence],antialias[influence])
        count += n
    return count


def trim_recovered_fringe(output, alpha, source, paint):
    """Limit freshly admitted fringe where the native photo matches backdrop."""
    from .refine_arc_opacity import _backdrop_model

    fringe = paint & (alpha < .03) & (output > .045) & (output < .70)
    if np.count_nonzero(fringe) < 35 or alpha.size > 300_000:
        return
    rgb = source.astype(np.float32)/np.iinfo(source.dtype).max
    lab = cv.cvtColor(rgb,cv.COLOR_RGB2Lab)/100
    fitted = _backdrop_model(lab,alpha,paint)
    if fitted is None:
        return
    background, scatter = fitted
    if scatter > .032:
        return
    outside = _distance(output<.82)
    difference = np.linalg.norm((lab-background)*np.array([.7,1.,1.],np.float32),axis=2)
    ghost = fringe & (outside>1.5) & (difference<.055)
    # Preserve the fitted half-coverage geometry while removing veil beyond it.
    cap = np.clip((difference[ghost]-.009)/(.045+scatter),0,1)
    cap = np.maximum(cap,np.where(output[ghost]>=.5,.5,0))
    output[ghost] = np.minimum(output[ghost],cap)
