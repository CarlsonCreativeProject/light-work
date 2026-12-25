"""Trace-guided placement for explicitly marked alternative edges."""

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr


def _straight_runs(points):
    # Direction changes caused by a scrub should not reverse side polarity.
    delta = np.diff(points, axis=0)
    cov = delta.T @ delta
    _, axes = np.linalg.eigh(cov)
    along = points @ axes[:, -1]
    forward = np.diff(gaussian_filter1d(along, 1.15))
    sign = np.sign(forward)
    cuts = np.flatnonzero(sign[1:] * sign[:-1] < 0) + 1
    return sorted(np.split(np.arange(len(points)), cuts), key=len, reverse=True)


def trace(rgb, alpha, paint, guide, brush_radius):
    from .refine_arc import _path, _sample, _unit

    points, radius, shift, fill_reach = guide
    if len(points) < 8 or np.linalg.norm(points[-1]-points[0]) < 9:
        return None
    if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() > 1.7*np.linalg.norm(points[-1]-points[0]):
        run = _straight_runs(points)[0]
        if len(run) < 8:
            return None
        points = points[run]
    tangent = _unit(np.gradient(points, axis=0))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    # End evidence can sit a short distance beyond the literal pointer trace,
    # but a paint boundary is never extended.
    count = min(30, max(6, round(brush_radius/1.65)))
    step = float(np.median(np.linalg.norm(np.diff(points, axis=0), axis=1)))
    before = points[0] - np.arange(count, 0, -1)[:, None] * tangent[0] * step
    after = points[-1] + np.arange(1, count+1)[:, None] * tangent[-1] * step
    centers = np.vstack((before, points, after)).astype(np.float32)
    normals = np.vstack((np.tile(normal[0], (count, 1)), normal, np.tile(normal[-1], (count, 1))))
    tangents = np.column_stack((normals[:, 1], -normals[:, 0]))
    search = max(7., min(28., max(radius*.52, fill_reach*.33)))
    offsets = np.arange(-search, search+.5, .75, dtype=np.float32)
    grid = centers[:, None] + normals[:, None] * offsets[None, :, None]
    across = normals[:, None]
    along = tangents[:, None]
    plus = _sample(rgb, grid + across*1.5)
    minus = _sample(rgb, grid - across*1.5)
    strength = np.linalg.norm(plus-minus, axis=2)
    wide = np.linalg.norm(_sample(rgb, grid+across*4) - _sample(rgb, grid-across*4), axis=2)
    lateral = np.linalg.norm(_sample(rgb, grid+along*2) - _sample(rgb, grid-along*2), axis=2)
    direction = strength / np.maximum(strength + lateral*.85, .01)
    reach = max(12., min(63., fill_reach*1.44))
    near = _sample(alpha, grid + across*6) - _sample(alpha, grid - across*6)
    far = _sample(alpha, grid + across*reach) - _sample(alpha, grid - across*reach)
    orientation = np.where(abs(near) > .7, near*.73+far*.27, near+(1-abs(near))*far)
    photo = direction * np.clip((strength*.78 + wide*.22)/.16, 0, 1.35)
    photo = cv.GaussianBlur(photo.astype(np.float32), (1, 5), 1)
    available = _sample(paint, grid) > .48
    central = np.s_[count:count+len(points)]
    score = []
    for polarity in (-1, 1):
        sign = polarity * orientation
        confidence = photo*(.49+.51*np.clip(sign,0,1))
        cost = .018*abs(offsets)[None] + .09*(offsets[None]/search)**2 - confidence - .24*sign
        fit = _path(cost)
        rows = np.arange(len(centers))
        score.append((float(np.mean((confidence[rows,fit] + .28*sign[rows,fit])[central])), polarity, fit))
    quality, polarity, fit = max(score, key=lambda candidate: candidate[0])
    rows = np.arange(len(centers))
    good = (photo[rows,fit] > .255) & (orientation[rows,fit]*polarity > .37)
    inside = available[rows, fit]
    if quality < .43 or np.mean(good[central]) < .49:
        return None
    delta = gaussian_filter1d(offsets[fit], 1.35)
    fitted = centers + normals * delta[:, None]
    normals = normals * polarity

    width = max(11, min(85, round(fill_reach*2.15)))
    normal_offsets = np.arange(-width, width+1, dtype=np.float32)
    profile = _sample(alpha, fitted[:,None] + normals[:,None]*normal_offsets[None,:,None])
    crossings = (profile[:, :-1] < .50) & (profile[:, 1:] >= .50)
    closest = np.where(crossings, abs(normal_offsets[:-1])[None], width+2).argmin(axis=1)
    found = crossings[rows,closest]
    old = normal_offsets[closest] + .5
    before = max(0, count - 2)
    after = min(len(rows), count + len(points) + 2)
    prior = (alpha >= .50).astype(np.uint8)
    signed = cv.distanceTransform(prior,cv.DIST_L2,cv.DIST_MASK_5) - cv.distanceTransform(
        1-prior, cv.DIST_L2, cv.DIST_MASK_5,
    )
    intersects = abs(_sample(signed,fitted[:,None]).ravel()) < 2.65
    stable = ((abs(old) <= 2.6) & found | intersects) & (photo[rows,fit] > .17)
    # The traced edge must reconnect both ends. An unresolved trace can fall
    # back to the default contour solver with no change to the contour here.
    lo = np.flatnonzero(stable[:before + max(4,len(points)//4)])
    hi = np.flatnonzero(stable[after - max(4,len(points)//4):]) + after - max(4,len(points)//4)
    if not len(lo) or not len(hi) or hi[-1] <= lo[0] + 7:
        return None
    left, right = lo[-1], hi[0]
    if right <= left + 7:
        return None
    region = slice(left,right+1)
    support = found[region] & inside[region]
    if np.mean(support) < .85 or np.mean(good[region]) < .48:
        return None
    if np.count_nonzero((abs(old[region]) > 2) & support) < 7:
        return None
    present = np.flatnonzero(found)
    old = np.interp(rows, present, old[present]).astype(np.float32)
    old = gaussian_filter1d(old, .83)
    current = fitted[region]
    inward = normals[region]
    tangent = tangents[region]
    displaced = abs(old[region]) > 1.3
    if np.median(abs(old[region])) < 3.0:
        return None

    def optical_strength(points):
        pc = points[:,None]
        normal = inward[:,None]
        lateral = tangent[:,None]
        across = np.linalg.norm(_sample(rgb,pc+1.55*normal)-_sample(rgb,pc-1.55*normal),axis=2).ravel()
        texture = np.linalg.norm(_sample(rgb,pc+2*lateral)-_sample(rgb,pc-2*lateral),axis=2).ravel()
        return across ** 2 / (across + .75 * texture + .008)

    support = optical_strength(current)[displaced]
    improvement = support - optical_strength(current + inward*old[region,None])[displaced]
    if (improvement.size < 7 or np.quantile(support,.15) < .054
            or np.mean(improvement) < .019 or np.mean(improvement > .02) < .48):
        return None
    transition = np.clip(
        .92 / np.maximum(strength[rows,fit] / np.maximum(wide[rows,fit],.018), .26) - .49,
        .48, 3.05,
    )
    transition = gaussian_filter1d(transition, 3)
    return fitted[region], normals[region], tangents[region], old[region], transition[region], shift


def install(output, alpha, rgb, paint, solution):
    from .refine_arc import _sample

    path, normals, tangents, old, width, shift = solution
    # A shifted guide can accidentally pick the next parallel reflection.
    # Reject meaningful relocations that put most of a swept band on the
    # side inconsistent with nearby photographic material.
    moved = abs(old) > 1.5
    if not shift and moved.any() and np.max(abs(old))<10:
        # Do not cut a short edge where both ends still sit away from the
        # incoming outline, or mistake a narrow specular rim for its silhouette.
        if min(abs(old[0]),abs(old[-1])) > 1.6:
            return 0
        if np.mean(old[moved]<0)>.85 and np.median(width[moved])<.67:
            turns = np.linalg.norm(np.diff(tangents,axis=0),axis=1)
            if np.quantile(turns,.90)>.22:
                return 0
    if not shift and np.count_nonzero(moved) >= 7 and np.max(abs(old)) > 3:
        stations = path[moved]
        inward = normals[moved]
        offset = old[moved]
        samples = stations[:, None] + (inward * offset[:, None])[:, None] * np.array([.25, .5, .75])[None, :, None]
        inside = stations + inward * np.maximum(offset+6, 6)[:, None]
        outside = stations + inward * np.minimum(offset-6, -6)[:, None]
        foreground = _sample(rgb, inside[:, None]).reshape(-1, 3)
        background = _sample(rgb, outside[:, None]).reshape(-1, 3)
        axis = foreground-background
        span = np.sum(axis*axis, axis=1)
        reliable = span > .014
        if np.count_nonzero(reliable) >= 7:
            color = _sample(rgb, samples)-background[:, None]
            projection = np.sum(color*axis[:, None], axis=2) / np.maximum(.0001, span[:, None])
            affinity = np.where(offset[:, None]>0, projection-.55, .45-projection)
            if np.median(affinity[reliable]) < -.24:
                return 0
    previous = path + normals*old[:,None]
    all_points = np.vstack((path,previous))
    x0,y0 = np.maximum(0, np.floor(all_points.min(0)-16-abs(shift))).astype(int)
    x1,y1 = np.minimum(alpha.shape[::-1], np.ceil(all_points.max(0)+17+abs(shift))).astype(int)
    region = np.s_[y0:y1,x0:x1]
    h,w = y1-y0,x1-x0
    y,x = np.ogrid[y0:y1,x0:x1]
    seeds = np.zeros((h,w), np.int32)
    sites = np.rint(path - [x0,y0]).astype(int)
    seeds[sites[:,1].clip(0,h-1),sites[:,0].clip(0,w-1)] = np.arange(1,len(path)+1)
    _, labels = cv.distanceTransformWithLabels((seeds==0).astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_5,
                                                 labelType=cv.DIST_LABEL_PIXEL)
    lookup = np.zeros(labels.max()+1, np.intp)
    lookup[labels[seeds!=0]] = seeds[seeds!=0]-1
    near = lookup[labels]
    closest = np.full((h,w), np.inf, np.float32)
    parameter = np.zeros((h,w), np.float32)
    across = np.zeros((h,w), np.float32)
    for step in (-2,-1,0,1):
        index = np.clip(near+step,0,len(path)-2)
        start = path[index]
        direction = path[index+1]-start
        dx,dy = x-start[...,0], y-start[...,1]
        along = np.clip((dx*direction[...,0]+dy*direction[...,1]) /
                        np.maximum((direction**2).sum(axis=2), .01),0,1)
        fx,fy = dx-direction[...,0]*along, dy-direction[...,1]*along
        distance = fx*fx+fy*fy
        better = distance < closest
        closest[better] = distance[better]
        parameter[better] = (index+along)[better]
        # Use the oriented segment itself to remove radial discontinuities
        # from nearest sampled sites, including along curved arcs.
        orthogonal = np.stack((-direction[...,1], direction[...,0]),axis=2)
        orientation = np.sign((orthogonal*normals[index]).sum(axis=2))
        across[better] = ((fx*orthogonal[...,0]+fy*orthogonal[...,1])*orientation /
                          np.maximum(np.linalg.norm(orthogonal,axis=2),.01))[better]

    stations = np.arange(len(path))
    previous = np.interp(parameter, stations, old)
    band = np.interp(parameter, stations, width)
    end_distance = np.minimum(parameter,len(path)-1-parameter)
    taper = np.clip(end_distance/3.,0,1)
    taper = taper*taper*(3-2*taper)
    wanted = previous*(1-taper)-shift*taper
    span = np.maximum(2.8, band*3.4)
    active = (paint[region] & (end_distance>.15) & (abs(wanted-previous)>.26)
              & (across>=np.minimum(wanted,previous)-span)
              & (across<=np.maximum(wanted,previous)+span))
    # A second foreground bank can cross normals near a tight curve. Keep
    # pixels already on the correct side of the incoming arc intact.
    prior = alpha[region]
    contradictory = ((across>previous+2)&(prior<.10)) | ((across<previous-2)&(prior>.90))
    if contradictory.any():
        fore = _sample(rgb, (path+4.4*normals)[:,None]).reshape(-1,3)
        back = _sample(rgb, (path-4.4*normals)[:,None]).reshape(-1,3)
        use = contradictory & active
        indices = near[use]
        sample = rgb[region][use]
        f = np.linalg.norm(sample-fore[indices],axis=1)
        b = np.linalg.norm(sample-back[indices],axis=1)
        agreement = np.where(across[use]>0, f+.018<b, b+.018<f)
        active[use] = agreement
    additions = active & (across>wanted) & (prior<.48)
    if additions.any():
        # A cast shadow can make a strong parallel edge yet have the
        # backdrop's color rather than the material on the old inside bank.
        donor = _sample(rgb,(path+normals*(old+4.5)[:,None])[:,None]).reshape(-1,3)
        sample = rgb[region][additions]
        bank = donor[near[additions]]
        chroma = sample-sample.mean(axis=1,keepdims=True) - bank + bank.mean(axis=1,keepdims=True)
        credible = np.linalg.norm(chroma,axis=1)<.105
        if np.mean(credible) < .79:
            return 0
        active[additions] = credible
    if not active.any():
        return 0
    result=np.asarray(output[region])
    move = ndtr((across[active]-wanted[active])/band[active])
    result[active] = move
    return int(np.count_nonzero(active))
