"""Photo-supported coverage repair, using separate local foreground and backdrop samples."""

import cv2 as cv
import numpy as np


def _kernel(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius*2+1, radius*2+1))


def _plane(points, rgb, center):
    coordinates = (points-center) / 12
    design = np.column_stack((coordinates,np.ones(len(points),np.float32)))
    coefficients = np.linalg.lstsq(design,rgb,rcond=None)[0]
    error = np.linalg.norm(rgb-design@coefficients,axis=1)
    keep = error <= np.quantile(error,.78)
    if np.count_nonzero(keep) >= 12:
        coefficients = np.linalg.lstsq(design[keep],rgb[keep],rcond=None)[0]
    return coefficients, float(np.quantile(np.linalg.norm(rgb-design@coefficients,axis=1),.80))


def _enclosed_side(output, alpha, rgb, paint, radius, foreground, weakened=False):
    source = alpha if foreground else 1-alpha
    envelope = cv.morphologyEx(source, cv.MORPH_CLOSE, _kernel(max(4,min(9,round(radius*.47)))))
    if weakened:
        opened = ((source>.54)&(source<.84)&(envelope>.885)&(envelope-source>.16)).astype(np.uint8)
    else:
        opened = (source < .56).astype(np.uint8)
    length, labels, stats, _ = cv.connectedComponentsWithStats(opened, connectivity=8)
    count = 0
    for i in np.unique(labels[paint & (opened!=0)]):
        if not 0 < i < length:
            continue
        x,y,w,h,area = stats[i]
        if not 3 <= area <= 180 or max(w,h)>26:
            continue
        bounds = np.s_[max(0,y-14):y+h+14,max(0,x-14):x+w+14]
        core = labels[bounds]==i
        authority = paint[bounds]
        if not authority[core].all():
            continue
        values = source[bounds]
        if weakened:
            adjacent_core = cv.dilate(core.astype(np.uint8),_kernel(2))!=0
            if np.any(adjacent_core & (values<.55)):
                continue
        colors = rgb[bounds]
        cy,cx = np.mean(np.nonzero(core),axis=1)
        center = np.array([cx,cy],np.float32)
        near = (cv.dilate(core.astype(np.uint8),_kernel(6))!=0)
        pad = (cv.dilate(core.astype(np.uint8),_kernel(2))!=0)
        bank = near & ~pad & (values>.91)
        wy,wx = np.nonzero(bank)
        if len(wx)<18:
            continue
        angles = np.arctan2(wy-cy,wx-cx)
        if np.count_nonzero(np.bincount(((angles+np.pi)/(.5*np.pi)).astype(int),minlength=4)>=3)<3:
            continue
        points = np.column_stack((wx,wy))
        fg = colors[bank]
        coeff, noise = _plane(points,fg,center)
        desired = envelope[bounds]
        yy,xx = np.nonzero(pad & authority & (desired-values>.034) & (desired>.79))
        if not len(xx):
            continue
        centers = np.column_stack((xx,yy)).astype(np.float32)
        expected = (centers-center)/12 @ coeff[:2] + coeff[2]
        observed = colors[yy,xx]
        same = np.linalg.norm(observed-expected,axis=1)
        exemplars = np.linalg.norm(observed[:,None]-fg[None],axis=2)
        nearest = np.partition(exemplars,5,axis=1)[:,:6]
        exemplarity = np.mean(nearest,axis=1)
        same = np.minimum(same,exemplarity*1.46)
        fit = same <= max(.055,min(.119,noise*1.85+.026))
        opposing = (~near)&(values<.09)
        if np.count_nonzero(opposing)>=12:
            counterpart = colors[opposing]
            b = np.median(counterpart,axis=0)
            spread = np.quantile(np.linalg.norm(counterpart-b,axis=1),.72)
            span = np.linalg.norm(np.median(fg,axis=0)-b)
            if spread < .135:
                separation = np.linalg.norm(expected-b,axis=1)
                fit &= np.linalg.norm(observed-b,axis=1) > same+.019
                fit &= separation > max(.071,1.35*spread)
            elif span < .10:
                fit &= exemplarity < .035
        hit = core[yy,xx]
        if np.count_nonzero(hit) < .88*area or np.mean(fit[hit]) < .84:
            continue
        # A very bright window between darker banks can resemble a handful
        # of their edge highlights and still be a genuine opening.
        if foreground and not weakened and area >= 14 and np.count_nonzero(opposing)>=12:
            brightness = observed[hit].mean(axis=1)
            bank_light = fg.mean(axis=1)
            middle = np.median(brightness)
            if middle-np.median(bank_light) > .16:
                peers = bank_light > middle-.070
                sectors = ((angles+np.pi)/(.5*np.pi)).astype(int)
                if np.count_nonzero(np.bincount(sectors[peers],minlength=4)>=4) < 3:
                    continue
        next_alpha = output[bounds]
        current = next_alpha[yy,xx] if foreground else 1-next_alpha[yy,xx]
        use = fit & (abs(current-values[yy,xx])<.12)
        target = np.maximum(current[use],desired[yy[use],xx[use]])
        next_alpha[yy[use],xx[use]] = target if foreground else 1-target
        count += int(np.count_nonzero(use))
    return count


def enclosed_opacity(output, alpha, rgb, paint, radius):
    """Repair a compact wrong-opacity region even beside a soft edge."""
    return sum(_enclosed_side(output,alpha,rgb,paint,radius,side,weakened)
               for side in (True,False) for weakened in (False,True))


def curved_edge(rgb, alpha, paint, points, normals, arc, radius):
    """Trace a supported short arc around one rounded feature."""
    from scipy.ndimage import gaussian_filter1d
    from .refine_arc import _path, _sample, _unit

    old = points[arc]
    n = normals[arc]
    if not 20 <= len(old) <= 145:
        return None
    mean = old.mean(axis=0)
    zero = old-mean
    fit = np.column_stack((2*zero,np.ones(len(old),np.float32)))
    center = np.linalg.lstsq(fit,np.sum(zero*zero,axis=1),rcond=None)[0][:2] + mean
    radial = old-center
    lengths = np.linalg.norm(radial,axis=1)
    typical = np.median(lengths)
    if not 5<typical<min(65,radius*1.9) or np.quantile(abs(lengths-typical),.90)>.77*typical:
        return None
    phi = np.unwrap(np.arctan2(radial[:,1],radial[:,0]))
    sweep = phi[-1]-phi[0]
    if not .63<=abs(sweep)<=4.6 or np.mean(np.diff(phi)*np.sign(sweep)<-.07)>.14:
        return None
    sense = np.sign(np.median(np.sum(_unit(radial)*n,axis=1)))
    if sense == 0 or np.mean(np.sum(_unit(radial)*n,axis=1)*sense>.45)<.75:
        return None
    angular = np.linspace(phi[0],phi[-1],max(20,round(abs(sweep)*typical))).astype(np.float32)
    ordering = np.argsort(phi,kind="stable")
    prior_r = np.interp(angular,phi[ordering],lengths[ordering])
    rays = np.column_stack((np.cos(angular),np.sin(angular))).astype(np.float32)
    midpoint = center + prior_r[:,None]*rays
    inward = rays*sense
    side = inward[:,None]
    steps = np.arange(-min(11,max(5,radius*.40)),min(11,max(5,radius*.40))+.7,.72,dtype=np.float32)
    options = midpoint[:,None] + side*steps[None,:,None]
    permitted = _sample(paint,options)>.5

    eye = np.array([5.,7.,9.],np.float32)
    origin = midpoint[:,None]
    fg = gaussian_filter1d(np.median(_sample(rgb,origin+side*eye[None,:,None]),axis=1),2.6,axis=0)
    bg = gaussian_filter1d(np.median(_sample(rgb,origin-side*eye[None,:,None]),axis=1),2.6,axis=0)
    axis = fg-bg
    contrast = np.linalg.norm(axis,axis=1)
    if np.quantile(contrast,.3)<.095:
        return None

    front = _sample(rgb,options+side*1.6)
    back = _sample(rgb,options-side*1.6)
    directed = np.sum((front-back)*_unit(axis)[:,None],axis=2)
    wide_fg = _sample(rgb,options+side*4)
    wide_bg = _sample(rgb,options-side*4)
    broader = np.sum((wide_fg-wide_bg)*_unit(axis)[:,None],axis=2)
    color_error = np.linalg.norm(wide_fg-fg[:,None],axis=2)+np.linalg.norm(wide_bg-bg[:,None],axis=2)
    score = ((directed*.66+broader*.34)/np.maximum(contrast[:,None],.13)
             * np.clip(1.18-color_error/(contrast[:,None]*2.4+.06),.05,1.0))
    score = cv.GaussianBlur(score.astype(np.float32),(1,5),1)
    k = np.arange(len(angular))
    taper = np.maximum(0,1-np.minimum(k,len(k)-1-k)/5)
    cost = (.026*abs(steps)[None]-score+abs(steps)[None]*taper[:,None]*.36
            + (~permitted)*2)
    path = _path(cost)
    old_index = np.abs(steps).argmin()
    selected = score[k,path]
    moved = abs(steps[path])>1.05
    if (np.count_nonzero(moved)<7 or np.mean(permitted[k,path][moved])<.93
            or np.mean(selected[moved]-score[moved,old_index])<.10
            or np.mean(selected[moved]>.26)<.75):
        return None
    if max(np.mean(steps[path][moved]>0),np.mean(steps[path][moved]<0))<.88:
        return None
    profile = _sample(alpha,origin+side*np.arange(-15,16,dtype=np.float32)[None,:,None])
    multiple = np.count_nonzero(np.diff(profile>.5,axis=1),axis=1)>1
    stable = (np.min(profile[:,-5:],axis=1)>.85)&(np.max(profile[:,:5],axis=1)<.15)
    if np.mean(multiple[moved])>.10 or np.mean(stable[moved])<.80:
        return None
    delta = gaussian_filter1d(steps[path],1.40)
    delta -= np.linspace(delta[0],delta[-1],len(delta))
    curve = midpoint+inward*delta[:,None]
    tangent = _unit(np.gradient(curve,axis=0))
    unit = np.column_stack((-tangent[:,1],tangent[:,0]))
    unit *= np.sign(np.sum(unit*inward,axis=1))[:,None]
    original = -delta * np.sum(unit*inward,axis=1)
    sharpness = directed[k,path]/np.maximum(broader[k,path],.04)
    sigma = gaussian_filter1d(np.clip(.93/np.maximum(sharpness,.25)-.49,.48,2.8),2.2)
    return curve,unit,tangent,original,sigma,0.


def preserve_tiny_solid_areas(output, alpha, paint):
    """Keep an isolated solid pixel from breaking inside a moved silhouette."""
    clear = (output<.5).astype(np.uint8)
    _,labels,stats,_ = cv.connectedComponentsWithStats(clear,connectivity=8)
    for i in np.unique(labels[paint & (alpha>.76) & (clear!=0)]):
        if not i:
            continue
        x,y,w,h,area = stats[i]
        if area>9 or max(w,h)>5:
            continue
        bounds = np.s_[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
        hole = labels[bounds]==i
        previous = alpha[bounds]
        if not np.all(previous[hole]>.76) or not paint[bounds][hole].all():
            continue
        after = output[bounds]
        surrounding = (cv.dilate(hole.astype(np.uint8),_kernel(2))!=0) & ~hole
        if np.quantile(after[surrounding],.25)>.85:
            after[hole] = previous[hole]
