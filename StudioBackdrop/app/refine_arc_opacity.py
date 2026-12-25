"""Recover obvious missing or excess coverage in a local material corridor."""

import cv2 as cv
import numpy as np
from scipy.special import ndtr


def _matte_distance(mask):
    return cv.distanceTransform(mask, cv.DIST_L2, cv.DIST_MASK_PRECISE) - cv.distanceTransform(
        1-mask, cv.DIST_L2, cv.DIST_MASK_PRECISE,
    )


def _backdrop_model(lab, alpha, paint):
    """Fit samples that already agree across exposed, unpainted backdrop."""
    outside = cv.distanceTransform((~paint).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5)
    pure = cv.erode((alpha <= .025).astype(np.uint8), np.ones((7,7), np.uint8)) != 0
    donors = (~paint) & (outside <= 22) & pure
    yy, xx = np.nonzero(donors)
    count = len(xx)
    if count < 70:
        return None
    skip = max(1, count//1800)
    ys, xs = yy[::skip], xx[::skip]
    center = np.array([xs.mean(), ys.mean()], np.float32)
    size = max(alpha.shape)
    coordinates = (np.column_stack((xs,ys)) - center)/size
    design = np.column_stack((coordinates, np.ones(len(xs), np.float32)))
    colors = lab[ys,xs]
    coef = np.linalg.lstsq(design, colors, rcond=None)[0]
    error = np.linalg.norm((colors - design@coef)*[.5,1,1], axis=1)
    stable = error <= np.quantile(error,.68)
    coef = np.linalg.lstsq(design[stable], colors[stable], rcond=None)[0]
    prediction = design@coef
    residual = colors - prediction
    variation = float(np.quantile(np.linalg.norm(residual[:,1:],axis=1),.76))
    if variation > .064:
        return None
    y,x = np.ogrid[:alpha.shape[0],:alpha.shape[1]]
    expected = coef[2] + (x[...,None]-center[0])*coef[0]/size + (y[...,None]-center[1])*coef[1]/size
    return expected.astype(np.float32), variation


def _bridges_foreground_banks(shape, prior):
    """Identify additions spanning a gap between established opaque banks."""
    bank = (prior > .67).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(bank)
    contact = (cv.dilate(shape.astype(np.uint8), np.ones((9, 9), np.uint8)) != 0) & (bank != 0)
    counts = np.bincount(labels[contact], minlength=len(stats))
    established = (counts[1:] >= 10) & (stats[1:, cv.CC_STAT_AREA] >= 30)
    return np.count_nonzero(established) > 1


def recover(output, alpha, rgb, paint, radius):
    """Keep the geometry of an isolated color-backed repair within authority."""
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2Lab)/100
    fitted = _backdrop_model(lab,alpha,paint)
    if fitted is None:
        return 0
    background, variation = fitted
    uncertainty = max(.025, variation * 2.85)
    difference = lab-background
    distance = np.linalg.norm(difference[...,1:],axis=2)
    prior = alpha >= .50
    region = cv.dilate(paint.astype(np.uint8), np.ones((13,13), np.uint8)) != 0
    # Material identity uses color rather than darkness, so a cast shadow on
    # a neutral backdrop cannot pull the matte toward it.
    donors = region & (alpha>.97) & (distance > max(.070, uncertainty*1.15))
    if np.count_nonzero(donors) < 30:
        return 0
    direction = np.median(difference[donors,1:],axis=0)
    size = np.linalg.norm(direction)
    if size < max(.07, uncertainty*1.37):
        return 0
    unit = direction/size
    pigment = difference[...,1:]@unit
    stray = np.linalg.norm(difference[...,1:] - pigment[...,None]*unit,axis=2)
    is_material = (pigment >= max(.037,size*.29, uncertainty)) & (stray < .72*pigment + .025)
    surface = (cv.GaussianBlur(is_material.astype(np.float32),(0,0),.70)>.45) & region
    contrast = np.clip((pigment - .014) / max(.04, size*.70),0,1)
    additions = surface & ~prior
    # A neutral cast shadow changes lightness but leaves the backdrop hue.
    # Apply this extra allowance only next to distinctly colored material.
    low = min(.155, max(.038, size*.56))
    high = min(.075, max(.038, size*.25))
    neutral = (distance < .020) & (difference[...,0]>-low) & (difference[...,0]<high)
    removals = neutral & prior & region
    operations = ((additions, True), (removals, False))
    count = 0
    for defect, add in operations:
        labels_count, labels, stats, _ = cv.connectedComponentsWithStats(defect.astype(np.uint8))
        for index in np.unique(labels[paint & defect]):
            if index == 0 or index >= labels_count:
                continue
            x,y,w,h,n = stats[index]
            if not 8 <= n <= max(75, .70*np.count_nonzero(paint)) or max(w,h) > radius*4.8:
                continue
            bounds = np.s_[max(0,y-6):y+h+6,max(0,x-6):x+w+6]
            shape = labels[bounds] == index
            authority = paint[bounds]
            authorized = float(np.mean(authority[shape]))
            if authorized < (.89 if add and uncertainty>.075 else 1.0):
                continue
            original = alpha[bounds]
            carried = output[bounds]
            mode = prior[bounds] if add else ~prior[bounds]
            margin = cv.dilate(shape.astype(np.uint8), np.ones((5,5),np.uint8)) != 0
            support = margin & ~shape & mode
            if np.count_nonzero(support) < max(9., .18*np.sqrt(n)):
                continue
            if add:
                # Existing solid samples must attach to the recovered
                # material, and previously clear pixels must dominate.
                if np.mean(original[shape]<.12)<.54 or _bridges_foreground_banks(shape, original):
                    continue
                if np.mean(pigment[bounds][support]>.043)<.56 or np.median(contrast[bounds][shape])<.62:
                    continue
                # Low-chroma darkening may be a reflection or cast shadow.
                # It cannot extend a contour without clearer material color.
                if (np.median(difference[bounds][..., 0][shape]) < -.068
                        and np.median(pigment[bounds][shape]) < .115):
                    continue
                target = ndtr(_matte_distance(surface[bounds].astype(np.uint8))/.77)
            else:
                # Exact backdrop affinity alone is insufficient to cut a hole
                # inside foreground. Require an opening connected to old
                # transparent coverage and foreground banks surrounding it.
                if np.count_nonzero(support)<max(14., .48*np.sqrt(n)):
                    continue
                if min(w,h)>max(8., radius*.52):
                    continue
                rim = margin & ~shape & ~mode
                if np.mean(pigment[bounds][rim]>.045)<.63:
                    continue
                target = ndtr(_matte_distance((~(shape|mode)).astype(np.uint8))/.73)
            edited = shape & authority & (abs(carried-original)<.025)
            if not edited.any():
                continue
            if add:
                if authorized < 1:
                    distance_in = cv.distanceTransform(authority.astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_5)
                    weight = np.clip((distance_in-.7)/max(6,min(13,radius*.33)),0,1)
                    weight = weight*weight*(3-2*weight)
                    photo_shape = _matte_distance(surface[bounds].astype(np.uint8))
                    old_shape = _matte_distance((original>=.50).astype(np.uint8))
                    target = ndtr((old_shape+(photo_shape-old_shape)*weight)/.77)
                carried[edited] = np.maximum(carried[edited], target[edited])
                # The old matte's fractional rim can become an interior
                # line after recovering the adjacent missing material.
                admitted = edited & (target>.92)
                neighbor = cv.dilate(admitted.astype(np.uint8),np.ones((9,9),np.uint8)) != 0
                inside = authority & neighbor & (target>.97) & (original>=.50) & (original<.97)
                carried[inside] = np.maximum(carried[inside], target[inside])
            else:
                carried[edited] = np.minimum(carried[edited], target[edited])
            count += int(np.count_nonzero(edited))
    return count


def clean_backdrop_haze(output, alpha, rgb, paint, points, normals, trustworthy):
    """Reduce old translucent spill where the backdrop is already visible."""
    from scipy.ndimage import gaussian_filter1d
    from .refine_arc import _sample

    offsets = np.arange(-9, 10, dtype=np.float32)
    samples = points[:,None] + normals[:,None]*offsets[None,:,None]
    profiles = _sample(rgb, samples)
    profiles = gaussian_filter1d(profiles, 1.25, axis=0, mode="wrap")
    old = _sample(alpha, samples)
    bg = np.median(profiles[:, :4], axis=1)
    fg = np.median(profiles[:, -4:], axis=1)
    axis = fg-bg
    contrast = np.linalg.norm(axis, axis=1)
    unit = axis/np.maximum(contrast[:,None],.04)
    color = profiles-bg[:,None]
    projection = np.sum(color*unit[:,None],axis=2)/np.maximum(contrast[:,None],.04)
    residual = np.linalg.norm(color - axis[:,None]*projection[...,None],axis=2)
    at = len(offsets)//2
    near = (offsets >= -5) & (offsets <= -2)
    partial = (old[:,near]>.085) & (old[:,near]<.54)
    clean = (projection[:,near] < .052) & (residual[:,near] < .030)
    match = np.any(partial & clean,axis=1)
    # Requiring a solid inside and a contrast step at the same contour
    # avoids dehazing sheer fabric or an already natural soft edge.
    edge = ((projection[:,at+2]-projection[:,at-2]>.63)
            & (abs(projection[:,at]-.50)<.31) & (np.min(old[:,-4:],axis=1)>.95)
            & (contrast>.19) & trustworthy)
    linked = gaussian_filter1d((edge & match).astype(np.float32),2.0,mode="wrap")>.78
    if not linked.any():
        return 0
    pixels = np.rint(samples[linked][:,near]).astype(int).reshape(-1,2)
    expected = np.clip(projection[linked][:,near],0,1).ravel()
    tested = (partial[linked] & clean[linked]).ravel()
    x,y = pixels.T
    x = x.clip(0,alpha.shape[1]-1)
    y = y.clip(0,alpha.shape[0]-1)
    prior = alpha[y,x]
    selected = tested & paint[y,x] & (abs(output[y,x]-prior)<.012)
    weight = np.clip((prior[selected]-.075)/.16,0,1)*.88
    recovered = prior[selected] + (expected[selected]-prior[selected])*weight
    output[y[selected],x[selected]] = recovered
    return int(np.count_nonzero(selected))


def bridge_join(output, alpha, rgb, paint):
    """Finish the short buried transition between old and newly joined banks."""
    count = 0
    height, width = alpha.shape
    for sign in (1,-1):
        base = alpha if sign>0 else 1-alpha
        current = output if sign>0 else 1-output
        stable = (base > .58) & (current > .82)
        added = (base < .42) & (current > .86)
        if not added.any():
            continue
        nearby = cv.dilate(added.astype(np.uint8), np.ones((17,17),np.uint8)) != 0
        y,x = np.nonzero(paint & nearby & (current < .77))
        candidates = rgb[y,x]
        value = np.zeros(len(x),np.float32)
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1),(2,1),(1,2)):
            for reach in (1,2,3,4,5,6,7) if max(abs(dx),abs(dy)) == 1 else (1,2):
                sx, sy = dx*reach, dy*reach
                valid = (x-sx>=0)&(x+sx<width)&(y-abs(sy)>=0)&(y+abs(sy)<height)
                i = np.flatnonzero(valid)
                a = (y[i]-sy,x[i]-sx)
                b = (y[i]+sy,x[i]+sx)
                good = (stable[a]&added[b]) | (added[a]&stable[b])
                i = i[good]
                a = (y[i]-sy,x[i]-sx)
                b = (y[i]+sy,x[i]+sx)
                edge = rgb[b]-rgb[a]
                relative = candidates[i]-rgb[a]
                position = np.sum(relative*edge,axis=1) / np.maximum(np.sum(edge*edge,axis=1),.00001)
                relative -= position.clip(0,1)[:,None]*edge
                newly_covered = np.where(added[a][:,None], rgb[a], rgb[b])
                same_material = np.linalg.norm(candidates[i]-newly_covered,axis=1)<.076
                between = (np.linalg.norm(relative,axis=1)<.053) & (np.linalg.norm(edge,axis=1)<.32)
                similar = same_material | between
                np.maximum.at(value,i[similar],np.minimum(current[a],current[b])[similar])
        install = value > .82
        rows, columns = y[install], x[install]
        output[rows,columns] = value[install] if sign>0 else 1-value[install]
        count += int(np.count_nonzero(install))
    return count


def repair_interior_opacity(output, alpha, rgb, paint, radius):
    """Repair an enclosed opacity defect on demonstrably continuous material."""
    partly = (alpha > .04)&(alpha < .94)
    _, labels, stats, _ = cv.connectedComponentsWithStats(partly.astype(np.uint8))
    count = 0
    for index in np.unique(labels[partly&paint]):
        if not index:
            continue
        x,y,w,h,area = stats[index]
        if not 4 <= area <= 800 or max(w,h) > max(9, min(55,radius*1.1)):
            continue
        bounds = np.s_[max(0,y-4):y+h+4,max(0,x-4):x+w+4]
        defect = labels[bounds] == index
        if not paint[bounds][defect].all():
            continue
        rim = (cv.dilate(defect.astype(np.uint8),np.ones((7,7),np.uint8))!=0) & ~defect
        if np.count_nonzero(rim) < 12:
            continue
        before = alpha[bounds]
        opaque = np.mean(before[rim]>.97) > .99
        clear = np.mean(before[rim]<.023) > .99
        if not (opaque or clear):
            continue
        observed = rgb[bounds]
        base = np.median(observed[rim],axis=0)
        radius_rgb = np.quantile(np.linalg.norm(observed[rim]-base,axis=1),.8)
        difference = np.linalg.norm(observed[defect]-base,axis=1)
        if np.quantile(difference,.88) > min(.074, .033+1.65*radius_rgb):
            continue
        adjusted = output[bounds]
        install = defect & (abs(adjusted-before)<.028)
        adjusted[install] = 1 if opaque else 0
        count += int(np.count_nonzero(install))
    return count


def finish_closed_join(output, alpha, rgb, paint):
    """Remove a small prior matte remnant fully surrounded by a new solid join."""
    holes = (output < .74).astype(np.uint8)
    _, labels, stats, _ = cv.connectedComponentsWithStats(holes)
    count = 0
    for index in np.unique(labels[(holes!=0)&paint]):
        if not index:
            continue
        x,y,w,h,area = stats[index]
        if area>32 or max(w,h)>18:
            continue
        region = np.s_[max(0,y-3):y+h+3,max(0,x-3):x+w+3]
        hole = labels[region]==index
        if not paint[region][hole].all():
            continue
        solid = output[region]
        ring = (cv.dilate(hole.astype(np.uint8),np.ones((3,3),np.uint8))!=0) & ~hole
        newly = ring & (alpha[region]<.45) & (solid>.86)
        if np.count_nonzero(newly) < 2 or np.median(solid[ring])<.87:
            continue
        observed = rgb[region]
        donor = np.median(observed[newly],axis=0)
        difference = np.linalg.norm(observed[hole]-donor,axis=1)
        if np.quantile(difference,.9)>.084:
            existing = ring & (alpha[region]>.67) & (solid>.82)
            if np.count_nonzero(existing)<2 or area>14:
                continue
            bank = np.median(observed[existing],axis=0)
            direction = donor-bank
            fraction = np.sum((observed[hole]-bank)*direction,axis=1)/max(float(direction@direction),.0001)
            fit = np.linalg.norm(observed[hole]-bank-direction*fraction.clip(0,1)[:,None],axis=1)
            if np.quantile(fit,.90)>.056:
                continue
        solid[hole] = np.median(solid[ring])
        count += int(area)
    return count

def recover_glint(alpha, rgb, paint):
    """Fill short foreground concavities supported by source colors."""
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
    bridge = cv.morphologyEx(alpha, cv.MORPH_CLOSE, kernel)
    # A narrow reflective notch is only credible if neighboring material
    # and background differ mainly in lightness. Distinctly colored
    # reflections use the material continuity pass.
    spread = rgb.max(axis=2)-rgb.min(axis=2)
    if np.quantile(spread[paint],.82)>.061:
        return
    deficit = bridge - alpha
    candidates = (deficit > .08) & (bridge > .34) & paint
    if not candidates.any():
        return
    pure = cv.erode((alpha <= .015).astype(np.uint8), kernel) != 0
    if not pure.any():
        return
    # Sample trusted backdrop a short distance beyond the notch.
    _, donors = cv.distanceTransformWithLabels(
        (~pure).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL,
    )
    backdrop = cv.GaussianBlur(rgb, (0, 0), 1.7)
    palette = np.empty((int(donors.max()) + 1, 3), np.float32)
    palette[donors[pure]] = backdrop[pure]
    yy, xx = np.nonzero(candidates)
    background = palette[donors[yy, xx]]
    delta = rgb[yy, xx] - background
    brightness = delta.mean(axis=1)
    chroma = np.linalg.norm(delta - brightness[:, None], axis=1)
    evidence = np.zeros_like(alpha)
    evidence[yy, xx] = np.maximum(abs(brightness), chroma)
    signed = np.zeros_like(alpha)
    signed[yy, xx] = brightness
    count, labels, stats, _ = cv.connectedComponentsWithStats(candidates.astype(np.uint8))
    for index in range(1, count):
        x, y, width, height, size = stats[index]
        if not 26 <= size <= 140 or max(width, height) > 27:
            continue
        section = np.s_[max(0, y-4):y+height+4, max(0, x-4):x+width+4]
        region = labels[section] == index
        support = evidence[section]
        opacity = alpha[section]
        goal = bridge[section]
        if not np.any(region & (opacity > .33) & (support > .09)) or np.median(support[region]) < .046:
            continue
        lightness = signed[section][region]
        # A true opening can change color along a textured or shadowed
        # backdrop. The short reflected notch must separate consistently
        # from the nearby backdrop on one side of that lightness.
        if max(np.mean(lightness<-.041),np.mean(lightness>.041))<.83:
            continue
        accepted = region & (support > .080)
        weights = cv.GaussianBlur(accepted.astype(np.float32), (0, 0), .85)
        opacity[region] += (goal[region] - opacity[region]) * np.clip(weights[region] * 1.65, 0, 1)

