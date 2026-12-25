"""Check studio opacity against the sweep and adjacent solid material."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.special import ndtr


def _distance(mask):
    return cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5)


@dataclass
class Sweep:
    residual: np.ndarray
    noise: float

    @property
    def distance(self):
        return np.linalg.norm(self.residual, axis=2)


def sweep_model(rgb, alpha, paint):
    """Fit clean exterior samples near the stroke, excluding matte holes."""
    if paint.size > 480_000 or np.count_nonzero(paint) < 30:
        return None
    count, labels = cv.connectedComponents((alpha < .04).astype(np.uint8), connectivity=8)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    exterior = np.zeros(count, bool)
    exterior[border] = True
    exterior[0] = False
    deep = _distance(exterior[labels]) > 5
    donors = deep & (_distance(~paint) < 24) & ~paint
    y, x = np.nonzero(donors)
    if len(x) < 95:
        return None
    skip = max(1, len(x)//2200)
    norms = max(alpha.shape)
    center = np.array([float(x.mean()), float(y.mean())])
    design = np.column_stack((np.ones(len(x[::skip])), (x[::skip]-center[0])/norms,
                              (y[::skip]-center[1])/norms))
    samples = rgb[y[::skip], x[::skip]]
    stable = np.ones(len(samples), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(design[stable], samples[stable], rcond=None)[0]
        residual = np.linalg.norm(samples - design @ coef, axis=1)
        stable = residual <= max(.006, np.quantile(residual, .73))
    noise = float(np.quantile(residual, .77))
    if noise > .027:
        return None
    yy, xx = np.ogrid[:alpha.shape[0], :alpha.shape[1]]
    predicted = coef[0] + (xx[..., None]-center[0])*coef[1]/norms + (yy[..., None]-center[1])*coef[2]/norms
    return Sweep(rgb - predicted.astype(np.float32), noise)


def fill_material_dips(output, alpha, paint, sweep, radius):
    """Restore compact dips on solid material and retain the outer transition."""
    limit = max(.027, 3.8 * sweep.noise)
    mismatch = sweep.distance
    count, terrain = cv.connectedComponents((alpha < .56).astype(np.uint8), connectivity=8)
    outside = np.zeros(count, bool)
    outside[np.unique(np.r_[terrain[0], terrain[-1], terrain[:, 0], terrain[:, -1]])] = True
    outside[0] = False
    from_outside = _distance(~outside[terrain])
    for level in (.50, .72, .92):
        _, labels, stats, _ = cv.connectedComponentsWithStats((alpha < level).astype(np.uint8), connectivity=8)
        border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        touched = np.unique(labels[paint & (alpha < min(.72, level))])
        candidates = np.setdiff1d(touched, np.r_[0, border])
        for label in candidates:
            x, y, w, h, area = stats[label]
            if not 3 <= area <= min(500, .65 * radius**2) or min(w, h) > 16:
                continue
            region = np.s_[max(y-8, 0):y+h+8, max(x-8, 0):x+w+8]
            defect = labels[region] == label
            if np.mean(paint[region][defect]) < .94:
                continue
            photo = mismatch[region]
            if np.quantile(photo[defect], .18) < limit:
                continue
            footprint = max(9, 2 * min(w, h) + 3)
            disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (footprint, footprint))
            prior = alpha[region]
            upper = cv.morphologyEx(prior, cv.MORPH_CLOSE, disk)
            if np.quantile(upper[defect], .20) < .77:
                continue
            # Restore the depression inside the surrounding alpha envelope.
            # Membership at a low threshold finds pinholes whose faint halo
            # already reaches the outside at a higher threshold.
            support = cv.dilate(defect.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
            strength = np.clip((photo - .65*limit) / (.35*limit), 0., 1.)
            if level <= .5:
                # Once the hole is solidly supported as a group, small
                # reflective pixels inside it can still match the sweep.
                strength[defect & (from_outside[region] > 3.2)] = 1.
            target = prior + strength * np.maximum(upper-prior, 0.)
            active = support & paint[region] & (upper >= .77) & (from_outside[region] > 2.2)
            local = output[region]
            local[active] = np.maximum(local[active], target[active])
    return np.any(output != alpha)



def reconnect_split_shape(output, alpha, paint, sweep, radius):
    """Recover a missing piece joining two same-colored banks above the sweep."""
    if radius > 75 or sweep.noise > .016:
        return False
    solid = alpha >= .5
    count, banks = cv.connectedComponents(solid.astype(np.uint8), connectivity=8)
    if count < 3:
        return False
    chroma = sweep.residual - np.mean(sweep.residual, axis=2, keepdims=True)
    chroma_distance = np.linalg.norm(chroma, axis=2)
    color = chroma_distance > max(.044, 4.5*sweep.noise)
    depth = _distance(~solid)
    reach = min(29., radius*.68)
    possible = (color & ~solid & (depth <= reach)).astype(np.uint8)
    possible = cv.morphologyEx(possible, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3)))
    _, labels, stats, _ = cv.connectedComponentsWithStats(possible, connectivity=8)
    for label in np.unique(labels[paint & (possible != 0)]):
        x, y, w, h, area = stats[label]
        if not 14 <= area <= min(1050, .48*radius**2):
            continue
        region = np.s_[max(y-4, 0):y+h+4, max(x-4, 0):x+w+4]
        shape = labels[region] == label
        if not np.all(paint[region][shape]) or depth[region][shape].max() >= reach-.5:
            continue
        around = cv.dilate(shape.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
        reference = around & solid[region]
        donor_labels, counts = np.unique(banks[region][reference], return_counts=True)
        attached = donor_labels[counts >= 6]
        if len(attached) != 2 or not color[region][reference].mean() > .75:
            continue
        target = np.median(chroma[region][shape], axis=0)
        differences = np.linalg.norm(chroma[region] - target, axis=2)
        if np.quantile(differences[reference], .75) > max(.028, np.linalg.norm(target)*.38):
            continue
        join = shape | solid[region]
        softened = ndtr((_distance(join) - _distance(~join)) / .83)
        writable = around & paint[region] & (differences < max(.02, np.linalg.norm(target)*.6))
        output[region][writable] = np.maximum(output[region][writable], softened[writable])
    return np.any(output != alpha)


def protect_supported_pixels(output, alpha, paint, sweep):
    """Reject whole unsupported edge changes rather than punch small patches."""
    change = paint & (abs(output-alpha) > .07)
    if not change.any():
        return
    cuts = change & (alpha > .38) & (output < .64) & (alpha-output > .16)
    growth = change & (alpha < .28) & (output > .68)
    if not (cuts.any() or growth.any()):
        return
    distance = sweep.distance
    supported = cuts & (distance > max(.048, sweep.noise * 4.8))
    unsupported = growth & (distance < max(.026, sweep.noise * 2.8))
    if (np.count_nonzero(supported) > max(2, .25*np.count_nonzero(cuts))
            or np.count_nonzero(unsupported) > max(2, .13*np.count_nonzero(growth))):
        output[paint] = alpha[paint]


def guard_graph(matte, source, paint, proposal):
    """Check the older compact-click proposal against the same sweep."""
    if np.array_equal(proposal, matte):
        return proposal
    alpha = matte.astype(np.float32) / 65535
    rgb = source.astype(np.float32) / np.iinfo(source.dtype).max
    rgb = cv.GaussianBlur(rgb, (0, 0), .58)
    sweep = sweep_model(rgb, alpha, paint)
    target = proposal.astype(np.float32) / 65535
    if sweep is None:
        change = target - alpha
        growth = np.sum(np.maximum(change, 0))
        cut = np.sum(np.maximum(-change, 0))
        if cut > max(12, 2 * growth):
            return matte
        return proposal
    protect_supported_pixels(target, alpha, paint, sweep)
    return np.rint(target * 65535).astype(np.uint16)


def clear_connected_sweep(output, alpha, paint, sweep, radius):
    """Extend an existing opening where the continuous sweep shows through."""
    if radius > 64:
        return
    distance = sweep.distance
    threshold = max(.031, sweep.noise * 3.3)
    gap = distance < threshold
    # A tapering gap has foreground across both sides of a thin sweep
    # stripe. A pale highlight at a single exposed rim has one bank.
    bank = distance > max(.06, 1.85*threshold)
    bank &= alpha >= .49
    two_banks = np.zeros_like(bank)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for reach in (3, 5, 8):
            bounds = np.s_[reach:-reach, reach:-reach]
            forward = np.roll(bank, (dy*reach, dx*reach), axis=(0, 1))
            backward = np.roll(bank, (-dy*reach, -dx*reach), axis=(0, 1))
            two_banks[bounds] |= forward[bounds] & backward[bounds]
    near_plain = _distance(~gap) <= 3.3
    gap |= two_banks & near_plain & (distance < threshold + .026)
    count, labels = cv.connectedComponents(gap.astype(np.uint8), connectivity=8)
    backdrop = np.bincount(labels[gap & (alpha < .075)], minlength=count) >= 12
    backdrop[0] = False
    connected = backdrop[labels]
    depth = _distance(alpha >= .45)
    required = connected & two_banks & paint & (depth < min(16., radius * .7)) & (alpha > .32)
    if not 10 <= np.count_nonzero(required) <= min(850, radius**2*.55):
        return
    if np.count_nonzero(required & (alpha >= .63)) < 3:
        return
    # Keep the feather around both photographed banks. Do not erode
    # along the entire paint perimeter or across an unconnected dark patch.
    allowance = (cv.dilate(required.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0) & paint
    signed = _distance(~connected) - _distance(connected)
    optical = cv.GaussianBlur(ndtr(signed / .86), (0, 0), .5)
    soft = allowance & (distance < max(.06, threshold * 2.4))
    output[soft] = np.minimum(output[soft], optical[soft])


def fill_supported_wedge(output, alpha, paint, sweep, radius):
    """Lift a short open opacity dip when solid source spans the gap."""
    if radius > 58:
        return
    distance = sweep.distance
    closure_size = int(min(21, max(11, 2 * round(radius * .22) + 1)))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (closure_size, closure_size))
    envelope = cv.morphologyEx(alpha, cv.MORPH_CLOSE, disk)
    # Photo agreement must also support the interior. A closing envelope
    # alone could glue two fingertips or smooth away fabric structure.
    material = distance > max(.093, 6*sweep.noise)
    sure_inside = (alpha > .94) & material
    nearby = cv.dilate(sure_inside.astype(np.uint8), np.ones((11, 11), np.uint8)) != 0
    solid_distance = _distance(material)
    possible = (envelope - alpha > .14) & (envelope > .81) & (solid_distance > 2.2) & nearby
    if np.count_nonzero(possible & paint) < 5:
        return
    count, labels, stats, _ = cv.connectedComponentsWithStats(possible.astype(np.uint8), connectivity=8)
    for label in np.unique(labels[possible & paint]):
        if not 5 <= stats[label, cv.CC_STAT_AREA] <= min(360, radius**2 * .44):
            continue
        patch = labels == label
        if not np.all(paint[patch]):
            continue
        # Smooth the lift from the new interior to fractional pixels. Deep
        # inside a high-contrast surface, a compact dip can be fully opaque.
        stretch = cv.dilate(patch.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
        confidence = np.clip((solid_distance-1.75) / 1.5, 0., 1.)
        available = stretch & paint & (envelope > .77) & nearby
        expected = np.maximum(envelope, np.where(patch & (solid_distance > 3.5), .987, 0.))
        result = alpha + np.maximum(expected - alpha, 0.) * confidence
        output[available] = np.maximum(output[available], result[available])


def fill_material_junction(output, alpha, paint, sweep, radius):
    """Match a weak material at a junction to nearby opaque samples of itself."""
    if radius > 52:
        return
    residual = sweep.residual
    distance = sweep.distance
    opaque = alpha >= .96
    strong = opaque & (distance > .34)
    strong_neighbors = cv.dilate(strong.astype(np.uint8), np.ones((19, 19), np.uint8)) != 0
    weak = (distance >= max(.056, 5*sweep.noise)) & (distance <= .27)
    translucent = (alpha >= .34) & (alpha <= .91)
    candidates = paint & weak & translucent & strong_neighbors
    if not candidates.any():
        return
    source = residual[candidates]
    strength = distance[candidates]
    y, x = np.nonzero(candidates)
    sum_opacity = np.zeros(len(source))
    matches = np.zeros(len(source))
    for dy, dx in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        for reach in (3, 6, 9):
            yy = np.clip(y+dy*reach, 0, alpha.shape[0]-1)
            xx = np.clip(x+dx*reach, 0, alpha.shape[1]-1)
            ref = distance[yy, xx]
            same = np.linalg.norm(source-residual[yy, xx], axis=1) < np.minimum(.032, .27*strength)
            same &= opaque[yy, xx] & (ref < .3)
            sum_opacity[same] += np.minimum(1, strength[same] / ref[same])
            matches[same] += 1
    proposed = sum_opacity / np.maximum(matches, 1)
    old = alpha[y, x]
    # Subpixel edge samples generally match a dimmer mixture than either
    # solid bank. Restore the plateau only where multiple donor rays agree.
    enough = (matches >= 2) & (proposed > old + .09)
    if np.count_nonzero(enough) < 5:
        return
    local = np.zeros(alpha.shape, np.float32)
    local[y[enough], x[enough]] = proposed[enough] - old[enough]
    lifted = cv.GaussianBlur(local, (0, 0), .7)
    apply = candidates & (local > 0)
    target = np.minimum(1., alpha[apply] + lifted[apply])
    output[apply] = np.maximum(output[apply], target)
