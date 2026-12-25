"""Evidence-constrained full-resolution selection, independent of rendering."""

from time import monotonic

import cv2 as cv
import numpy as np

from .anatomy import overlap, region
from .detail_selection import propose
from .mask_inspection import inspect_mask
from .spline_refinement import rasterize


def faces(regions, poses):
    visible = []
    for _, joints in poses:
        points = np.asarray(joints)[:5]
        points = points[(points[:, 2] >= 0.25) & np.isfinite(points).all(axis=1), :2]
        if len(points):
            visible.append(points)
    for r in regions:
        if r["kind"] == "head" and visible:
            x, y, X, Y = r["box"]
            center = np.array([(x + X) * 0.5, (y + Y) * 0.5])
            nearby = [
                p
                for p in visible
                if np.any(
                    (p[:, 0] >= x) & (p[:, 0] < X) & (p[:, 1] >= y) & (p[:, 1] < Y)
                )
            ]
            if nearby:
                r["face_points"] = min(
                    nearby, key=lambda p: np.linalg.norm(np.median(p, axis=0) - center)
                ).tolist()


def fuse(rgb, initial, support, anchor, candidate, confidence, metrics):
    """Require agreement with local image evidence for a change to a native contour."""
    # Choose the dominant global interpretation per pixel. A disagreement with
    # the 1536 view requires support in both the context and native views.
    agree = np.abs(initial - support) < 0.24
    global_vote = np.where(agree, 0.8 * initial + 0.2 * support, anchor)
    # Sharp source transitions already located in the context pass are a much
    # better anchor than an upsampled neural edge. Use model scores for class
    # decisions, never as photographic opacity inside the subject.
    uncertain = (anchor > 0.015) & (anchor < 0.985)
    same = (anchor >= 0.5) == (global_vote >= 0.5)
    out = anchor.copy()
    use = uncertain & same & agree
    out[use] += 0.085 * (global_vote[use] - out[use])
    supported = (candidate >= 0.5) == (global_vote >= 0.5)
    update = (confidence > 0.55) & (supported | (confidence > 0.94))
    # A rare exact plateau may be a highlight or shadow. Changing its class
    # requires a continuous run with two-scale corroboration.
    stable = (anchor == 0) | (anchor == 1)
    strong = (
        update
        & (confidence > 0.90)
        & supported
        & agree
        & (np.abs(candidate - global_vote) < 0.16)
    )
    strong &= cv.boxFilter(strong.astype("f"), -1, (3, 3)) >= 0.55
    # A new exact region must be attached to the same material, and
    # the proposed contour must have stronger optical support. A lighting
    # gradient across skin can otherwise open arbitrary slits in the arm.
    changing = strong & ((candidate >= 0.5) != (anchor >= 0.5))
    strong &= ~stable & ~changing
    radius = max(1, round(max(anchor.shape) / 4000))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for target in (0, 1):
        parts = (changing & ((candidate >= 0.5) == target)).astype("uint8")
        count, labels, stats, _ = cv.connectedComponentsWithStats(parts)
        for j, (x, y, w, h, size) in enumerate(stats[1:], 1):
            if size < 6 * radius * radius:
                continue
            pad = 5 * radius
            sl = np.s_[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
            part = (labels[sl] == j).astype("uint8")
            ring = cv.dilate(part, kernel) > part
            original = (anchor[sl] >= 0.5).astype("uint8")
            contact = ring & (original == target)
            if contact.sum() < 0.35 * ring.sum():
                continue
            color = rgb[sl]
            contrast = np.linalg.norm(
                cv.dilate(color, kernel) - cv.erode(color, kernel), axis=2
            )
            boundary = ring & ~contact
            if not boundary.any() or np.median(contrast[boundary]) < max(
                0.075, 1.25 * np.median(contrast[contact])
            ):
                continue
            strong[sl][part > 0] = True
    update &= ~stable | strong
    weight = np.where(strong, 0.96, 0.27) * confidence
    out[update] += weight[update] * (candidate[update] - out[update])
    out[strong & (candidate > 0.90)] = 1
    out[strong & (candidate < 0.10)] = 0
    metrics["fusion"] = {
        "global_agreement": float(agree.mean()),
        "global_edge_votes": int(use.sum()),
        "local_adjustments": int(update.sum()),
        "class_changes": int(((anchor >= 0.5) != (out >= 0.5)).sum()),
    }
    return out


def remeasure(rgb, alpha, anchor, uncertain, boxes, scale, iteration):
    """Resample disputed profiles against both banks at a new radius.
    Evaluate only the pixels in flagged windows, including internal gaps.
    """
    out = alpha.copy()
    radius = max(2, round((3.5 if iteration == 0 else 6) * scale))
    for box in boxes:
        sl = region(box)
        y, x = np.where(uncertain[sl])
        if not len(y):
            continue
        # Estimate a local inward normal independently of body part or pose.
        a = alpha[sl]
        b = cv.GaussianBlur(a, (0, 0), max(0.55, scale * (0.85 + iteration * 0.5)))
        dx = cv.Sobel(b, cv.CV_32F, 1, 0)[y, x]
        dy = cv.Sobel(b, cv.CV_32F, 0, 1)[y, x]
        length = np.maximum(0.01, np.hypot(dx, dy))
        x = x + box[0]
        y = y + box[1]

        def sample(d, x=x, y=y, dx=dx, dy=dy, length=length):
            return (
                np.clip(
                    y + np.rint(d * dy / length).astype(int), 0, alpha.shape[0] - 1
                ),
                np.clip(
                    x + np.rint(d * dx / length).astype(int), 0, alpha.shape[1] - 1
                ),
            )

        pos, neg = sample(radius), sample(-radius)
        fg, bg = rgb[pos], rgb[neg]
        v = fg - bg
        power = (v * v).sum(1)
        z = rgb[y, x] - bg
        cov = np.clip((z * v).sum(1) / np.maximum(power, 1e-6), 0, 1)
        fit = np.linalg.norm(z - cov[:, None] * v, axis=1)
        good = (
            (power > 0.14**2)
            & (alpha[pos] > 0.97)
            & (alpha[neg] < 0.03)
            & (fit < 0.04)
            & (length > 0.2)
        )
        # Leave intentional sharp turns and oblique multi-edge profiles alone.
        good &= (alpha[sample(1)] >= alpha[sample(-1)]) & (
            np.abs(anchor[y, x] - alpha[y, x]) < 0.48
        )
        good &= (anchor[y, x] != 0) & (anchor[y, x] != 1)
        value = alpha[y, x]
        adjusted = value + np.clip(cov - value, -0.23, 0.23) * (
            0.6 if iteration == 0 else 0.35
        )
        out[y[good], x[good]] = adjusted[good]
    return out


def hand_check(rgb, alpha, anchor, regions, portrait, metrics):
    """Cross-check local classes on hand crops. Never use landmarks as outlines."""
    used = []
    adjusted = 0
    out = alpha.copy()
    if portrait is not None:
        for r in reversed(regions):
            box = r["box"]
            if r["kind"] != "hand" or any(overlap(box, q) > 0.28 for q in used):
                continue
            used.append(box)
            sl = region(box)
            crop = rgb[sl]
            vote = portrait(crop)
            if (
                vote.shape != crop.shape[:2]
                or not np.isfinite(vote).all()
                or np.ptp(vote) < 0.5
            ):
                continue
            z = out[sl]
            prior = anchor[sl]
            # Keep padded border out of a decision. A second model can veto
            # isolated losses or additions in a previously exact core.
            pad = max(1, round(min(z.shape) * 0.072))
            usable = np.zeros_like(z, bool)
            usable[pad:-pad, pad:-pad] = True
            veto = usable & (
                ((vote > 0.94) & (prior == 1)) | ((vote < 0.06) & (prior == 0))
            )
            adjusted += int(np.count_nonzero(veto & (z != prior)))
            z[veto] = prior[veto]
            # Both sides must have reference colors in the source. This
            # deliberately limits the vote near narrow gaps and highlights.
            near = (prior > 0) & (prior < 1) & (z > 0) & (z < 1) & usable
            if not near.any():
                continue
            fg = (vote > 0.98) & (prior > 0.98)
            bg = (vote < 0.02) & (prior < 0.02)
            if not fg.any() or not bg.any():
                continue
            from .detail_selection import _source_samples

            df, f = _source_samples(crop, fg)
            db, b = _source_samples(crop, bg)
            v = f - b
            power = (v * v).sum(2)
            mix = np.clip(((crop - b) * v).sum(2) / np.maximum(power, 1e-5), 0, 1)
            near &= (power > 0.15**2) & (np.maximum(df, db) < max(4, pad * 0.3))
            near &= (abs(vote - mix) < 0.24) & (abs(mix - z) < 0.5)
            z[near] += 0.25 * (mix[near] - z[near])
            adjusted += int(near.sum())
    metrics["hand_verification"] = {"crops": len(used), "adjustments": adjusted}
    return out


def secure_cores(alpha, hair, sigma, solid, clear):
    # A nonhair fractional value is meaningful only beside a real boundary.
    # Distance to the opposite class also respects enclosed loops.
    margin = max(1.5, 3.1 * sigma + 0.35)
    for fg, guard in ((True, solid), (False, clear)):
        side = (alpha >= 0.5) == fg
        deep = cv.distanceTransform(side.astype("uint8"), cv.DIST_L2, 5) > margin
        guard |= deep & ~hair


def protect_cloth(rgb, alpha, hair, metrics):
    """Check isolated exterior slivers and undercut opaque dark materials."""
    scale = max(alpha.shape) / 4000
    h, w = alpha.shape
    dark = (rgb.max(2) < 0.23) & (np.ptp(rgb, axis=2) < 0.12)
    size = max(1, round(scale * 2))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * size + 1,) * 2)
    core = cv.erode(((alpha > 0.99) & dark).astype("uint8"), disk) > 0
    # Require continuity with a solid bank and a confirmed light exterior.
    # The source darkness alone never justifies expansion.
    # A narrow neck (e.g. the far edge of a sleeve under an arm) can
    # connect diagonally to the supported dark core.
    connected = core.astype("uint8")
    for _ in range(max(2, round(scale * 9))):
        connected = cv.dilate(connected, np.ones((3, 3), "uint8"))
        connected[~dark] = 0
    changes = np.zeros(alpha.shape, bool)
    for axis in [0, 1]:
        for sign in (-1, 1):
            offset = sign * max(3, round(6 * scale))
            opposite = sign * max(4, round(10 * scale))
            connection = np.roll(core, offset, axis=axis)
            surface = np.roll(
                (alpha < 0.01) & (rgb[:, :, 1] > 0.48), -opposite, axis=axis
            )
            side = dark & (alpha < 1) & (connection | (connected > 0)) & surface & ~hair
            y, x = np.where(side)
            inside = (
                (x > abs(opposite))
                & (x < w - abs(opposite))
                & (y > abs(opposite))
                & (y < h - abs(opposite))
            )
            y, x = y[inside], x[inside]

            def indices(d, axis=axis, x=x, y=y):
                return (y - d, x) if axis == 0 else (y, x - d)

            good = np.ones(len(y), bool)
            for d in range(0, abs(offset)):
                good &= dark[indices(d * sign)]
            good |= (connected[y, x] > 0) & (alpha[y, x] < 0.5)
            # Verify the inner material reaches a strong source transition
            # with a light shore directly outside. Respect dark studio rails.
            shore = np.stack(
                [rgb[indices(-sign * d)][:, 1] for d in range(abs(opposite) + 1)],
                axis=1,
            )
            good &= (np.diff(shore, axis=1).max(1) > 0.17) & (
                np.diff(shore, axis=1).min(1) > -0.085
            )
            good &= (shore[:, 1] < 0.20) | ((shore[:, 0] < 0.18) & (alpha[y, x] < 0.5))
            changes[y[good], x[good]] = True
    alpha[changes] = 1
    # An undercut can leave a dark-to-skin seam at the inner side of
    # recovered cloth. Only seal a short crack where the source itself
    # shows a single material transition between two selected banks.
    bank = cv.dilate(changes.astype("uint8"), disk) > 0
    pad = max(3, round(5 * scale))
    inside = bank & (alpha < 1) & ~hair
    y, x = np.where(inside)
    ok = (x >= pad) & (x < w - pad) & (y >= pad) & (y < h - pad)
    y, x = y[ok], x[ok]
    for dx, dy in [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
    ]:
        outer = y + dy * pad, x + dx * pad
        clothed = y - dy, x - dx
        skin = rgb[outer]
        textile = rgb[clothed]
        eligible = (
            (alpha[outer] > 0.99)
            & (alpha[clothed] > 0.99)
            & (skin[:, 0] - skin[:, 2] > 0.06)
            & (skin[:, 1] > 0.38)
        )
        eligible &= dark[clothed] & (rgb[y, x, 1] < skin[:, 1])
        v = skin - textile
        diff = rgb[y, x] - textile
        k = np.clip(
            np.sum(diff * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 0.001), 0, 1
        )
        eligible &= np.linalg.norm(diff - v * k[:, None], axis=1) < 0.095
        # Prevent crossings that reverse into a second limb.
        last = textile[:, 1]
        for d in range(pad + 1):
            level = rgb[y + d * dy, x + d * dx, 1]
            eligible &= level >= last - 0.055
            last = level
        alpha[y[eligible], x[eligible]] = 1
    _, labels, stats, _ = cv.connectedComponentsWithStats(
        (alpha >= 0.5).astype("uint8")
    )
    removed = 0
    for k in np.flatnonzero(stats[1:, 4] < max(3, round(56 * scale**2))) + 1:
        x, y, width, height, _ = stats[k]
        sl = np.s_[y : y + height, x : x + width]
        yy, xx = np.where(labels[sl] == k)
        yy += y
        xx += x
        if hair[yy, xx].any() or np.min(rgb[yy, xx, 1]) < 0.55:
            continue
        colors = rgb[yy, xx]
        if np.ptp(colors, axis=1).max() > 0.15:
            continue
        gap = max(2, round(8 * scale))
        for dx, dy in ((gap, 0), (-gap, 0), (0, gap), (0, -gap)):
            if (
                (xx - dx).min() < 0
                or (xx + dx).min() < 0
                or (yy - dy).min() < 0
                or (yy + dy).min() < 0
                or (xx + abs(dx)).max() >= w
                or (yy + abs(dy)).max() >= h
            ):
                continue
            # Permit lateral chromatic fringing on thin, bright slivers
            # when the green channel continues exactly across the paper.
            error = abs(colors - rgb[yy + dy, xx + dx])
            match = (np.max(error, axis=1) < 0.045) | (
                (error[:, 1] < 0.06) & (error.mean(1) < 0.083)
            )
            if (
                match.mean() > 0.9
                and np.all(alpha[yy + dy, xx + dx] < 0.01)
                and core[yy - dy, xx - dx].mean() > 0.7
            ):
                alpha[yy, xx] = 0
                removed += len(yy)
                break
    metrics["textile_recovered"] = int(changes.sum())
    metrics["paper_specks"] = removed


def enhance(
    rgb,
    initial,
    support,
    anchor,
    poses,
    infer,
    vision,
    metrics,
    debug,
    proposals=None,
    portrait=None,
    natural=False,
):
    from .hair_matte import refine_hair

    precision = metrics["precision"]
    sigma = precision["sigma_target"]
    stages = precision["stages"]
    start = monotonic()
    if proposals is None:
        proposals = propose(
            rgb, initial, anchor, poses, infer, vision.hand_points, metrics
        )
    candidate, confidence, regions = proposals
    faces(regions, poses)
    metrics["detail_regions"] = regions
    t_fuse = monotonic()
    alpha = fuse(rgb, initial, support, anchor, candidate, confidence, metrics)
    metrics["fusion_seconds"] = round(monotonic() - t_fuse, 4)
    stages["local_selection"] = round(monotonic() - start, 4)
    start = monotonic()
    alpha, hair = refine_hair(rgb, alpha, regions, metrics, vision.hair_confidence)
    stages["hair_matte"] = round(monotonic() - start, 4)
    start = monotonic()
    from .crossing_detail import refine_crossings
    from .roll_edge import bridge

    alpha = bridge(rgb, alpha, hair, regions, sigma, metrics)
    alpha = refine_crossings(rgb, alpha, hair, metrics)
    from .material_edge import floor_contact, repair

    alpha = repair(rgb, alpha, hair, metrics, sigma=sigma)

    alpha = floor_contact(rgb, alpha, hair, regions, metrics, sigma)
    verified = hand_check(rgb, alpha, anchor, regions, portrait, metrics)
    np.copyto(alpha, verified, where=~hair)
    protect_cloth(rgb, alpha, hair, metrics)
    from .pale_continuity import restore

    alpha = restore(rgb, alpha, hair, metrics, sigma)
    stages["specialized"] = round(monotonic() - start, 4)
    start = monotonic()
    solid, clear, uncertain, boxes = inspect_mask(
        rgb, alpha, anchor, hair, sigma, metrics
    )
    history = []
    for i in range(2):
        if not boxes:
            break
        retry = remeasure(
            rgb, alpha, anchor, uncertain, boxes, max(alpha.shape) / 4000, i
        )
        if not np.any(retry != alpha):
            break
        check = {}
        result = inspect_mask(rgb, retry, anchor, hair, sigma, check)
        # Accept only independent improvements. Ties favor the earlier estimate.
        changed = 0
        for box in boxes:
            s = region(box)
            if np.count_nonzero(result[2][s]) < np.count_nonzero(uncertain[s]):
                alpha[s] = retry[s]
                changed += 1
        history.append(dict(attempted=len(boxes), accepted=changed))
        if not changed:
            break
        solid, clear, uncertain, boxes = inspect_mask(
            rgb, alpha, anchor, hair, sigma, metrics
        )
    metrics["retry_history"] = history
    precision["extra_passes"] += len(history)
    stages["inspection_retry"] = round(monotonic() - start, 4)
    start = monotonic()
    secure_cores(alpha, hair, sigma, solid, clear)
    final = rasterize(rgb, alpha, hair, solid, clear, sigma, metrics)
    if natural:
        from .finger_gap import polish, recover
        from .natural_edge import refine

        final = recover(rgb, final, hair, regions, metrics)
        final = refine(rgb, final, hair, sigma, metrics, width=0.85)
        final = polish(final, hair, regions, metrics)
    stages["rasterization"] = round(monotonic() - start, 4)
    if natural:
        from . import nail_finish, shoe_finish, slit
        from .pale_continuity import restore_material

        # Fit exterior transitions before resolving enclosed spaces.
        for module in (nail_finish, slit, shoe_finish):
            start = monotonic()
            final = module.refine(rgb, final, hair, regions, metrics)
            stages[module.__name__.rsplit(".", 1)[-1]] = round(monotonic() - start, 4)
        start = monotonic()
        final = restore_material(rgb, final, hair, metrics, sigma)
        stages["material_continuity"] = round(monotonic() - start, 4)
        metrics["_hair_guard"] = hair
    start = monotonic()
    audit = {}
    _, _, remaining, boxes = inspect_mask(rgb, final, anchor, hair, sigma, audit)
    metrics["final_inspection"] = audit["inspection"]
    metrics["review_boxes"] = boxes
    if boxes:
        metrics.setdefault("warnings", []).append(
            f"Inspect {len(boxes)} uncertain boundary regions."
        )
    stages["audit"] = round(monotonic() - start, 4)
    if debug:
        metrics["_maximum_maps"] = {
            "context": anchor,
            "before_spline": alpha,
            "hair": hair,
            "review": remaining,
            "local_support": confidence,
        }
        metrics["_uncertainty"] = np.maximum.reduce(
            [
                remaining.astype("f"),
                np.minimum(final, 1 - final) * 2,
                abs(initial - final),
            ]
        )
    return final
