"""Source-space coverage edits and rendering fields."""

from math import acos, ceil, floor, pi, sqrt

import cv2 as cv
import numpy as np
import tifffile
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPainterPathStroker, QPolygonF
from studio_backdrop.utils import resize

MASKS = ("subject", "backdrop", "floor", "transition", "exterior", "shadow")
REMOVE_LOOP_OVERLAP = .20
REMOVE_LOOP_MIN_HIT_RADIUS = 4


def _polygon(points, feather, region):
    ys, xs = region
    coverage = np.zeros((ys.stop - ys.start, xs.stop - xs.start), np.uint8)
    vertices = np.rint((points - (xs.start, ys.start)) * 256).astype(np.int32)
    cv.fillPoly(coverage, [vertices], 1, shift=8)
    if feather:
        # Pad for a polygon that reaches a crop or source edge.
        distance = cv.distanceTransform(np.pad(coverage, 1), cv.DIST_L2, cv.DIST_MASK_PRECISE)
        return np.clip((distance[1:-1, 1:-1] - .5) / feather, 0, 1)
    return coverage


def _brush(points, edit, region, *, accumulate=True):
    ys, xs = region
    coverage = np.zeros((ys.stop - ys.start, xs.stop - xs.start), np.float32)
    radius = float(edit["size"]) * .5
    softness = float(edit.get("softness", .5))
    flow = float(edit.get("flow", 1))

    def stamp(x, y, pressure):
        r = max(.5, radius * pressure)
        x0, x1 = max(xs.start, floor(x-r-1)), min(xs.stop, ceil(x+r+1))
        y0, y1 = max(ys.start, floor(y-r-1)), min(ys.stop, ceil(y+r+1))
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        distance = np.hypot(xx - x, yy - y)
        strength = np.clip((r + .5 - distance) / max(softness * r, 1), 0, 1)
        area = coverage[y0-ys.start:y1-ys.start, x0-xs.start:x1-xs.start]
        if accumulate:
            area += (1 - area) * (strength * flow * pressure)
        else:
            np.maximum(area, strength * flow * pressure, out=area)

    def spacing(pressure):
        return max(.5, radius * pressure * .25)

    # Carry unused spacing across input events. Each impression sets the spacing
    # to the next one using its pressure-adjusted footprint.
    step = remaining = spacing(points[0, 2])
    stamp(*points[0])
    for start, end in zip(points[:-1], points[1:]):
        direction = end - start
        distance = np.linalg.norm(direction[:2])
        while distance > 0 and remaining <= distance:
            sample = start + direction * (remaining / distance)
            stamp(*sample)
            step = spacing(sample[2])
            remaining += step
        remaining -= distance
    if len(points) > 1 and remaining < step:
        stamp(*points[-1])
    return coverage


def _patch(shape, edit):
    if edit["kind"] == "brush_selection":
        return _brush_selection(shape, edit["strokes"], edit.get("clip"))
    points = np.array(edit["points"], dtype=np.float64, copy=True)
    if edit["kind"] == "brush":
        if points.ndim != 2 or points.shape[1] not in (2, 3) or not len(points):
            raise ValueError("A brush needs source coordinates and optional pressure")
        if points.shape[1] == 2:
            points = np.column_stack((points, np.ones(len(points))))
        points[:, 2] = points[:, 2].clip(0, 1)
        margin = float(edit["size"]) * .5 + 2
    elif edit["kind"] == "lasso" and points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3:
        margin = 1
    else:
        raise ValueError("A lasso needs three or more source points")
    if not np.isfinite(points).all() or not np.isfinite(margin) or margin < 1:
        raise ValueError("Invalid mask geometry")
    x0, y0 = points[:, :2].min(axis=0) - margin
    x1, y1 = points[:, :2].max(axis=0) + margin
    h, w = shape
    region = np.s_[max(0, floor(y0)):min(h, ceil(y1) + 1),
                   max(0, floor(x0)):min(w, ceil(x1) + 1)]
    if any(axis.stop <= axis.start for axis in region):
        return None
    if edit["kind"] == "brush" and edit.get("radial_falloff"):
        from .adaptive_smooth import radial_coverage

        weight = radial_coverage(points[:, :2], region, float(edit["size"]) / 2, edit["softness"],
                                 blend_overlap=edit.get("blend_overlap", False),
                                 stable=edit.get("stable_radial", False))
    elif edit["kind"] == "brush":
        weight = _brush(points, edit, region)
    else:
        weight = _polygon(points, float(edit.get("feather", 0)), region).astype(np.float32)
    selection = edit.get("selection")
    if selection:
        # Use the full local lasso bounds for distance, then intersect the brush.
        # Padding by the feather radius prevents the brush crop from creating an edge.
        ys, xs = region
        pad = ceil(selection.get("feather", 0)) + 2
        expanded = np.s_[max(0, ys.start-pad):min(h, ys.stop+pad),
                         max(0, xs.start-pad):min(w, xs.stop+pad)]
        selected = _polygon(np.asarray(selection["points"]), selection.get("feather", 0), expanded)
        y, x = ys.start-expanded[0].start, xs.start-expanded[1].start
        weight *= selected[y:y+weight.shape[0], x:x+weight.shape[1]]
    return region, weight * float(edit.get("opacity", 1))


def _brush_selection(shape, strokes, clip):
    patches = []
    for stroke in strokes:
        patch = _patch(shape, {**stroke, "kind": "brush"})
        if patch is not None:
            patches.append((*patch, stroke["operation"]))
    if not patches:
        return None
    x0, y0, x1, y1 = clip if clip is not None else (0, 0, shape[1], shape[0])
    region = tuple(slice(max(low, min(bounds[axis].start for bounds, _, _ in patches)),
                         min(high, max(bounds[axis].stop for bounds, _, _ in patches)))
                   for axis, (low, high) in enumerate(((y0, y1), (x0, x1))))
    if any(axis.stop <= axis.start for axis in region):
        return None
    coverage = np.zeros(tuple(axis.stop - axis.start for axis in region), np.float32)
    for bounds, weight, operation in patches:
        overlap = tuple(slice(max(axis.start, whole.start), min(axis.stop, whole.stop))
                        for axis, whole in zip(bounds, region))
        if any(axis.stop <= axis.start for axis in overlap):
            continue
        local = tuple(slice(axis.start - whole.start, axis.stop - whole.start)
                      for axis, whole in zip(overlap, region))
        sample = tuple(slice(axis.start - source.start, axis.stop - source.start)
                       for axis, source in zip(overlap, bounds))
        weight = weight[sample]
        current = coverage[local]
        if operation == "add":
            current += (1 - current) * weight
        else:
            current *= 1 - weight
    return region, coverage


def exclude_erased(weight, region, strokes, *, stable=False):
    """Subtract later eraser strokes from the current paint coverage in place."""
    origin = (region[1].start, region[0].start)
    for stroke in strokes:
        if not stroke.get("erase"):
            continue
        if stroke.get("weighted_subtract"):
            from .adaptive_smooth import subtract_radial

            subtract_radial(weight, region, stroke["points"], stroke["radius"],
                            stroke["softness"] / 100, stroke["strength"] / 100, stable=stable)
            continue
        points = np.array(stroke["points"], dtype=np.float64)
        points[:, :2] -= origin
        patch = _patch(weight.shape, {
            "kind": "brush", "points": points, "size": 2 * stroke["radius"],
            "softness": 0, "radial_falloff": stroke.get("radial_falloff", False),
            "stable_radial": stable,
        })
        if patch is not None:
            local, erased = patch
            remaining = weight[local]
            np.subtract(remaining, erased, out=remaining)
            np.maximum(remaining, 0, out=remaining)


def closes_remove_loop(points, radius, scale=1):
    """Resolve a simple loop in source pixels. Scale supports legacy audit replays."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 4:
        return False
    relative = (points - points[0]) * scale
    distance = np.linalg.norm(relative, axis=1)
    brush_radius = radius * scale
    reach = distance.max()
    if brush_radius <= 0 or reach <= brush_radius:
        return False
    # Give narrow brushes a small release target on a clearly drawn outline.
    hit_radius = (max(brush_radius, REMOVE_LOOP_MIN_HIT_RADIUS)
                  if reach >= 4 * REMOVE_LOOP_MIN_HIT_RADIUS else brush_radius)
    # Area shared by equal disks, divided by the area of one brush dab.
    separation = min(1, distance[-1] / (2 * hit_radius))
    overlap = 2 * (acos(separation) - separation * sqrt(1 - separation**2)) / pi
    if overlap < REMOVE_LOOP_OVERLAP and not _overshoots_remove_start(relative, brush_radius):
        return False

    # Ignore up to one source pixel of motion noise in newly authored edits.
    # Check the raw release position first and keep all samples for coverage.
    jitter = min(1, reach / 8)
    contour = relative.astype(np.float32)
    vertices = cv.approxPolyDP(contour, jitter, closed=True).reshape(-1, 2)
    if _simple_remove_outline(vertices):
        return True

    # A short overshoot can cross the departing edge. Keep the open
    # approximation's endpoints so only contacts at that seam are forgiven.
    vertices = cv.approxPolyDP(contour, jitter, closed=False).reshape(-1, 2)
    if not np.array_equal(vertices[-1], contour[-1]):
        vertices = np.vstack((vertices, contour[-1]))
    seam_radius = max(brush_radius, np.linalg.norm(contour[-1].astype(np.float64)))
    return _simple_remove_outline(vertices, seam_radius=seam_radius)


def _overshoots_remove_start(relative, radius):
    """Allow a release just past a direct return to the starting center."""
    diameter = 2 * radius
    tail_start = np.flatnonzero(np.linalg.norm(relative, axis=1) >= diameter)
    if not len(tail_start):
        return False
    tail = relative[tail_start[-1]:]
    steps = np.diff(tail, axis=0)
    length = np.linalg.norm(steps, axis=1)
    fractions = np.divide(-np.sum(tail[:-1] * steps, axis=1), length**2,
                          out=np.zeros_like(length), where=length > 0).clip(0, 1)
    nearest = tail[:-1] + fractions[:, None] * steps
    remaining = np.cumsum(length[::-1])[::-1] - fractions * length
    return bool(np.any((np.linalg.norm(nearest, axis=1) <= min(1, radius / 4))
                       & (remaining > 0) & (remaining <= diameter)))


def _simple_remove_outline(vertices, *, seam_radius=0):
    vertices = np.asarray(vertices, dtype=np.float64)
    has_closing_edge = len(vertices) > 1 and np.linalg.norm(vertices[-1] - vertices[0]) > 1e-8
    if len(vertices) > 1 and not has_closing_edge:
        vertices = vertices[:-1]
    starts = vertices
    ends = np.roll(vertices, -1, axis=0)
    segments = ends - starts
    if len(vertices) < 3 or np.any(np.linalg.norm(segments, axis=1) <= 1e-8):
        return False

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    def same_side(a, b):
        return ((a > 1e-8) & (b > 1e-8)) | ((a < -1e-8) & (b < -1e-8))

    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    if seam_radius:
        outside = np.flatnonzero(np.linalg.norm(vertices - vertices[0], axis=1) > seam_radius)
        if not len(outside):
            return False
        first_outside, last_outside = outside[[0, -1]]

    def seam_contact(i, j):
        if not seam_radius:
            return False
        if has_closing_edge and j == len(vertices) - 1:
            return i < first_outside or i >= last_outside
        if i >= first_outside or j < last_outside:
            return False
        determinant = cross(segments[i], segments[j])
        if abs(determinant) > 1e-8:
            fraction = cross(starts[j] - starts[i], segments[j]) / determinant
            contact = starts[i] + fraction * segments[i]
            return np.linalg.norm(contact - vertices[0]) <= seam_radius + 1e-8
        endpoints = np.array([starts[i], ends[i], starts[j], ends[j]])
        shared = np.all((endpoints >= np.maximum(low[i], low[j]) - 1e-8)
                        & (endpoints <= np.minimum(high[i], high[j]) + 1e-8), axis=1)
        return np.all(np.linalg.norm(endpoints[shared] - vertices[0], axis=1) <= seam_radius + 1e-8)

    # Adjacent edges can share their endpoint. Retracing an edge overlaps it.
    following = np.roll(segments, -1, axis=0)
    retraced = np.flatnonzero((abs(cross(segments, following)) <= 1e-8)
                            & (np.sum(segments * following, axis=1) < 0))
    if any(not seam_contact(min(i, (i + 1) % len(vertices)), max(i, (i + 1) % len(vertices)))
           for i in retraced):
        return False

    crossings = 0
    for i, edge in enumerate(segments[:-2]):
        candidates = np.arange(i + 2, len(vertices) - (i == 0))
        overlaps = np.all((low[candidates] <= high[i] + 1e-8)
                          & (high[candidates] >= low[i] - 1e-8), axis=1)
        j = candidates[overlaps]
        a, b = cross(edge, starts[j] - starts[i]), cross(edge, ends[j] - starts[i])
        c, d = cross(segments[j], starts[i] - starts[j]), cross(segments[j], ends[i] - starts[j])
        for crossed in j[~(same_side(a, b) | same_side(c, d))]:
            if not seam_contact(i, crossed):
                return False
            if not has_closing_edge or crossed != len(vertices) - 1:
                crossings += 1
                if crossings > 1:
                    return False
    return True


def remove_path(stroke, *, fill=True):
    """Return a solid Remove footprint in source coordinates."""
    points = np.asarray(stroke["points"], dtype=np.float64)
    radius = float(stroke["radius"])
    if (points.ndim != 2 or points.shape[1] not in (2, 3) or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Draw a valid brush stroke")
    points = points[:, :2]
    path = QPainterPath()
    if not np.any(points != points[0]):
        path.addEllipse(QPointF(*points[0]), radius, radius)
        return path

    # Anchor at the first point so tiles and the canvas resolve the same loop.
    origin = points[0]
    relative = points - origin
    center = QPainterPath(QPointF())
    for x, y in relative[1:]:
        center.lineTo(x, y)
    smart = fill and not stroke.get("erase") and len(points) >= 3
    decided = "closed_loop" in stroke
    explicit_fill = smart and decided and stroke["closed_loop"]
    if explicit_fill and np.linalg.norm(relative[-1]) <= 2 * radius:
        center.closeSubpath()
    smart = smart and not decided
    if smart:
        gap = np.linalg.norm(relative[-1])
        diagonal = np.linalg.norm(np.ptp(relative, axis=0))
        # A narrow brush at Fit can still miss by several source pixels.
        # Limit closure to a small part of the gesture at any brush size.
        tolerance = max(min(max(3, 2 * radius + 1), 12), .035 * diagonal)
        if gap <= min(tolerance, .22 * diagonal):
            center.closeSubpath()

    stroker = QPainterPathStroker()
    stroker.setWidth(2 * radius)
    stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
    stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    outline = stroker.createStroke(center)
    if explicit_fill:
        # A very narrow brush can qualify through the screen-space release
        # target even when its endpoint dabs do not touch. Bridge the fill
        # without painting an extra stroke outside the polygon.
        center.closeSubpath()
        return outline.united(center).translated(*origin)
    if smart:
        # A stroked path's interior contours are the bounded regions. Give
        # every contour the same winding so they stay filled, including when
        # a single gesture makes more than one loop.
        contours = outline.simplified().toSubpathPolygons()
        if len(contours) > 1:
            outline = QPainterPath()
            outline.setFillRule(Qt.FillRule.WindingFill)
            for contour in contours:
                vertices = np.array([(point.x(), point.y()) for point in contour])
                area = np.dot(vertices[:, 0], np.roll(vertices[:, 1], -1))
                area -= np.dot(vertices[:, 1], np.roll(vertices[:, 0], -1))
                if area < 0:
                    contour = QPolygonF(list(reversed(contour)))
                outline.addPolygon(contour)
                outline.closeSubpath()
    return outline.translated(QPointF(*origin))


def _remove_patch(shape, stroke, *, fill):
    path = remove_path(stroke, fill=fill)
    rect = path.boundingRect()
    h, w = shape
    x0, x1 = max(0, floor(rect.left())), min(w, ceil(rect.right()) + 1)
    y0, y1 = max(0, floor(rect.top())), min(h, ceil(rect.bottom()) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    raster = QImage(x1 - x0, y1 - y0, QImage.Format.Format_RGB32)
    raster.fill(Qt.GlobalColor.black)
    with QPainter(raster) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(Qt.GlobalColor.white)
        painter.translate(.5 - x0, .5 - y0)
        painter.drawPath(path)
    pixels = np.frombuffer(raster.constBits(), dtype=np.uint32).reshape(y1 - y0, x1 - x0)
    # Keep a fully treated pixel on a one-pixel dab even between pixel centers.
    # Preserve fractional coverage on its neighboring pixels.
    peak = min(1., .98 * pi * float(stroke["radius"])**2)
    weight = np.minimum((pixels & 255).astype(np.float32) / (255 * peak), 1)
    if float(stroke["radius"]) <= .5:
        points = np.asarray(stroke["points"])[:, :2]
        if not np.any(points != points[0]):
            x, y = (floor(value + .5) for value in points[0])
            if x0 <= x < x1 and y0 <= y < y1:
                weight[y - y0, x - x0] = 1
    return np.s_[y0:y1, x0:x1], weight


def remove_coverage(shape, strokes, *, fill_last=True, explicit_closure=False):
    """Rasterize ordered Remove gestures in crop-local pixel coordinates."""
    coverage = np.zeros(shape, np.float32)
    for index, stroke in enumerate(strokes):
        if explicit_closure and "closed_loop" not in stroke:
            stroke = {**stroke, "closed_loop": False}
        erase = stroke.get("erase", False)
        if not erase and not stroke.get("strength", 100):
            continue
        patch = _remove_patch(shape, stroke, fill=fill_last or index < len(strokes) - 1)
        if patch is None:
            continue
        region, weight = patch
        current = coverage[region]
        if erase:
            np.subtract(current, weight, out=current)
            np.maximum(current, 0, out=current)
        else:
            np.maximum(current, weight, out=current)
    return coverage


def _apply(alpha, edit):
    if edit["kind"] == "refine":
        from .refine import apply

        apply(alpha, edit)
        return
    patch = _patch(alpha.shape, edit)
    if patch is None:
        return
    region, weight = patch
    current = alpha[region]
    if edit["operation"] == "add":
        current += (1 - current) * weight
    elif edit["operation"] == "subtract":
        current -= current * weight
    else:
        raise ValueError("Choose Add or Subtract")


def apply_mask(alpha: np.ndarray, edit: dict) -> np.ndarray:
    """Apply a brush or lasso without mutating the incoming fractional field."""
    edited = np.array(alpha, dtype=np.result_type(alpha, np.float32), copy=True)
    if edit.get("visible", True):
        _apply(edited, edit)
    return edited


class RenderMasks:
    """Evaluate source edits against the fields used by this render."""

    def __init__(self, edits, native_directory=None):
        self.edits = {mask: [] for mask in MASKS}
        for edit in edits:
            if edit.get("visible", True):
                self.edits[edit["mask"]].append(edit)
        self.proxies = {}
        self.pool = self.recording = None
        self.native_directory = native_directory
        self.native_masks = {}
        self.floor_coverage = None
        self.shadow_coverage = None
        self.cleanup_change = None
        self.differences = None
        self.subject_edited = bool(self.edits["subject"])

    @staticmethod
    def _proxy_shape(shape):
        scale = min(1, 1600 / max(shape))
        return tuple(max(1, round(extent * scale)) for extent in shape)

    def _proxy(self, field):
        return resize(field, self._proxy_shape(field.shape), cv.INTER_AREA)

    def _record(self, name, base, *, visible_background=None):
        current = base
        delta = None
        if self.edits[name]:
            current = base.copy()
            for edit in self.edits[name]:
                _apply(current, edit)
            delta = current - base
            changes = np.abs(delta)
            if visible_background is not None:
                changes *= visible_background
            changes = self._proxy(changes)
            self.differences = changes if self.differences is None else np.maximum(self.differences, changes)
        if name != "subject":
            visible = current if visible_background is None else current * visible_background
            self.proxies[name] = np.rint(self._proxy(visible).clip(0, 1) * 65535).astype("uint16")
            if self.native_directory is not None:
                self.native_directory.mkdir(parents=True, exist_ok=True)
                path = self.native_directory / f"mask-{name}.tif"
                coverage = tifffile.memmap(
                    path, shape=visible.shape, dtype="uint16", photometric="minisblack",
                    metadata=None,
                )
                for row in range(0, visible.shape[0], 256):
                    rows = slice(row, row + 256)
                    coverage[rows] = np.rint(visible[rows].clip(0, 1) * 65535)
                coverage.flush()
                del coverage
                self.native_masks[name] = str(path)
        return current, delta

    def subject(self, alpha):
        return self._record("subject", alpha)[0]

    def surfaces(self, alpha, paper, floor, shadow):
        """Record the masks and return corrected fields for estimating the plate."""
        # Unedited inspection masks do not affect estimation. Write them while
        # fitting the paper, and join before publishing any review artifacts.
        if self.pool is not None and not any(self.edits.values()):
            self.recording = self.pool.submit(self._surfaces, alpha, paper, floor, shadow)
            return floor, shadow
        return self._surfaces(alpha, paper, floor, shadow)

    def _surfaces(self, alpha, paper, floor, shadow):
        native_shape = alpha.shape
        proxy_shape = self._proxy_shape(native_shape)
        proxy_background = 1 - self._proxy(alpha)
        background = None
        floor_proxy = floor
        shadow_proxy = shadow
        for name in ("floor", "shadow", "backdrop", "transition", "exterior"):
            edited = bool(self.edits[name])
            native = edited or self.native_directory is not None
            shape = native_shape if native else proxy_shape
            visible = None
            if name == "shadow":
                base = resize(shadow, shape)
            else:
                if native and background is None:
                    background = 1 - alpha
                visible = background if native else proxy_background
                base = (np.ones(shape, np.float32) if name == "backdrop" else
                        resize(paper.astype("f"), shape, cv.INTER_NEAREST))
                if name == "exterior":
                    np.subtract(1, base, out=base)
                elif name == "floor":
                    base *= resize(floor, shape)
                elif name == "transition":
                    height = resize(
                        self.floor_coverage if self.floor_coverage is not None else floor,
                        shape,
                    )
                    base *= 4 * height * (1 - height)
            current, delta = self._record(name, base, visible_background=visible)
            if delta is None:
                continue
            if name == "floor":
                # The classification field extends beyond the paper mask used
                # for inspection. Carry only the authored change into that field.
                self.floor_coverage = np.clip(resize(floor, shape) + delta, 0, 1)
                floor_proxy = resize(self.floor_coverage, floor.shape, cv.INTER_AREA)
            elif name == "shadow":
                self.shadow_coverage = current
                shadow_proxy = resize(current, shadow.shape, cv.INTER_AREA)
            elif self.cleanup_change is None:
                self.cleanup_change = delta
            else:
                self.cleanup_change += delta
        if self.differences is not None:
            self.proxies["changes"] = np.rint(self.differences.clip(0, 1) * 65535).astype("uint16")
        return floor_proxy, shadow_proxy


def lasso_coverage(shape, points, *, antialias=True, feather=0, shift=0, version=2):
    """Rasterize a new subject correction in its source-pixel crop."""
    points = np.asarray(points, dtype=np.float64)[:, :2]
    # Resolve the entire gesture before clipping to this work tile. Anchor the
    # path to its first point so every tile uses the same intersection geometry.
    origin = points[0]
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.WindingFill)
    path.moveTo(0, 0)
    for x, y in points[1:] - origin:
        path.lineTo(x, y)
    path.closeSubpath()
    contours = path.simplified().toSubpathPolygons()
    if not contours:
        return np.zeros(shape, np.float32)
    # Filling only the largest closed outline removes any nested loops.
    def area(contour):
        return cv.contourArea(np.array([(p.x(), p.y()) for p in contour], np.float32))

    outline = max(contours, key=area)
    height, width = shape
    raster = QImage(width, height, QImage.Format.Format_RGB32)
    raster.fill(Qt.GlobalColor.black)
    painter = QPainter(raster)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(Qt.GlobalColor.white)
    # Align integer source positions to the centers of the raster's pixels.
    polygon = outline.translated(QPointF(*(origin + .5)))
    painter.drawPolygon(polygon)
    painter.end()
    pixels = np.frombuffer(raster.constBits(), dtype=np.uint32).reshape(shape)
    intensity = pixels & 255
    if version >= 2 and shift > 0 and intensity.max() < (128 if antialias else 127):
        # No interior seeds. Expand the actual outline, including round corners,
        # before measuring the feather. A distance map of empty pixels is undefined.
        curve = QPainterPath()
        curve.addPolygon(polygon)
        curve.closeSubpath()
        stroker = QPainterPathStroker()
        stroker.setWidth(2 * shift)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        raster.fill(Qt.GlobalColor.black)
        painter = QPainter(raster)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillPath(curve.united(stroker.createStroke(curve)), Qt.GlobalColor.white)
        painter.end()
        intensity = np.frombuffer(raster.constBits(), dtype=np.uint32).reshape(shape) & 255
        shift = 0
    # Keep pixel centers on the outline selected in hard-edge mode.
    coverage = intensity.astype(np.float32) / 255 if antialias else (intensity >= 127).astype(np.float32)
    if not (feather or shift) or not coverage.any():
        return coverage
    # Use the native grid for distance and keep the subpixel coverage close
    # to the boundary. Work tiles already provide the surrounding support.
    inside = (coverage >= .5).astype(np.uint8)
    interior = cv.distanceTransform(inside, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    exterior = cv.distanceTransform(1 - inside, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    signed = interior - exterior + np.where(inside, -.5, .5)
    fractional = (coverage > 0) & (coverage < 1)
    signed[fractional] = coverage[fractional] - .5
    signed += shift
    if feather:
        return np.clip(signed / feather, 0, 1)
    return np.clip(signed + .5, 0, 1) if antialias else (signed > 0).astype(np.float32)
