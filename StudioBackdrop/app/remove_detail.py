"""Restore native-scale luminance detail after 512px inference."""
import cv2 as cv
import numpy as np


def _repeat(high, component, interior, distance, *, agreement=.42):
    """Only transfer a repeat if its phase agrees along the painted perimeter."""
    x, y, w, h = cv.boundingRect(component.astype(np.uint8))
    rows, cols = component.shape
    pad = 12
    if min(x, y, rows-y-h, cols-x-w) < pad or component.size > 900000:
        return None
    box = np.s_[y-pad:y+h+pad, x-pad:x+w+pad]
    rim = (interior & (distance <= pad))[box]
    if rim.sum() < 80:
        return None
    inside = component[box]
    footprint = inside | rim
    overlap = cv.matchTemplate((~interior).astype('f'), footprint.astype('f'), cv.TM_CCORR)
    score = cv.matchTemplate(high, high[box], cv.TM_CCORR_NORMED, mask=rim.astype('B'))
    score[(overlap > .5) | ~np.isfinite(score)] = -1
    sy, sx = np.unravel_index(score.argmax(), score.shape)
    source = np.s_[sy:sy+rim.shape[0], sx:sx+rim.shape[1]]
    if score[sy, sx] < agreement or not interior[source][footprint].all():
        return None
    return high[source][inside]


def classical_texture(rgb, component, donors, distance):
    """Carry photographed texture over a smooth reconstruction of local tone."""
    if not 80 <= component.sum() <= 24000 or component.size > 750000 or donors.mean() <= .15:
        return None
    interior = cv.erode(donors.view(np.uint8), np.ones((11, 11), np.uint8)) != 0
    rim = interior & (distance <= 30)
    if rim.sum() < 240:
        return None
    source = rgb.astype(np.float32)
    gray = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    high = gray - cv.GaussianBlur(gray, (0, 0), 2.)
    rms = np.median(abs(high[rim]))
    if rms < 530:
        return None
    # Borrow a phase-matched repeat where available. Otherwise require a
    # complete nearby donor and limit it to the measured detail amplitude.
    texture = _repeat(high, component, interior, distance, agreement=.18)
    if texture is None:
        x, y, w, h = cv.boundingRect(component.view(np.uint8))
        mask = component[y:y+h, x:x+w]
        support = cv.matchTemplate((~interior).astype(np.float32), mask.astype(np.float32), cv.TM_CCORR)
        yy, xx = np.indices(support.shape, dtype=np.float32)
        cost = (yy - y)**2 + (xx - x)**2
        cost[support > .5] = np.inf
        sy, sx = np.unravel_index(cost.argmin(), cost.shape)
        if not np.isfinite(cost[sy, sx]) or not interior[sy:sy+h, sx:sx+w][mask].all():
            return None
        texture = high[sy:sy+h, sx:sx+w][mask]
        observed = np.median(abs(texture))
        if not .45 * rms < observed < 2.25 * rms:
            return None
    weight = donors.astype(np.float32)
    support = cv.GaussianBlur(weight, (0, 0), 3.)
    tone = cv.GaussianBlur(source * weight[..., None], (0, 0), 3.)
    tone /= np.maximum(support, .01)[..., None]
    unknown = ((support < .6) | ~donors).astype(np.uint8)
    fixed = np.column_stack([cv.inpaint(plane, unknown, 4, cv.INPAINT_NS)[component]
                             for plane in cv.split(tone)])
    return fixed + texture.clip(-3.8 * rms, 3.8 * rms)[:, None]


def finish(rgb, prediction, component, donors, distance):
    values = prediction[component]
    interior = cv.erode(donors.astype('B'), np.ones((7, 7), 'B')).astype(bool)
    rim = interior & (distance <= 28)
    if rim.sum() < 80:
        return values
    def residual(image):
        gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype('f')
        return gray - cv.GaussianBlur(gray, (7, 7), 1.4)
    high = residual(rgb)
    texture = high[rim]
    if np.median(abs(texture)) < 500:
        return values
    target = float(texture.std())
    current = residual(prediction)[component]
    repeat = _repeat(high, component, interior, distance)
    if repeat is not None:
        delta = .9 * (repeat - current)
    else:
        gain = np.clip(target / max(1, float(current.std())) - 1, 0, 1.4)
        delta = gain * current.clip(-2 * target, 2 * target)
    return values + delta[:, None]


def restore_multiscale(rgb, prediction, values, component, donors, distance):
    """Restore missing local contrast when many clean samples agree."""
    if component.size > 900_000 or component.sum() < 128:
        return values
    inside = cv.erode(component.astype('B'), np.ones((7, 7), 'B')).astype(bool)
    outside = cv.erode(donors.astype('B'), np.ones((15, 15), 'B')).astype(bool)
    ring = outside & (distance <= 35)
    if ring.sum() < 300 or inside.sum() < 100:
        return values

    def layers(image):
        gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype('f')
        fine = cv.GaussianBlur(gray, (0, 0), 1.4)
        mid = cv.GaussianBlur(fine, (0, 0), 3.9)
        return gray-fine, fine-mid

    source_fine, source_mid = layers(rgb)
    fine_strength = np.median(abs(source_fine[ring]))
    mid_strength = np.median(abs(source_mid[ring]))
    if not 380 < fine_strength or mid_strength < max(950, fine_strength * 1.45):
        return values
    # Prevent edge enhancement from sharpening a sparse boundary or
    # undoing a phase-matched replacement.
    quarters = [ring[:ring.shape[0]//2], ring[ring.shape[0]//2:]]
    if any(int(q.sum()) < 80 for q in quarters):
        return values
    result_fine, result_mid = layers(prediction)
    depth = cv.distanceTransform(component.astype('B'), cv.DIST_L2, 5)[component]
    ramp = np.clip((depth-3) / 8, 0, 1)
    gain = np.clip(mid_strength / max(1, np.median(abs(result_mid[inside]))) - 1, 0, .52)
    adjustment = gain * result_mid[component].clip(-3*mid_strength, 3*mid_strength)
    current = np.median(abs(result_fine[inside]))
    if current < .53 * fine_strength:
        adjustment += .27 * result_fine[component].clip(-2*fine_strength, 2*fine_strength)
    return values + (ramp * adjustment)[:, None]


def balance_grain(rgb, repaired, component, clean, distance, weight):
    """Match two fine-frequency bands to clean samples on a smooth surface."""
    x, y, width, height = cv.boundingRect(component.astype('B'))
    if width * height > 640_000 or min(width, height) < 20:
        return
    pad = 22
    box = np.s_[max(0, y-pad):y+height+pad, max(0, x-pad):x+width+pad]
    inside = component[box]
    interior = cv.erode(inside.astype('B'), np.ones((9, 9), 'B')).astype(bool)
    available = cv.erode(clean[box].astype('B'), np.ones((9, 9), 'B')).astype(bool)
    rim = available & (distance[box] <= 17)
    if rim.sum() < 200 or interior.sum() < 80:
        return
    current = repaired[box].astype('f')
    original = rgb[box].astype('f')

    def bands(image):
        light = cv.GaussianBlur(image, (0, 0), .76)
        broad = cv.GaussianBlur(light, (0, 0), 1.4)
        return image - light, light - broad

    delta = np.zeros((int(interior.sum()), 3), 'f')
    for nearby, fill in zip(bands(original), bands(current)):
        donors = nearby[rim]
        values = fill[interior]
        scale = np.median(abs(donors), axis=0)
        observed = np.median(abs(values), axis=0)
        if np.max(scale) > 475:
            return
        gain = np.clip(scale / np.maximum(30, observed) - 1, 0, .32)
        # Common gain keeps photographed color relationships in the grain.
        delta += np.median(gain) * values.clip(-4 * scale, 4 * scale)
    depth = cv.distanceTransform(inside.astype('B'), cv.DIST_L2, 5)
    ramp = np.clip((depth[interior] - 4) / 6, 0, 1) * weight[box][interior]
    repaired[box][interior] = np.rint(current[interior] + delta * ramp[:, None]).clip(0, 65535).astype('H')
