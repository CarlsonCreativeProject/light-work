"""Prepare at most one upcoming native mask in the isolated render process."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
from studio_backdrop import color, image_io

from . import studio_select

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="next-selection")
_pending = None


def _key(job):
    return tuple(job.get(k) for k in ("session_id", "photo_id", "revision", "input", "sha256"))


def _prepare(job):
    from .worker import validated_source
    source, (height, width, _), _ = validated_source(job)
    # Allow for the current native render plus the next proxy and its working arrays.
    if psutil.virtual_memory().available < 3 * 1024**3 + 180 * height * width:
        return None
    photo = image_io.read(source)
    from .analysis import selection_source, selection_thumbnail
    thumbnail, profile = selection_source(photo.rgb), photo.icc
    linear, rgb = color.render_inputs(photo.rgb, photo.icc)
    del photo
    provider = studio_select.identity()
    metrics = {"warnings": []}
    alpha = studio_select.infer(rgb, provider, metrics)
    if metrics["studio_select"].get("incomplete"):
        return None
    metrics["studio_select"]["prepared_ahead"] = True
    # Retain the two decoded buffers only until this verified job starts.
    preview = selection_thumbnail(thumbnail, alpha, profile, with_outline=True)
    return provider, alpha, metrics, preview, [linear, rgb]


def start(job):
    global _pending
    if (job is None or job.get("foreground_mask") or job.get("revision") != 1
            or not job.get("sha256") or not Path(job["input"]).is_absolute()):
        return
    if _pending is not None:
        key, future = _pending
        if key == _key(job) or not future.done():
            return
    _pending = _key(job), _pool.submit(_prepare, job)
    return _pending[1]


def take(job, provider, shape):
    """Called after normal rendition verification. Only the normal render writes a cache."""
    global _pending
    if _pending is None or _pending[0] != _key(job):
        return None
    _, future = _pending
    _pending = None
    try:
        result = future.result()
    except Exception:
        # Speculative work is optional. Retry normally to surface authoritative errors.
        return None
    if result and result[0] == provider and result[1].shape == shape:
        return result[1:3]
    return None

def decoded(job, shape):
    """Transfer ownership after the normal worker has rechecked the rendition SHA."""
    if _pending is None or _pending[0] != _key(job):
        return None
    try:
        prepared = _pending[1].result()
    except Exception:
        return None
    if prepared and prepared[4] and prepared[4][0].shape == shape:
        buffers = tuple(prepared[4])
        prepared[4].clear()
        return buffers
    return None
