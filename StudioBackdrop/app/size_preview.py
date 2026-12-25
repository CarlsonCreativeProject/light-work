"""Coalesce export size previews and publish only the current request."""

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot

from . import formats


@dataclass(frozen=True)
class SizeResult:
    generation: int
    revision: int
    bytes: int | None = None
    estimated: bool = False
    reason: str | None = None

    @property
    def label(self) -> str:
        if self.bytes is None:
            return self.reason or "Size unavailable"
        prefix = "Estimated " if self.estimated else ""
        if self.bytes >= 1024 ** 2:
            return f"{prefix}{self.bytes / 1024 ** 2:.1f} MiB"
        if self.bytes >= 1024:
            return f"{prefix}{self.bytes / 1024:.1f} KiB"
        return f"{prefix}{self.bytes} bytes"


@dataclass(frozen=True)
class _Request:
    generation: int
    master: Path | None
    revision: int
    settings: dict
    dragging: bool
    photos: tuple | None = None
    cancelled: Event = field(default_factory=Event)

    def result(self, *, size=None, reason=None):
        return SizeResult(self.generation, self.revision, size, self.dragging and size is not None, reason)

    @property
    def proxy_key(self):
        encoding = {key: value for key, value in self.settings.items() if key != "quality"}
        return self.master, self.revision, encoding


class _WorkerSignals(QObject):
    finished = Signal(object, object, object)


class _Measure(QRunnable):
    def __init__(self, request, scratch, cache):
        super().__init__()
        self.request = request
        self.scratch = scratch
        self.cache = cache
        self.signals = _WorkerSignals()

    def _batch(self):
        request = self.request
        settings = formats.normalize(request.settings)
        if not request.photos:
            return request.result(reason="Full-resolution image unavailable.")
        total = 0
        estimated = request.dragging
        if request.dragging and settings["codec"] == "jpeg":
            # One set of encoded samples covers the entire slider.
            settings.pop("quality")
        for master, revision, name, capture in request.photos:
            if request.cancelled.is_set():
                return None
            if master is None or not master.is_file():
                return request.result(reason="Full-resolution image unavailable.")
            capture = capture if capture and capture.is_file() else master
            key = (master, revision, master.stat().st_mtime_ns, capture, capture.stat().st_mtime_ns,
                   tuple(settings.items()), request.dragging)
            if key not in self.cache:
                self.cache[key] = formats.preview_sizes(
                    master, {**settings, "capture_source": capture}, dragging=request.dragging)
                if len(self.cache) > 512:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            sizes, sampled = self.cache[key]
            estimated |= sampled
            total += _proxy_result(request, sizes).bytes if len(sizes) > 1 else sizes[0][1]
        return SizeResult(request.generation, request.revision, round(total / len(request.photos)), estimated)

    def run(self):
        request = self.request
        sizes = None
        try:
            if request.photos is not None:
                result = self._batch()
            elif request.master is None or not request.master.is_file():
                result = request.result(reason="Full-resolution image unavailable.")
            elif request.dragging:
                sizes = formats.jpeg_proxy_sizes(request.master, request.settings)
                result = None
            else:
                self.scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
                with TemporaryDirectory(dir=self.scratch, prefix="jpeg-size-") as folder:
                    encoded = formats.encode(request.master, request.settings, Path(folder))
                    size = encoded.stat().st_size
                result = request.result(size=size)
        except Exception as exc:
            label = "Size" if request.photos is not None else "JPEG size"
            result = request.result(reason=f"{label} unavailable. {exc}")
        self.signals.finished.emit(request, result, sizes)


def _proxy_result(request, sizes):
    quality = formats.normalize(request.settings)["quality"]
    for (low, low_size), (high, high_size) in zip(sizes, sizes[1:]):
        if quality <= high:
            fraction = (quality - low) / (high - low)
            return request.result(size=round(low_size + fraction * (high_size - low_size)))


class SizePreview(QObject):
    """Use on the owning Qt thread. Each request supersedes the previous one."""

    ready = Signal(object)

    def __init__(self, scratch: Path, parent=None, *, debounce_ms: int = 180):
        super().__init__(parent)
        self._scratch = Path(scratch)
        self._debounce_ms = debounce_ms
        self._generation = 0
        self._pending: _Request | None = None
        self._proxy = None
        self._running = False
        self._active = None
        self._cache = OrderedDict()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._start)

    def request(self, master: Path | None, revision: int, settings: dict, *, dragging=False) -> int:
        return self._queue(master, revision, settings, dragging, None)

    def request_batch(self, photos, settings, *, dragging=False) -> int:
        """Each photo supplies its master, reviewed revision, display name and capture path."""
        photos = tuple((Path(master) if master else None, revision, name, Path(capture) if capture else None)
                       for master, revision, name, capture in photos)
        return self._queue(None, photos[0][1] if photos else 0, settings, dragging, photos)

    def _queue(self, master, revision, settings, dragging, photos):
        self._generation += 1
        previous = self._pending
        self._pending = _Request(self._generation, master, revision, dict(settings), dragging, photos)
        if self._active and not self._same_drag(self._active, self._pending):
            self._active.cancelled.set()
        if photos is not None and settings.get("codec", "tiff") == "tiff" and settings.get("compression", "none") == "none":
            self._timer.start(0)
        elif not dragging:
            self._timer.start(min(60, self._debounce_ms) if photos is not None else self._debounce_ms)
        elif not self._timer.isActive() or previous is None or not previous.dragging:
            self._timer.start(min(35, self._debounce_ms))
        return self._generation

    @staticmethod
    def _same_drag(active, pending):
        return (active.dragging and pending.dragging and active.photos == pending.photos
                and active.proxy_key == pending.proxy_key)

    def cancel(self):
        if self._active:
            self._active.cancelled.set()
        self._generation += 1
        self._pending = None
        self._proxy = None
        self._timer.stop()

    @Slot()
    def _start(self):
        if self._running or self._pending is None or self._timer.isActive():
            return
        request = self._pending
        self._pending = None
        if request.photos is None and request.settings.get("codec", "tiff") != "jpeg":
            self.ready.emit(request.result(reason="Size preview is available for JPEG."))
            return
        if (
            request.dragging and self._proxy and request.proxy_key == self._proxy[0]
            and request.master is not None and request.master.is_file()
        ):
            try:
                result = _proxy_result(request, self._proxy[1])
            except ValueError as exc:
                result = request.result(reason=f"JPEG size unavailable. {exc}")
            self.ready.emit(result)
            return
        self._running = True
        self._active = request
        worker = _Measure(request, self._scratch, self._cache)
        worker.signals.finished.connect(self._finish, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(worker)

    @Slot(object, object, object)
    def _finish(self, request, result, sizes):
        self._running = False
        self._active = None
        if sizes and request.generation == self._generation:
            self._proxy = (request.proxy_key, sizes)
            self.ready.emit(_proxy_result(request, sizes))
        elif sizes and self._pending and self._pending.dragging and request.proxy_key == self._pending.proxy_key:
            self._proxy = (request.proxy_key, sizes)
            self._timer.stop()
        elif result and request.generation == self._generation:
            self.ready.emit(result)
        elif self._pending and self._same_drag(request, self._pending):
            self._timer.stop()
        self._start()
