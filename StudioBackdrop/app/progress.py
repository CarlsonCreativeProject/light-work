"""Track render milestones and measure time with at least one active worker."""

from dataclasses import dataclass
from math import ceil

_STAGES = (
    ("decode", "Reading rendition"),
    ("matte", "Detecting subject"),
    ("boundary", "Inspecting edges"),
    ("repair", "Cleaning backdrop"),
    ("grain", "Matching texture"),
    ("composite", "Compositing"),
    ("write_verify", "Verifying TIFF"),
    ("diagnostics", "Preparing review"),
)
_LABELS = dict(_STAGES)
_MILESTONES = {stage: index for index, (stage, _) in enumerate(_STAGES)}
_FINAL_STAGE = "Finalizing result"
STEPS = len(_STAGES) + 1


@dataclass
class RenderProgress:
    started_at: float
    label: str = "Reading rendition"
    step: int = 0
    explicit_stages: bool = False
    measured_at: float | None = None

    @property
    def fraction(self):
        return self.step / STEPS if self.step else None

    def stage(self, name, seconds, *, timestamp=None):
        if name not in _MILESTONES:
            return
        if seconds is None:
            self.explicit_stages = True
            self.label = _LABELS[name]
            return
        step = _MILESTONES[name] + 1
        if step > self.step:
            self.measured_at = timestamp
        self.step = max(step, self.step)
        if self.explicit_stages:
            if name == "write_verify":
                self.label = _FINAL_STAGE
        else:
            self.label = _STAGES[step][1] if step < len(_STAGES) else _FINAL_STAGE


class ProcessingProgress:
    def __init__(self):
        self.running = {}
        self._interval_start = None
        self._total = 0.0

    def start(self, key, timestamp, label="Reading rendition"):
        if not self.running:
            self._interval_start = timestamp
        self.running[key] = RenderProgress(timestamp, label)

    def finish(self, key, timestamp):
        if self.running.pop(key, None) is not None and not self.running:
            self._total += max(0.0, timestamp - self._interval_start)
            self._interval_start = None

    def elapsed(self, now):
        if self._interval_start is None:
            return self._total
        return self._total + max(0.0, now - self._interval_start)


class IntakeEstimate:
    """Estimate initial batch throughput across overlapping workers."""

    def __init__(self, photos=()):
        self.pending = set(photos)
        self._work = ProcessingProgress()
        self._completed = 0
        self._sample = 0.0
        self._received = set()
        self._last_text = ""

    def start(self, key, timestamp):
        if key[1] == 1 and key[0] in self.pending:
            self._work.start(key, timestamp)

    def finish(self, key, timestamp):
        self._work.finish(key, timestamp)

    def receive(self, photo_id):
        self._received.add(photo_id)

    def settle(self, photo_id, timestamp, *, completed):
        self.pending.remove(photo_id)
        if completed:
            self._completed += 1
            self._sample = self._work.elapsed(timestamp)

    def text(self, now, running):
        if not self.pending.intersection(self._received):
            return ""
        if self._sample > 0:
            elapsed_since_sample = self._work.elapsed(now) - self._sample
            seconds = len(self.pending) * self._sample / self._completed - elapsed_since_sample
        else:
            active = {key: render for key, render in running.items() if key in self._work.running}
            measured = {
                key: (render.measured_at - render.started_at) * STEPS / render.step
                for key, render in active.items()
                if render.measured_at is not None and render.step > _MILESTONES["boundary"]
            }
            if measured:
                average = sum(measured.values()) / len(measured)
                current_wave = max(
                    measured.get(key, average) - (now - render.started_at)
                    for key, render in active.items()
                )
                queued = len(self.pending) - len(active)
                seconds = max(0.0, current_wave) + queued * average / len(active)
            elif not active:
                # Finish reaches the window just before the corresponding state update.
                return self._last_text
            else:
                return ""
        # A short first reading can jump up when the expensive stages report in.
        if not self._last_text and seconds <= 5:
            return ""
        if seconds >= 60:
            self._last_text = f"About {ceil(seconds / 60)} min left"
        else:
            self._last_text = f"About {max(5, ceil(seconds / 5) * 5)} s left"
        return self._last_text


class ExportProgress:
    """Count published files and accepted imports across overlapping deliveries."""

    def __init__(self, keys, now):
        self.pending = set(keys)
        self.published = set()
        self.confirmed = set()
        self.failed = set()
        self.started = now
        self.sample = 0.0

    def update(self, active, published, receipts, now):
        self.published.update(self.pending.intersection(published))
        settled = self.pending.difference(active)
        self.pending.difference_update(settled)
        accepted = settled.intersection(receipts)
        self.confirmed.update(accepted)
        self.failed.update(settled.difference(accepted))
        if accepted:
            self.sample = now - self.started

    @property
    def total(self):
        return len(self.pending) + len(self.confirmed) + len(self.failed)

    @property
    def steps(self):
        return len(self.published) + len(self.confirmed)

    def text(self, now):
        if not self.pending or not self.sample:
            return ""
        # Count the wall time once, even when writing and imports overlap.
        seconds = (len(self.pending) * self.sample / len(self.confirmed)
                   - (now - self.started - self.sample))
        if seconds <= 0:
            return ""
        if seconds >= 60:
            return f"About {ceil(seconds / 60)} min left"
        return f"About {ceil(seconds / 5) * 5} s left"


def duration_text(seconds):
    if seconds < 1:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(int(seconds), 60)
    if not minutes:
        return f"{seconds} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"
