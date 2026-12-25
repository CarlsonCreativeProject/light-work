"""Pending brush work, indexed by its exact image and tool context."""

from dataclasses import dataclass, replace
from math import ceil, floor

import numpy as np

from .adaptive_smooth import radial_coverage
from .masks import exclude_erased, remove_coverage
from .repairs import ERASER, eraser_coverage


EDIT_KINDS = {
    "soften_mask": "soften_mask",
    "smooth_mask": "smooth_mask", "refine_mask": "refine_mask",
    "smooth": "smooth_background", "remove": "remove_background", "eraser": "eraser",
}
RADIAL_BRUSHES = {"soften_mask", "smooth_mask", "smooth", ERASER}
WEIGHTED_SUBTRACT_BRUSHES = RADIAL_BRUSHES - {ERASER}
SMOOTH_SELECTION_SOFTNESS = 50


@dataclass(frozen=True)
class DraftKey:
    photo: tuple[str, str]
    revision: int
    mode: str
    tool: str


@dataclass(frozen=True)
class Stroke:
    points: tuple[tuple[float, float], ...]
    radius: float
    strength: int
    softness: int
    shift_edge: float
    erase: bool = False
    closed_loop: bool | None = None
    feather: float | None = None
    flow: int = 100

    def record(self, *, radial_falloff=False, weighted_subtract=False, blend_overlap=False):
        record = {
            "points": [list(point) for point in self.points],
            "radius": self.radius, "strength": self.strength,
            "softness": self.softness, "shift_edge": self.shift_edge,
        }
        if self.erase:
            record["erase"] = True
            if weighted_subtract:
                record["weighted_subtract"] = True
        if self.closed_loop is not None:
            record["closed_loop"] = self.closed_loop
        if self.feather is not None:
            record["feather"] = self.feather
        if self.flow != 100:
            record["flow"] = self.flow
        if radial_falloff:
            record["radial_falloff"] = True
        if blend_overlap and not self.erase:
            record["blend_overlap"] = True
        return record

    def bounds(self):
        x, y = zip(*self.points)
        margin = self.radius + 2
        return (floor(min(x) - margin), floor(min(y) - margin),
                ceil(max(x) + margin) + 1, ceil(max(y) + margin) + 1)


def _remove_region(region, strokes, *, fill_last=True):
    origin = (region[1].start, region[0].start)
    records = [dict(stroke, points=np.asarray(stroke["points"]) - origin) for stroke in strokes]
    return remove_coverage(tuple(axis.stop - axis.start for axis in region), records, fill_last=fill_last)


def _painted_patches(strokes, clip=None, *, smart_remove=False, blend_overlap=True):
    """Yield surviving source coverage in each paint stroke's affected region."""
    erasers = [(index, stroke.record(weighted_subtract=not smart_remove))
               for index, stroke in enumerate(strokes) if stroke.erase]
    for index, stroke in enumerate(strokes):
        if stroke.erase or not stroke.strength:
            continue
        x0, y0, x1, y1 = stroke.bounds()
        if clip is not None:
            x0, y0, x1, y1 = (max(x0, clip[0]), max(y0, clip[1]),
                              min(x1, clip[2]), min(y1, clip[3]))
        if x0 >= x1 or y0 >= y1:
            continue
        region = np.s_[y0:y1, x0:x1]
        later = [record for order, record in erasers if order > index]
        if smart_remove:
            weight = _remove_region(region, [stroke.record(), *later])
        else:
            weight = radial_coverage(stroke.points, region, stroke.radius, stroke.softness / 100,
                                     blend_overlap=blend_overlap)
            exclude_erased(weight, region, later)
        yield region, weight


def _eraser_draft_painted(strokes, clip=None, *, subtract=None):
    records = [stroke.record(radial_falloff=True) for stroke in strokes]
    candidates = (subtract,) if subtract else (stroke for stroke in strokes if not stroke.erase)
    for stroke in candidates:
        x0, y0, x1, y1 = stroke.bounds()
        if clip:
            x0, y0, x1, y1 = (max(x0, clip[0]), max(y0, clip[1]),
                              min(x1, clip[2]), min(y1, clip[3]))
        if x0 >= x1 or y0 >= y1:
            continue
        for row in range(y0, y1, 256):
            region = np.s_[row:min(y1, row+256), x0:x1]
            before = eraser_coverage(records, region)
            if subtract:
                after = eraser_coverage([*records, subtract.record(radial_falloff=True)], region)
                if np.any(before > after):
                    return True
            elif before.any():
                return True
    return False


class PendingStrokes:
    def __init__(self):
        self._drafts = {}
        self._undone = {}
        self._reset_undo = {}
        self._reset_redo = {}

    def _clear_reset(self, key):
        if key is not None:
            identity = key.photo, key.revision
            self._reset_undo.pop(identity, None)
            self._reset_redo.pop(identity, None)

    def _photo_snapshot(self, photo, revision):
        return tuple(
            {key: tuple(strokes) for key, strokes in store.items()
             if key.photo == photo and key.revision == revision}
            for store in (self._drafts, self._undone)
        )

    def get(self, key):
        return self._drafts.get(key, ())

    def add(self, key, stroke, *, clip=None):
        strokes = self.get(key)
        shifting = key.tool == "soften_mask"
        if shifting:
            stroke = replace(stroke, strength=100, softness=0, feather=stroke.feather or 0)
        elif key.tool == "smooth_mask":
            stroke = replace(stroke, softness=SMOOTH_SELECTION_SOFTNESS, shift_edge=0)
        elif key.tool == "refine_mask":
            stroke = replace(stroke, shift_edge=0)
        if stroke.erase and key.tool == ERASER:
            if not _eraser_draft_painted(strokes, clip, subtract=stroke):
                return False
        elif stroke.erase and key.tool == "refine_mask":
            from .refine_edge import draft_has_paint

            if not draft_has_paint(strokes, clip, erase=stroke):
                return False
        elif stroke.erase:
            smart_remove = key.tool == "remove"
            if not smart_remove and not stroke.strength:
                return False
            bounds = stroke.bounds()
            if clip is not None:
                bounds = (max(bounds[0], clip[0]), max(bounds[1], clip[1]),
                          min(bounds[2], clip[2]), min(bounds[3], clip[3]))
            eraser = stroke.record(weighted_subtract=not smart_remove)
            for region, weight in _painted_patches(strokes, bounds, smart_remove=smart_remove,
                                                   blend_overlap=not shifting):
                if smart_remove:
                    # Render the same path as an additive footprint so an
                    # eraser can hit the filled interior as well as the rim.
                    erased = _remove_region(region, [dict(eraser, erase=False, strength=100)], fill_last=False)
                    if np.any((weight > 0) & (erased > 0)):
                        break
                    continue
                remaining = weight.copy()
                exclude_erased(remaining, region, (eraser,))
                if np.any(remaining < weight):
                    break
            else:
                return False
        elif not stroke.strength and key.tool != "refine_mask":
            return False
        self._clear_reset(key)
        self._drafts[key] = (*strokes, stroke)
        self._undone.pop(key, None)
        return True

    def restore(self, key, strokes):
        self._clear_reset(key)
        self._drafts[key] = (*strokes, *self.get(key))

    def clear(self, key):
        self._clear_reset(key)
        self._undone.pop(key, None)
        return bool(self._drafts.pop(key, ()))

    def clear_photo(self, photo):
        for key in self._drafts.keys() | self._undone.keys():
            if key.photo == photo:
                self.clear(key)
        for resets in (self._reset_undo, self._reset_redo):
            for identity in tuple(resets):
                if identity[0] == photo:
                    del resets[identity]

    def reset_photo(self, key):
        identity = key.photo, key.revision
        snapshot = self._photo_snapshot(*identity)
        self.clear_photo(key.photo)
        if snapshot[0]:
            self._reset_undo[identity] = snapshot

    def clear_tool(self, tool):
        for key in self._drafts.keys() | self._undone.keys():
            if key.tool == tool:
                self.clear(key)
        for resets in (self._reset_undo, self._reset_redo):
            for identity, (drafts, undone) in tuple(resets.items()):
                if any(key.tool == tool for key in drafts.keys() | undone.keys()):
                    del resets[identity]

    def can_undo(self, key):
        return bool(key and (self.get(key) or (key.photo, key.revision) in self._reset_undo))

    def undo(self, key):
        if key is not None:
            identity = key.photo, key.revision
            if snapshot := self._reset_undo.pop(identity, None):
                drafts, undone = snapshot
                self._drafts.update(drafts)
                self._undone.update({key: list(strokes) for key, strokes in undone.items()})
                self._reset_redo[identity] = snapshot
                return True
        strokes = self._drafts.pop(key, ())
        if not strokes:
            return False
        if len(strokes) > 1:
            self._drafts[key] = strokes[:-1]
        self._undone.setdefault(key, []).append(strokes[-1])
        return True

    def _can_redo_reset(self, key):
        if key is None:
            return False
        identity = key.photo, key.revision
        snapshot = self._reset_redo.get(identity)
        # Redo any newly undone strokes before returning to the reset.
        return snapshot is not None and snapshot == self._photo_snapshot(*identity)

    def can_redo(self, key):
        return bool(self._undone.get(key) or self._can_redo_reset(key))

    def redo(self, key):
        if self._can_redo_reset(key):
            self.reset_photo(key)
            return True
        undone = self._undone.get(key)
        if not undone:
            return False
        self._drafts[key] = (*self.get(key), undone.pop())
        if not undone:
            del self._undone[key]
        return True

    def has_photo(self, photo, revision):
        return any(key.photo == photo and key.revision == revision for key in self._drafts)

    def advance_after_brush(self, photo, before, after):
        # Brush revisions keep source coordinates and the framing of the draft.
        for store in (self._drafts, self._undone):
            for key in tuple(store):
                if key.photo == photo and key.revision == before:
                    store[DraftKey(photo, after, key.mode, key.tool)] = store.pop(key)

    def discard_stale(self, photo, revision):
        for key in self._drafts.keys() | self._undone.keys():
            if key.photo == photo and key.revision != revision:
                self.clear(key)
        for resets in (self._reset_undo, self._reset_redo):
            for identity in tuple(resets):
                if identity[0] == photo and identity[1] != revision:
                    del resets[identity]

    def take(self, key, *, clip=None, protect_subject=False):
        strokes = self._drafts.pop(key, ())
        if not strokes:
            return None
        self._clear_reset(key)
        shifting = key.tool == "soften_mask"
        self._undone.pop(key, None)
        if any(stroke.erase for stroke in strokes):
            if key.tool == "refine_mask":
                from .refine_edge import draft_has_paint

                has_paint = draft_has_paint(strokes, clip)
            elif key.tool == ERASER:
                has_paint = _eraser_draft_painted(strokes, clip)
            else:
                has_paint = any(np.any(weight) for _, weight in _painted_patches(
                    strokes, clip, smart_remove=key.tool == "remove", blend_overlap=not shifting))
            if not has_paint:
                return None
        last = next(stroke for stroke in reversed(strokes) if not stroke.erase)
        edit = {
            "kind": EDIT_KINDS[key.tool],
            "strokes": [stroke.record(radial_falloff=key.tool in RADIAL_BRUSHES,
                                      weighted_subtract=key.tool in WEIGHTED_SUBTRACT_BRUSHES,
                                      blend_overlap=not shifting and key.tool in RADIAL_BRUSHES)
                        for stroke in strokes],
            "strength": last.strength, "softness": last.softness,
            "shift_edge": last.shift_edge,
        }
        if key.tool == "remove":
            from .general_remove import engine

            edit["smart_remove"] = True
            edit["protect_subject"] = protect_subject
            edit["remove_engine"] = engine()
        elif key.tool == "smooth_mask":
            from .refine import SMOOTH_EDGE_ALGORITHM

            edit["smooth_algorithm"] = SMOOTH_EDGE_ALGORITHM
        elif shifting:
            from .refine import SHIFT_SELECTION_ALGORITHM

            edit["soften_algorithm"] = SHIFT_SELECTION_ALGORITHM
        elif key.tool == "smooth":
            from .soften_background import ALGORITHM

            edit["adaptive_smooth"] = True
            edit["smooth_algorithm"] = ALGORITHM
        elif key.tool == ERASER:
            edit["weighted_erase"] = True
        elif key.tool == "refine_mask":
            from .refine_edge import ALGORITHM

            edit["refine_algorithm"] = ALGORITHM
            if clip is not None:
                edit["edge_clip"] = list(clip)
        return edit
