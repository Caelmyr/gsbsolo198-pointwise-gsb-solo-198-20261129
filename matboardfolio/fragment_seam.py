"""Single-handoff row seam mosaic for two aligned adjacent fragment photos.

Unlike :mod:`matboardfolio.mosaic`, every output cell is the exact native pixel
of one selected capture: no interpolation, feathering or average colour is ever
produced, so fine marks (pencil tips, blind press breaks) stay identifiable.
Each row crosses from the left fragment to the right fragment exactly once,
adjacent row seams may move by at most a configured number of native pixels,
single-reading cells keep the only capture that read them, and cells missed by
both captures stay empty.
"""

from dataclasses import dataclass

import numpy as np

from .colour import rgb_luma
from .export import REPORT_ROWS_LIMIT
from .values import InputError, integer, mapping, rounded, sequence, value_range

LEFT = 1
RIGHT = 0
NEITHER = -1
SOURCE_NAME = {RIGHT: "right", LEFT: "left", NEITHER: "none"}


@dataclass(frozen=True)
class Fragment:
    rgb: np.ndarray
    valid: np.ndarray
    light: np.ndarray
    name: str
    offset_x: int


def _fragments(right, left, options):
    if right.shape[0] != left.shape[0]:
        raise InputError("The two fragment photos must share their aligned row grid (equal height).")
    if abs(right.metadata.mm_per_pixel / left.metadata.mm_per_pixel - 1.0) > 0.02:
        raise InputError("The fragment photos must have comparable pixel scales (within two percent).")
    positions = sequence(options.get("tiles"), "Tile positions", 2, 2)
    anchor = mapping(positions[0], "Anchor tile position")
    moving = mapping(positions[1], "Left tile position")
    if integer(anchor.get("x", 0), "Anchor tile x", -10000, 10000) != 0 or integer(
        anchor.get("y", 0), "Anchor tile y", -10000, 10000
    ) != 0:
        raise InputError("The right (anchor) fragment must stay at the origin (0, 0).")
    offset_x = integer(moving.get("x"), "Left fragment x (native pixels)", -10000, -1)
    offset_y = integer(moving.get("y", 0), "Left fragment y", -10000, 10000)
    if offset_y != 0:
        raise InputError("The fragment rows must already be aligned: use a zero vertical offset.")
    if offset_x + left.shape[1] <= 0:
        raise InputError("The left fragment does not overlap the anchor fragment, so no page seam exists.")
    if left.shape[1] != right.shape[1]:
        raise InputError("The two fragment photos must share the same detector width for a row seam mosaic.")
    height, width = right.shape
    return (
        Fragment(right.rgb, right.valid, rgb_luma(right.rgb), right.metadata.name, 0),
        Fragment(left.rgb, left.valid, rgb_luma(left.rgb), left.metadata.name, offset_x),
    ), height, width


def _overlap_bounds(fragments, width):
    left = fragments[LEFT]
    low = max(0, left.offset_x)
    high = min(width, left.offset_x + left.rgb.shape[1])
    if high <= low:
        raise InputError("The fragments share no measured columns; a single crossing seam cannot be planned.")
    return low, high


def _preserve(options, fragments, height, width):
    records = sequence(options.get("preserve", []), "Preservation targets", 0, 64)
    targets = []
    for item in records:
        entry = mapping(item, "Preservation target")
        x = integer(entry.get("x"), "Preservation target x", -10000, 10000)
        y = integer(entry.get("y"), "Preservation target y", 0, height - 1)
        capture = integer(entry.get("capture"), "Preservation capture (0 anchor/right, 1 left)", 0, 1)
        fragment = fragments[capture]
        native_x = x - fragment.offset_x
        if not 0 <= native_x < fragment.rgb.shape[1] or not fragment.valid[y, native_x]:
            raise InputError(
                f"Preservation target ({x}, {y}) is not an actually read native pixel of the requested capture."
            )
        targets.append({"x": x, "y": y, "capture": capture, "native_x": native_x})
    return targets


def _explicit_seam(options, height, low, high, step):
    raw = sequence(options.get("seam"), "Explicit row seam", height, height)
    seam = [integer(value, "Row seam column", low, high) for value in raw]
    for y in range(1, height):
        if abs(seam[y] - seam[y - 1]) > step:
            raise InputError(f"The explicit seam moves more than {step} native pixel(s) between rows {y - 1} and {y}.")
    return seam


def _plan_seam(options, height, low, high, targets):
    step = integer(options.get("seam_step_px", 1), "Maximum seam step (native pixels)", 1, 8)
    if "seam" in options:
        return _explicit_seam(options, height, low, high, step), step
    weight = value_range(options.get("landmark_weight", 1000.0), "Preservation penalty", 1.0, 1_000_000.0)
    columns = high - low + 1
    # A tiny deterministic regulariser breaks ties toward the leftmost valid seam;
    # it is always dwarfed by a single preservation penalty.
    regulariser = (np.arange(columns, dtype=float) * 1e-9).tolist()
    dp = [regulariser.copy()]
    back = [[0] * columns]
    for target in targets:
        if target["y"] == 0:
            for index, seam in enumerate(range(low, high + 1)):
                if not _target_held(target, seam):
                    dp[0][index] += weight
    for y in range(1, height):
        line = regulariser.copy()
        pointers = [-1] * columns
        for target in targets:
            if target["y"] == y:
                for index, seam in enumerate(range(low, high + 1)):
                    if not _target_held(target, seam):
                        line[index] += weight
        for index in range(columns):
            choices = [
                dp[y - 1][previous]
                for previous in range(max(0, index - step), min(columns, index + step + 1))
            ]
            pointers[index] = max(0, index - step) + int(np.argmin(choices))
            line[index] += choices[pointers[index] - max(0, index - step)]
        dp.append(line)
        back.append(pointers)
    seam = [0] * height
    seam[height - 1] = low + int(np.argmin(dp[height - 1]))
    for y in range(height - 1, 0, -1):
        seam[y - 1] = low + back[y][seam[y] - low]
    return seam, step


def _target_held(target, seam_column):
    # Columns left of the seam belong to the left fragment; the seam and everything
    # to its right belongs to the anchor (right) fragment.
    if target["capture"] == LEFT:
        return target["x"] < seam_column
    return target["x"] >= seam_column


def _coverage(fragments, x, y):
    available = []
    for capture, fragment in ((RIGHT, fragments[RIGHT]), (LEFT, fragments[LEFT])):
        native_x = x - fragment.offset_x
        if 0 <= native_x < fragment.rgb.shape[1] and fragment.valid[y, native_x]:
            available.append((capture, native_x))
    return available


def _choose_source(fragments, seam, x, y, available=None):
    if available is None:
        available = _coverage(fragments, x, y)
    if not available:
        return NEITHER, None
    if len(available) == 1:
        return available[0]
    preferred = LEFT if x < seam[y] else RIGHT
    for capture, native_x in available:
        if capture == preferred:
            return capture, native_x
    return available[0]


def _landmark_ledger(targets, fragments, seam, low, high):
    ledger = []
    for target in targets:
        x, y, capture = target["x"], target["y"], target["capture"]
        held = _target_held(target, seam[y])
        if capture == RIGHT and x < low:
            reason = "Beyond the shared overlap: even the farthest-left seam cannot assign this cell to the right fragment."
        elif capture == LEFT and x + 1 > high:
            reason = "Beyond the shared overlap: even the farthest-right seam cannot assign this cell to the left fragment."
        elif not held:
            reason = "Overruled by a competing preservation target within the per-row seam step limit."
        else:
            reason = "Held by the requested fragment's native pixel."
        planned_capture = LEFT if x < seam[y] else RIGHT
        native_x = x - fragments[planned_capture].offset_x
        ledger.append(
            {
                "x": x, "y": y, "requested_capture": capture,
                "requested_native_x": target["native_x"], "requested_name": fragments[capture].name,
                "planned_capture": planned_capture, "planned_name": fragments[planned_capture].name,
                "planned_native_x": native_x, "row_seam_column": seam[y], "satisfied": held,
                "reason": reason,
            }
        )
    return ledger


def compose_seam(right, left, options):
    fragments, height, width = _fragments(right, left, options)
    low, high = _overlap_bounds(fragments, width)
    targets = _preserve(options, fragments, height, width)
    seam, step = _plan_seam(options, height, low, high, targets)
    conflict_limit = value_range(options.get("max_conflict", 0.12), "Maximum luminance disagreement", 0.004, 1.0)

    extent_left = fragments[LEFT].offset_x
    extent_width = width - extent_left
    if extent_width * height > REPORT_ROWS_LIMIT:
        raise InputError(
            f"The fragment seam ledger is limited to {REPORT_ROWS_LIMIT} native cells so it stays exportable; "
            "use a smaller detector window for this provenance worksheet."
        )

    main = np.full((height, width), np.nan, dtype=np.float32)
    support = np.zeros((height, width), dtype=bool)
    dominant = np.full((height, width), NEITHER, dtype=np.int32)
    uncertain = np.zeros((height, width), dtype=bool)
    selection = np.zeros((height, width), dtype=bool)
    cells = []
    measured = unsupported = overlap_cells = conflict_cells = 0

    for y in range(height):
        for x in range(extent_left, width):
            available = _coverage(fragments, x, y)
            both_read = len(available) == 2
            if both_read:
                overlap_cells += 1
                left_native = x - fragments[LEFT].offset_x
                disagreement = abs(
                    float(fragments[RIGHT].light[y, x]) - float(fragments[LEFT].light[y, left_native])
                )
                if disagreement > conflict_limit:
                    conflict_cells += 1
                    uncertain[y, x] = True
            capture, native_x = _choose_source(fragments, seam, x, y, available)
            rgb = None
            value = None
            original = False
            if capture == NEITHER:
                unsupported += 1
                source = SOURCE_NAME[NEITHER]
            else:
                fragment = fragments[capture]
                original = bool(fragment.valid[y, native_x])
                rgb = fragment.rgb[y, native_x].astype(int).tolist()
                value = rounded(float(fragment.light[y, native_x]), 5)
                source = SOURCE_NAME[capture]
                measured += 1
            cells.append(
                {
                    "column": x, "row": y,
                    "support": "measured" if capture != NEITHER else "unsupported",
                    "source": source, "capture": None if capture == NEITHER else capture,
                    "native_column": None if capture == NEITHER else native_x,
                    "native_row": None if capture == NEITHER else y,
                    "original": original, "overlap": both_read,
                    "r": None if rgb is None else rgb[0],
                    "g": None if rgb is None else rgb[1],
                    "b": None if rgb is None else rgb[2],
                    "value": value,
                }
            )
            if 0 <= x < width:
                if capture != NEITHER:
                    fragment = fragments[capture]
                    main[y, x] = fragment.light[y, native_x]
                    support[y, x] = True
                dominant[y, x] = capture
                if x == seam[y]:
                    selection[y, x] = True

    landmarks = _landmark_ledger(targets, fragments, seam, low, high)
    satisfied = sum(item["satisfied"] for item in landmarks)
    report = {
        "title": "Fragment seam mosaic",
        "extent": {"left": extent_left, "top": 0, "width": extent_width, "height": height},
        "tiles": [
            {"capture": RIGHT, "name": fragments[RIGHT].name, "x": 0, "y": 0, "role": "anchor right fragment"},
            {"capture": LEFT, "name": fragments[LEFT].name, "x": extent_left, "y": 0, "role": "left fragment"},
        ],
        "overlap": {"left_column": low, "right_column": high - 1, "seam_step_limit_px": step},
        "statistics": {
            "assembled_cells": extent_width * height,
            "measured_cells": measured,
            "unsupported_cells": unsupported,
            "overlap_cells": overlap_cells,
            "conflicting_cells": conflict_cells,
            "left_overhang_cells": int((-extent_left) * height),
            "seam_rows": height,
            "landmarks_requested": len(landmarks),
            "landmarks_satisfied": satisfied,
            "landmarks_lost": len(landmarks) - satisfied,
        },
        "seam": [
            {
                "row": y, "seam_column": seam[y],
                "step_from_previous": 0 if y == 0 else seam[y] - seam[y - 1],
            }
            for y in range(height)
        ],
        "landmarks": landmarks,
        "cells": cells,
        "legend": (
            "Each cell is the exact native pixel of one selected fragment, never an average. "
            "Every row crosses from left to right exactly once and adjacent seams move at most "
            f"{step} native pixel(s). The cells table keeps negative assembled columns for the left "
            "fragment's overhang together with each selected native position, RGB and original-read state."
        ),
    }
    arrays = {
        "main": main, "support": support, "dominant_tile": dominant,
        "uncertain": uncertain, "selection": selection,
    }
    return report, arrays
