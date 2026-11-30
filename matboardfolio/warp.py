"""Anti-warp liner layup planning and independent flip-card camber checks."""

from math import hypot

import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import summaries
from .frame import supporting_rect
from .spatial import read_polygon
from .values import InputError, integer, mapping, member, point, rounded, sequence, value_range


PLIES = ("F", "B", "C")
PLY_NAMES = {"F": "face sheet F", "B": "backing paper B", "C": "back liner C"}
ORDERS = (("F", "B"), ("F", "C"), ("F", "B", "C"), ("F", "C", "B"))


class LayoutError(ValueError):
    """The detected ink marks do not form the expected rows."""


def dark_marks(frame, scope, cutoff, threshold):
    light, valid = luminance_from_frame(frame)
    actual = scope & valid
    groups, _ = label(actual & (light <= cutoff))
    items = summaries(groups, light, frame.metadata.mm_per_pixel, threshold, 120)
    return items, groups, light, actual


def mark_rows(centres, rows, per_row, title):
    if len(centres) != rows * per_row:
        raise LayoutError(f"{title} needs {rows * per_row} ink marks in {rows} rows; {len(centres)} were read.")
    ordered = sorted(centres, key=lambda centre: centre[1])
    gaps = sorted(
        ((ordered[index + 1][1] - ordered[index][1], index) for index in range(len(ordered) - 1)),
        reverse=True,
    )
    splits = sorted(index for _, index in gaps[: rows - 1])
    bands, start = [], 0
    for index in splits:
        bands.append(ordered[start : index + 1])
        start = index + 1
    bands.append(ordered[start:])
    if any(len(band) != per_row for band in bands):
        raise LayoutError(f"{title} must form {rows} rows of {per_row} ink marks each.")
    return [sorted(band, key=lambda centre: centre[0]) for band in bands]


def wet_strains(rows, dry_columns):
    strains, gauges = {}, []
    for ply, ((x0, y0), (x1, y1)) in zip(PLIES, rows, strict=True):
        gauge = x1 - x0
        if gauge <= 0:
            raise InputError("Each gauge row needs two distinct ink hearts.")
        strains[ply] = (gauge - dry_columns) / dry_columns
        gauges.append({
            "ply": ply, "material": PLY_NAMES[ply],
            "left_centre": [rounded(x0, 2), rounded(y0, 2)],
            "right_centre": [rounded(x1, 2), rounded(y1, 2)],
            "gauge_columns": rounded(gauge, 3),
            "free_wet_strain": rounded(strains[ply], 6),
        })
    return strains, gauges


def strain_slope(order, strains, stiffness, layer_mm):
    area = moment = inertia = force = torque = 0.0
    for index, ply in enumerate(order):
        mod = stiffness[ply]
        z0, z1 = index * layer_mm, (index + 1) * layer_mm
        area += mod * (z1 - z0)
        moment += mod * (z1 * z1 - z0 * z0) / 2
        inertia += mod * (z1 ** 3 - z0 ** 3) / 3
        force += mod * strains[ply] * (z1 - z0)
        torque += mod * strains[ply] * (z1 * z1 - z0 * z0) / 2
    return (area * torque - moment * force) / (area * inertia - moment * moment)


def layup_candidates(strains, stiffness, layer_mm, span_mm, limit_mm):
    factor = span_mm * span_mm / 8
    rows = [
        {
            "plies": list(order), "order": "-".join(order), "back_layers": len(order) - 1,
            "mid_arch_mm": strain_slope(order, strains, stiffness, layer_mm) * factor,
            "fits": False, "dominated": False, "chosen": False,
        }
        for order in ORDERS
    ]
    for row in rows:
        row["fits"] = abs(row["mid_arch_mm"]) <= limit_mm
    fit = [row for row in rows if row["fits"]]
    for row in fit:
        row["dominated"] = any(
            other is not row
            and other["back_layers"] <= row["back_layers"]
            and abs(other["mid_arch_mm"]) <= abs(row["mid_arch_mm"])
            and (other["back_layers"] < row["back_layers"] or abs(other["mid_arch_mm"]) < abs(row["mid_arch_mm"]))
            for other in fit
        )
    open_rows = [row for row in fit if not row["dominated"]]
    chosen = min(open_rows, key=lambda row: (row["back_layers"], abs(row["mid_arch_mm"])), default=None)
    if chosen is not None:
        chosen["chosen"] = True
    return rows, chosen


def stiffness_from(options):
    return {
        "F": value_range(options.get("stiffness_face", 2), "Wet stiffness of face sheet F", .01, 100),
        "B": value_range(options.get("stiffness_backing", 4), "Wet stiffness of backing paper B", .01, 100),
        "C": value_range(options.get("stiffness_liner", 1), "Wet stiffness of back liner C", .01, 100),
    }


def layup_plan(frame, options):
    guide = options.get("stock_finding")
    if guide is None:
        raise InputError("Choose a saved matboard stock marks sheet for this gauge card.")
    guide = mapping(guide, "Saved stock marks sheet")
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Measure the same original matboard stock grid.")
    components = sequence(guide.get("components"), "Saved gauge ink marks", 0, 600)
    if len(components) != 6:
        raise InputError("The saved stock marks sheet must hold the six gauge ink hearts of the F, B and C rows.")
    centres = [point(mapping(item, "Saved gauge ink mark").get("centre"), "Saved gauge ink mark") for item in components]
    dry = value_range(options.get("dry_gauge_columns", 100), "Dry gauge columns", 1, 10000)
    layer_mm = value_range(options.get("layer_mm", 1), "Pressed layer thickness", .05, 10)
    span_mm = value_range(options.get("gauge_span_mm", 20), "Camber gauge span", 1, 200)
    limit_mm = value_range(options.get("arch_limit_mm", .4), "Allowed mid-arch", .001, 50)
    stiffness = stiffness_from(options)
    try:
        rows = mark_rows(centres, 3, 2, "The gauge card")
    except LayoutError as exc:
        raise InputError(str(exc)) from exc
    strains, gauges = wet_strains(rows, dry)
    candidates, chosen = layup_candidates(strains, stiffness, layer_mm, span_mm, limit_mm)
    light, valid = luminance_from_frame(frame)
    selection = np.zeros(frame.shape, dtype=bool)
    for item in components:
        bounds = sequence(mapping(item, "Saved gauge ink mark").get("bounds"), "Saved mark bounds", 4, 4)
        left = integer(bounds[0], "Saved mark left", 0, frame.shape[1] - 1)
        top = integer(bounds[1], "Saved mark top", 0, frame.shape[0] - 1)
        right = integer(bounds[2], "Saved mark right", left, frame.shape[1] - 1)
        bottom = integer(bounds[3], "Saved mark bottom", top, frame.shape[0] - 1)
        selection[top:bottom + 1, left:right + 1] = True
    if chosen is not None:
        reason = (
            f"Order {chosen['order']} uses {chosen['back_layers']} back layer(s) with predicted mid-arch "
            f"{chosen['mid_arch_mm']:+.4f} mm inside ±{limit_mm:g} mm; no other qualified order is flatter "
            "without more material, or equally flat with less material."
        )
    else:
        reason = f"No layer order keeps the mid-arch within ±{limit_mm:g} mm; do not write a layup order for this batch."
    return {
        "title": "Anti-warp liner layup plan",
        "annotation": supporting_rect(frame.shape),
        "statistics": {
            "layup_order_face_to_back": chosen["order"] if chosen else None,
            "back_layers": chosen["back_layers"] if chosen else None,
            "predicted_mid_arch_mm": rounded(chosen["mid_arch_mm"], 3) if chosen else None,
            "face_free_wet_strain": rounded(strains["F"], 6),
            "backing_free_wet_strain": rounded(strains["B"], 6),
            "liner_free_wet_strain": rounded(strains["C"], 6),
            "qualified_layups": sum(row["fits"] for row in candidates),
        },
        "gauges": gauges,
        "layups": [
            {
                "order": row["order"], "back_layers": row["back_layers"],
                "predicted_mid_arch_mm": rounded(row["mid_arch_mm"], 4),
                "fits_limit": row["fits"], "dominated": row["dominated"], "chosen": row["chosen"],
            }
            for row in candidates
        ],
        "guidance": {
            "layup_order": chosen["plies"] if chosen else None,
            "back_layers": chosen["back_layers"] if chosen else None,
            "predicted_mid_arch_mm": rounded(chosen["mid_arch_mm"], 6) if chosen else None,
            "arch_limit_mm": limit_mm, "gauge_span_mm": span_mm, "layer_mm": layer_mm,
            "dry_gauge_columns": dry,
            "stiffness": {ply: stiffness[ply] for ply in PLIES},
            "free_wet_strains": {ply: rounded(strains[ply], 6) for ply in PLIES},
            "grid": list(frame.shape), "orientation": frame.metadata.orientation,
            "scale_mm": frame.metadata.mm_per_pixel,
        },
        "decision": {"usable": chosen is not None, "reason": reason},
        "legend": "Reads the saved gauge-card ink hearts, derives the free wet strain of each ply and picks the qualified "
                  "face-to-back order; positive mid-arch means the back stretches more.",
    }, {
        "main": np.where(valid, light, np.nan), "support": valid,
        "selection": selection, "uncertain": ~valid,
    }


def band_reading(band, scale):
    (x0, y0), (x1, y1), (x2, y2) = band
    chord = hypot(x2 - x0, y2 - y0)
    deviation = ((x2 - x0) * (y1 - y0) - (y2 - y0) * (x1 - x0)) / chord
    return deviation, deviation * scale


def flip_card_check(frame, options):
    guide = options.get("layup_finding")
    if guide is None:
        raise InputError("Choose a saved anti-warp liner layup plan.")
    guide = mapping(guide, "Saved liner layup plan")
    order = guide.get("layup_order")
    if not order or guide.get("predicted_mid_arch_mm") is None:
        raise InputError("The saved liner plan holds no qualified layup to check against.")
    order = [member(ply, PLIES, "Saved layup ply") for ply in sequence(order, "Saved layup order", 2, 3)]
    predicted = value_range(guide.get("predicted_mid_arch_mm"), "Saved predicted mid-arch", -50, 50)
    cutoff = value_range(options.get("dark_floor", .23), "Original upper dark mark light", 0., 1.)
    threshold = integer(options.get("minimum_pixels", 6), "Minimum measured plate mark area", 1, 16000)
    tolerance = value_range(options.get("match_tolerance_mm", .01), "Verification tolerance", .001, 1)
    outline, scope = read_polygon(options.get("points"), frame.shape)
    items, groups, light, actual = dark_marks(frame, scope, cutoff, threshold)
    if len(items) > 6:
        raise InputError(f"Box exactly the two reading bands; {len(items)} dark mark groups were read.")
    planes = {
        "main": np.where(actual, light, np.nan), "support": actual,
        "selection": np.isin(groups, [item["patch"] for item in items]),
        "uncertain": scope & ~actual,
    }
    try:
        bands = mark_rows([item["centre"] for item in items], 2, 3, "The flip card")
        layout_error = None
    except LayoutError as exc:
        bands, layout_error = None, str(exc)
    if bands is None:
        return {
            "title": "Anti-warp flip card check",
            "annotation": outline.tolist(),
            "statistics": {"ink_marks_read": len(items), "predicted_mid_arch_mm": rounded(predicted, 3)},
            "marks": [{"centre": item["centre"], "samples": item["samples"]} for item in items],
            "decision": {"usable": False, "reason": f"{layout_error} The read marks stay on file; complete the missing ink hearts before verifying."},
            "legend": "Keeps the ink marks read from the flip card while the full two-band reading is pending.",
        }, planes
    scale = frame.metadata.mm_per_pixel
    readings, band_rows = [], []
    for name, band in zip(("face_up", "flipped"), bands, strict=True):
        deviation, reading = band_reading(band, scale)
        readings.append(reading)
        band_rows.append({
            "band": name,
            "left_centre": [rounded(value, 2) for value in band[0]],
            "middle_centre": [rounded(value, 2) for value in band[1]],
            "right_centre": [rounded(value, 2) for value in band[2]],
            "midpoint_deviation_px": rounded(deviation, 3),
            "reading_mm": rounded(reading, 4),
        })
    face_up, flipped = readings
    board = (face_up - flipped) / 2
    sag = (face_up + flipped) / 2
    difference = board - predicted
    match = abs(difference) <= tolerance
    if match:
        reason = (
            f"Separated board mid-arch {board:+.4f} mm (face-up sign) matches the saved plan "
            f"{predicted:+.4f} mm within {tolerance:g} mm."
        )
    else:
        reason = (
            f"Separated board mid-arch {board:+.4f} mm (face-up sign) differs from the saved plan "
            f"{predicted:+.4f} mm by {abs(difference):.4f} mm, over the {tolerance:g} mm limit; reject the card."
        )
    return {
        "title": "Anti-warp flip card check",
        "annotation": outline.tolist(),
        "statistics": {
            "ink_marks_read": len(items),
            "face_up_reading_mm": rounded(face_up, 4),
            "flipped_reading_mm": rounded(flipped, 4),
            "stage_sag_mm": rounded(sag, 4),
            "board_mid_arch_mm": rounded(board, 4),
            "predicted_mid_arch_mm": rounded(predicted, 4),
            "difference_mm": rounded(difference, 4),
            "within_tolerance": match,
        },
        "bands": band_rows,
        "layup_order_face_to_back": "-".join(order),
        "decision": {"usable": match, "reason": reason},
        "legend": "Measures each band midpoint against its own end-to-end chord, removes the shared stage sag with the "
                  "flipped reading and compares the signed board camber, face-up convention, with the saved layup plan.",
    }, planes
