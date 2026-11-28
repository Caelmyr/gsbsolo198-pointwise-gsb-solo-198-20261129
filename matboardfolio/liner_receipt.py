"""Native sleeve channel faces, spacer witness marks and independent airflow imprints."""

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, mapping, sequence, text_value


TOP = "upper"
BOTTOM = "lower"
DIRECTIONS = ("toward_lower", "toward_upper")


def box_for(frame, options):
    h, w = frame.shape
    bounds = options.get("points") or [[w * .15, h * .16], [w * .87, h * .84]]
    ys, xs = rectangle(bounds, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    h, w = frame.shape
    left = integer(left, "Original left", 0, w - 1)
    top = integer(top, "Original top", 0, h - 1)
    right = integer(right, "Original right", left, w - 1)
    bottom = integer(bottom, "Original bottom", top, h - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same registered detector grid and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the same calibrated detector spacing.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def coverage(scope, observed):
    full = int(scope.sum())
    retained = int(observed.sum())
    return {"window_pixels": full, "observed_pixels": retained, "original_coverage": share(retained, full)}


def native_pixel(frame, light, x, y):
    observed = bool(frame.valid[y, x])
    return {
        "x": x, "y": y, "original": observed,
        "rgb": frame.rgb[y, x].astype(int).tolist() if observed else None,
        "linear_light": float(light[y, x]) if observed else None,
    }


def active_mark(frame, light, point, minimum):
    row = native_pixel(frame, light, *point)
    rgb = row["rgb"]
    row["marked"] = rgb[1] - max(rgb[0], rgb[2]) >= minimum if rgb is not None else None
    return row


def default_geometry(bounds):
    left, top, right, bottom = bounds

    def position(x, y):
        return [round(left + x * (right - left)), round(top + y * (bottom - top))]

    def grid(start):
        return [position(start + col * .056, .10 + row * .13) for row in range(3) for col in range(7)]

    portals = []
    for index, cell in enumerate(((0, 2), (0, 4), (2, 4), (2, 2))):
        start = .10 + index * .225
        portals.append({
            "id": f"p{index + 1}", "cell": list(cell),
            "toward_lower": position(start, .76), "toward_upper": position(start + .038, .76),
        })
    placements = []
    for index, name in enumerate(("Wide guard", "Vent strip")):
        baseline = .49 + index * .11
        positions = [position(.05 + i * .08, baseline) for i in range(12)]
        marks = list(zip(positions[0:8:2], positions[1:8:2]))
        placements.append({"name": name, "direction_sites": marks, "cover_sites": positions[8:]})
    return {
        "shape": [3, 7], "entry": [0, 0], "exit": [2, 6],
        "upper_sites": grid(.06), "lower_sites": grid(.56),
        "portals": portals, "placements": placements,
        "witness_sites": [position(.16 + i * .21, .90) for i in range(4)],
    }


def detector_point(raw, bounds):
    x, y = sequence(raw, "Original marker location", 2, 2)
    left, top, right, bottom = bounds
    return [integer(x, "Original marker x", left, right), integer(y, "Original marker y", top, bottom)]


def layer_cell(raw, shape):
    y, x = sequence(raw, "Liner cell row and column", 2, 2)
    return [integer(y, "Original liner row", 0, shape[0] - 1),
            integer(x, "Original liner column", 0, shape[1] - 1)]


def detector_points(raw, bounds, n):
    points = [detector_point(value, bounds) for value in sequence(raw, "Original detector locations", n, n)]
    if len(set(map(tuple, points))) != n:
        raise InputError("Each original marker must use its own location.")
    return points


def normalized_geometry(raw, bounds):
    setup = mapping(raw or default_geometry(bounds), "Original liner geometry")
    rows, cols = sequence(setup.get("shape"), "Liner row and column count", 2, 2)
    shape = [integer(rows, "Liner rows", 1, 24), integer(cols, "Liner columns", 1, 24)]
    cell_count = shape[0] * shape[1]
    portals = []
    for item in sequence(setup.get("portals"), "Original paired perforations", 1, 20):
        source = mapping(item, "Original perforation")
        portals.append({
            "id": text_value(source.get("id"), "Perforation label", 30),
            "cell": layer_cell(source.get("cell"), shape),
            **{key: detector_point(source.get(key), bounds) for key in DIRECTIONS},
        })
    if len({p["id"] for p in portals}) != len(portals):
        raise InputError("Use different perforation labels.")
    witness_count = len(sequence(setup.get("witness_sites"), "Original protected dots", 1, 40))
    placements = []
    for item in sequence(setup.get("placements"), "Existing spacer markings", 1, 12):
        source = mapping(item, "Spacer markings")
        axes = sequence(source.get("direction_sites"), "Spacer perforation marks", len(portals), len(portals))
        placements.append({
            "name": text_value(source.get("name"), "Spacer label", 70),
            "direction_sites": [detector_points(pair, bounds, 2) for pair in axes],
            "cover_sites": detector_points(source.get("cover_sites"), bounds, witness_count),
        })
    if len({p["name"] for p in placements}) != len(placements):
        raise InputError("Use different spacer labels.")
    return {
        "shape": shape,
        "entry": layer_cell(setup.get("entry"), shape),
        "exit": layer_cell(setup.get("exit"), shape),
        "upper_sites": detector_points(setup.get("upper_sites"), bounds, cell_count),
        "lower_sites": detector_points(setup.get("lower_sites"), bounds, cell_count),
        "portals": portals,
        "placements": placements,
        "witness_sites": detector_points(setup.get("witness_sites"), bounds, witness_count),
    }


def report_faces(frame, light, geometry, threshold):
    return {
        side: [active_mark(frame, light, point, threshold) for point in geometry[side + "_sites"]]
        for side in (TOP, BOTTOM)
    }


def report_portals(frame, light, templates, sites, threshold):
    rows = []
    for template, axis in zip(templates, sites):
        rows.append({
            "id": template["id"], "cell": template["cell"],
            **{name: active_mark(frame, light, xy, threshold) for name, xy in zip(DIRECTIONS, axis)},
        })
    return rows


def visible_marks(planes, marks):
    for row in marks:
        if row["marked"] is True:
            planes[row["y"], row["x"]] = True


def output_planes(frame, scope, light, measured, face_marks, other_marks):
    selection = np.zeros(frame.shape, dtype=bool)
    for marks in face_marks.values():
        visible_marks(selection, marks)
    visible_marks(selection, other_marks)
    return {
        "main": np.where(measured, light, np.nan),
        "selection": selection, "support": measured, "uncertain": scope & ~measured,
    }


def liner_ledger(frame, options):
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    geometry = normalized_geometry(options.get("liner_geometry"), bounds)
    threshold = integer(options.get("gauge_green_gap", 60), "Minimum spacer marker separation", 1, 240)
    faces = report_faces(frame, light, geometry, threshold)
    placements = []
    marks = []
    for site in geometry["placements"]:
        pores = report_portals(frame, light, geometry["portals"], site["direction_sites"], threshold)
        protection = [active_mark(frame, light, point, threshold) for point in site["cover_sites"]]
        marks.extend(protection)
        for pore in pores:
            marks.extend(pore[key] for key in DIRECTIONS)
        placements.append({"name": site["name"], "portal_marks": pores, "covered_witness_marks": protection})
    label = text_value(options.get("worksheet_label", "Spacer register"), "Register note", 60)
    report = {
        "title": "Spacer layout ledger", "annotation": outline,
        "native_faces": faces, "native_placements": placements,
        "statistics": {**coverage(scope, measured), "recorded_placements": len(placements)},
        "guidance": {
            "worksheet_label": label, "native_placement_count": len(placements),
            "bounds_xyxy": bounds, "liner_geometry": geometry,
            "grid": list(frame.shape), "orientation": frame.metadata.orientation,
            "source_scale_mm": frame.metadata.mm_per_pixel, "gauge_green_gap": threshold,
        },
        "legend": "Reads the native liner grid and the original contact markers of available spacers.",
    }
    return report, output_planes(frame, scope, light, measured, faces, marks)


def verify_saved_grid(frame, guide):
    if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Select the original matching liner grid and orientation.")
    recorded_spacing = float(guide.get("source_scale_mm", 0))
    if abs(recorded_spacing / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the recorded spacing of the original liner detector.")


def airway_receipt(frame, options):
    guide = options.get("liner_finding")
    if guide:
        verify_saved_grid(frame, guide)
    config = guide or options
    bounds = checked_box(frame, guide["bounds_xyxy"]) if guide else box_for(frame, options)
    geometry = normalized_geometry(config.get("liner_geometry"), bounds)
    threshold = integer(config.get("gauge_green_gap", 60), "Minimum imprint marker separation", 1, 240)
    scope, outline, light, measured = scope_planes(frame, bounds)
    faces = report_faces(frame, light, geometry, threshold)
    pore_templates = geometry["portals"]
    pore_sites = [[pore[key] for key in DIRECTIONS] for pore in pore_templates]
    pores = report_portals(frame, light, pore_templates, pore_sites, threshold)
    protection = [active_mark(frame, light, site, threshold) for site in geometry["witness_sites"]]
    passage_marks = [pore[key] for pore in pores for key in DIRECTIONS]
    report = {
        "title": "Airway imprint receipt", "annotation": outline,
        "native_faces": faces, "native_portals": pores, "covered_witness_marks": protection,
        "statistics": {
            **coverage(scope, measured),
            "upper_open_cells": sum(row["marked"] is True for row in faces[TOP]),
            "lower_open_cells": sum(row["marked"] is True for row in faces[BOTTOM]),
            "observed_direction_marks": sum(row["original"] for row in passage_marks),
            "open_perforations": sum(any(pore[key]["marked"] is True for key in DIRECTIONS) for pore in pores),
            "covered_witness_dots": sum(row["marked"] is True for row in protection),
        },
        "legend": "Reads which separate lane faces, through-flap directions and protection contacts show original marks.",
    }
    return report, output_planes(frame, scope, light, measured, faces, passage_marks + protection)


def native_gauge_row(frame, options):
    bounds = box_for(frame, options)
    left, top, right, bottom = bounds
    y = integer(options.get("row", (top + bottom) // 2), "Original witness row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left, y, right, y])
    return {
        "title": "Native liner witness row", "annotation": outline,
        "statistics": coverage(scope, measured),
        "profile": [native_pixel(frame, light, x, y) for x in range(left, right + 1)],
        "legend": "Shows native witness sites and their acquisition support.",
    }, {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": measured,
        "uncertain": scope & ~measured,
    }
