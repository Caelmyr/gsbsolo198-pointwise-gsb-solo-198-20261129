"""Procedural material and pressure cards for a registered conservation spacer."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .liner_receipt import DIRECTIONS, default_geometry
from .warp import dark_marks, layup_candidates, mark_rows, wet_strains


WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "matboardfolio-sleeve-l21-v3"
TRAINING_LABEL = "L-21 · Matboard liner and pressure card"
GOOD_MARK = (46, 187, 59)
CONTROL_MARK = (126, 122, 111)


def card_photo(index):
    y, x = np.indices((HEIGHT, WIDTH))
    paper = np.zeros((HEIGHT, WIDTH, 3), dtype=float)
    paper[:, :] = [61, 56, 47]
    border = (x >= 46) & (x < 427) & (y >= 38) & (y < 250)
    tooth = 2.4 * np.sin(x * np.pi / 6) + 2.7 * np.sin(y * np.pi / 8)
    paper[border] = [209, 197, 169]
    paper[border] += tooth[border, None]
    tile = Image.fromarray(np.rint(paper).astype(np.uint8))
    draw = ImageDraw.Draw(tile)
    title = ("L-21 / SPACER LABEL CARD", "L-21 / PRESSURE IMPRINT", "L-21 / REPEAT IMPRINT", "L-21 / BOARD STOCK")
    draw.text((89, 40), title[index], fill=(58, 49, 37))
    draw.text((87, 226), "PROCEDURAL CONSERVATION MATBOARD", fill=(58, 49, 37))

    geometry = default_geometry([70, 53, 406, 224])

    def tag(point, active):
        px, py = point
        draw.rectangle([px - 3, py - 3, px + 3, py + 3], fill=(128, 124, 112))
        draw.point((px, py), fill=GOOD_MARK if active else CONTROL_MARK)

    for side in ("upper", "lower"):
        sites = geometry[side + "_sites"]
        for order, point in enumerate(sites):
            tag(point, (order + index + (side == "lower")) % 3 != 2)

    if index == 0:
        for i, placement in enumerate(geometry["placements"]):
            for j, mark in enumerate(placement["cover_sites"]):
                tag(mark, i == 0 or j < 3)
            for j, axis in enumerate(placement["direction_sites"]):
                for d, point in enumerate(axis):
                    tag(point, d == (j + i) % 2 and (j + i) % 3 != 0)
    else:
        for j, pore in enumerate(geometry["portals"]):
            for d, name in enumerate(DIRECTIONS):
                tag(pore[name], j % 3 == d)
        for j, point in enumerate(geometry["witness_sites"]):
            tag(point, j + index < 5)

    draw.ellipse([87, 194, 105, 212], fill=(61, 56, 47))
    draw.rectangle([285, 63, 299, 73], fill=(116, 104, 94))
    return np.asarray(tile)


GAUGE_COLUMNS = {"F": 100.8, "B": 100.2, "C": 101.2}


def stock_card_base():
    y, x = np.indices((HEIGHT, WIDTH))
    card = np.zeros((HEIGHT, WIDTH, 3), dtype=float)
    card[:, :] = [214, 202, 174]
    card += (2.2 * np.sin(x * np.pi / 7) + 2.5 * np.sin(y * np.pi / 9))[:, :, None]
    return np.rint(card).astype(np.uint8)


def ink_dot(image, centre_x, centre_y, radius=4.2, ink=(18, 16, 13)):
    left, right = max(0, int(centre_x - radius - 2)), min(image.shape[1], int(centre_x + radius + 3))
    top, bottom = max(0, int(centre_y - radius - 2)), min(image.shape[0], int(centre_y + radius + 3))
    y, x = np.mgrid[top:bottom, left:right]
    cover = np.clip(radius + .5 - np.hypot(x - centre_x, y - centre_y), 0, 1)
    for channel, value in enumerate(ink):
        image[top:bottom, left:right, channel] = np.rint(
            image[top:bottom, left:right, channel] * (1 - cover) + value * cover
        )


def gauge_card_photo():
    tile = Image.fromarray(stock_card_base())
    draw = ImageDraw.Draw(tile)
    draw.text((88, 40), "L-21 / FREE STRIP GAUGE CARD", fill=(163, 152, 132))
    draw.text((88, 226), "DRY GAUGE 100 COLUMNS", fill=(163, 152, 132))
    for label_y, ply in zip((82, 140, 198), ("F", "B", "C"), strict=True):
        draw.text((92, label_y), ply, fill=(163, 152, 132))
    image = np.asarray(tile).astype(float)
    for row_y, ply in zip((86, 144, 202), ("F", "B", "C"), strict=True):
        ink_dot(image, 110, row_y)
        ink_dot(image, 110 + GAUGE_COLUMNS[ply], row_y)
    return np.rint(image).astype(np.uint8)


def flip_card_photo(board_mm, sag_mm):
    tile = Image.fromarray(stock_card_base())
    draw = ImageDraw.Draw(tile)
    draw.text((88, 40), "L-21 / FLIP CAMBER CARD", fill=(163, 152, 132))
    draw.text((24, 92), "FACE UP", fill=(163, 152, 132))
    draw.text((24, 192), "FLIPPED", fill=(163, 152, 132))
    draw.text((88, 250), "0.01 MM PER ROW", fill=(163, 152, 132))
    image = np.asarray(tile).astype(float)
    for base_y, tilt, offset_mm in ((96, 1.2, board_mm + sag_mm), (196, -.8, sag_mm - board_mm)):
        angle = np.radians(tilt)
        for index, mark_x in enumerate((108, 233, 358)):
            point_x = 233 + (mark_x - 233) * np.cos(angle)
            point_y = base_y + (mark_x - 233) * np.sin(angle)
            if index == 1:
                point_y += offset_mm / .01
            ink_dot(image, point_x, point_y)
    return np.rint(image).astype(np.uint8)


def planned_mid_arch(gauge_frame):
    scope = np.ones(gauge_frame.shape, dtype=bool)
    items, _, _, _ = dark_marks(gauge_frame, scope, .23, 6)
    rows = mark_rows([item["centre"] for item in items], 3, 2, "The gauge card")
    strains, _ = wet_strains(rows, 100)
    _, chosen = layup_candidates(strains, {"F": 2., "B": 4., "C": 1.}, 1., 20., .4)
    if chosen is None:
        raise RuntimeError("The exercise gauge card has no qualified layup.")
    return chosen["mid_arch_mm"]


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("L-21 · Original spacer card", "L-21 · Sample airflow imprint",
              "L-21 · Repeat airflow imprint", "L-21 · Matboard stock reference")
    frames = []
    for i, name in enumerate(labels):
        supports = np.ones((HEIGHT, WIDTH), dtype=bool)
        if i in (1, 2):
            supports[231:236, 64 + i * 10:76 + i * 10] = False
        scene = Scene.read({
            "name": name, "captured_at": (when + timedelta(minutes=i * 5)).isoformat(),
            "orientation": "upright", "light_mode": "reflected", "mm_per_pixel": .1,
            "instrument": "L-21 independent registered pressure markings",
            "specimen_kind": "sleeve-register" if i == 0 else "airway-receipt" if i < 3 else "matboard-stock",
            "specimen_part": "liner-field",
            "notes": "Procedural native matboard marks with separately recorded detector support.",
        }, synthetic=True)
        frames.append(Frame(card_photo(i), supports, scene))
    gauge_scene = Scene.read({
        "name": "L-21 · Free strip gauge card",
        "captured_at": (when + timedelta(minutes=20)).isoformat(),
        "orientation": "upright", "light_mode": "reflected", "mm_per_pixel": .1,
        "instrument": "L-21 humidity-conditioned free strips",
        "specimen_kind": "matboard-stock", "specimen_part": "paper-patch",
        "notes": "Free strip gauge card; dry gauge 100 columns per row.",
    }, synthetic=True)
    gauge_frame = Frame(gauge_card_photo(), np.ones((HEIGHT, WIDTH), dtype=bool), gauge_scene)
    frames.append(gauge_frame)
    flip_scene = Scene.read({
        "name": "L-21 · Flip camber card",
        "captured_at": (when + timedelta(minutes=25)).isoformat(),
        "orientation": "upright", "light_mode": "reflected", "mm_per_pixel": .01,
        "instrument": "L-21 laminated strip camber gauge",
        "specimen_kind": "matboard-stock", "specimen_part": "whole-specimen",
        "notes": "Face-up and flipped reading bands of the laminated strip.",
    }, synthetic=True)
    frames.append(Frame(flip_card_photo(planned_mid_arch(gauge_frame), .04), np.ones((HEIGHT, WIDTH), dtype=bool), flip_scene))
    return frames
