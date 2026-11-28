"""Procedural material and pressure cards for a registered conservation spacer."""

from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene
from .liner_receipt import DIRECTIONS, default_geometry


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
    return frames
