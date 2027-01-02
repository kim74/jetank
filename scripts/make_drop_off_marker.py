"""Draws the drop-off's marker on an A4 page to print: run on the robot (needs OpenCV, Pillow).

Usage: python scripts/make_drop_off_marker.py [resources/drop-off-marker.pdf]
"""

from __future__ import annotations

import sys

import cv2
from PIL import Image, ImageDraw, ImageFont

from jetank.config.deliver import DeliverConfig

DPI = 300


def mm(length: float) -> int:
    return round(length / 25.4 * DPI)


def main() -> None:
    config = DeliverConfig()
    side = mm(config.marker_cm * 10)
    aruco = cv2.aruco
    if hasattr(aruco, "ArucoDetector"):
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        marker = aruco.generateImageMarker(dictionary, config.marker_id, side)
    else:
        marker = aruco.drawMarker(aruco.Dictionary_get(aruco.DICT_4X4_50), config.marker_id, side)
    page = Image.new("L", (mm(210), mm(297)), 255)
    left, bottom = (page.width - side) // 2, page.height - mm(30)
    page.paste(Image.fromarray(marker), (left, bottom - side))
    draw = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", mm(5))
    except OSError:
        font = ImageFont.load_default()
    lines = (
        "JETANK drop-off marker",
        "Print at 100 % (not 'fit to page').",
        f"The black square must measure {config.marker_cm:g} cm.",
        "Stand the page upright behind the mat, this",
        "text at the top, the lower edge on the floor.",
    )
    for row, line in enumerate(lines):
        draw.text((mm(25), mm(25 + 10 * row)), line, font=font, fill=0)
    page.save(sys.argv[1] if len(sys.argv) > 1 else "resources/drop-off-marker.pdf", resolution=DPI)


if __name__ == "__main__":
    main()
