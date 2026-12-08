"""
vision.py - find colored flat shapes on a white sheet and calculate their centers.

Steps done by this script:
  1. Crop the image to the white sheet (region of interest, chosen once by two clicks)
  2. Detect the color with HSV masks, and the shape with contour + corner count
  3. Calculate the center of each shape with cv2.moments

Usage:
  python vision.py --live                 live webcam (keys: q quit, r new ROI, s save)
  python vision.py image.png              one saved image
  python vision.py --pick image.png       click on a color to print its HSV values
  python vision.py image.png --roi 700 80 600 430 --no-show   (set ROI by numbers, no windows)
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np

CAMERA_INDEX = 1            # 0 = laptop camera, 1 = USB webcam (change if needed)
FRAME_W, FRAME_H = 1920, 1080
ROI_FILE = "roi.json"
CSV_FILE = "detections.csv"
MIN_AREA = 800              # ignore blobs smaller than this many pixels

# HSV ranges in OpenCV units: H 0-179, S 0-255, V 0-255.
# Red wraps around the hue circle, so it has two ranges.
# Tune these with:  python vision.py --pick image.png
COLORS = {
    "red":    [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (179, 255, 255))],
    "green":  [((40, 70, 50), (85, 255, 255))],
    "blue":   [((95, 100, 50), (130, 255, 255))],
    "yellow": [((20, 100, 100), (35, 255, 255))],
}
DRAW_BGR = {"red": (0, 0, 255), "green": (0, 160, 0), "blue": (255, 0, 0), "yellow": (0, 200, 255)}


def load_roi():
    if os.path.exists(ROI_FILE):
        with open(ROI_FILE) as f:
            return tuple(json.load(f))
    return None


def save_roi(roi):
    with open(ROI_FILE, "w") as f:
        json.dump(list(roi), f)


def select_roi(frame):
    """Click the top-left corner, then the bottom-right corner of the white sheet."""
    pts = []
    view = frame.copy()
    win = "Click top-left, then bottom-right of the white sheet (ESC = cancel)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x, y))
            cv2.circle(view, (x, y), 8, (255, 0, 255), -1)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while len(pts) < 2:
        cv2.imshow(win, view)
        if cv2.waitKey(20) == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    (x1, y1), (x2, y2) = pts
    return (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))


def color_mask(hsv, ranges):
    mask = None
    for lo, hi in ranges:
        m = cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = m if mask is None else cv2.bitwise_or(mask, m)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # remove small noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # fill small holes
    return mask


def classify(contour):
    """Return circle, triangle or rectangle (or unknown)."""
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    if peri == 0:
        return "unknown"
    circularity = 4 * np.pi * area / (peri * peri)   # circle ~ 1.0, square ~ 0.78
    corners = len(cv2.approxPolyDP(contour, 0.03 * peri, True))
    if circularity > 0.85:
        return "circle"
    if corners == 3:
        return "triangle"
    if corners == 4:
        return "rectangle"
    if corners >= 7 and circularity > 0.75:
        return "circle"
    return "unknown"


def detect(frame, roi):
    """Return a list of dicts: color, shape, cx, cy (full-image pixels), area, contour."""
    x0, y0, w, h = roi
    crop = frame[y0:y0 + h, x0:x0 + w]                     # step 1: crop to the sheet
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_BGR2HSV)
    found = []
    for name, ranges in COLORS.items():                     # step 2: color
        mask = color_mask(hsv, ranges)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_AREA:
                continue
            m = cv2.moments(c)                              # step 3: center
            if m["m00"] == 0:
                continue
            cx = m["m10"] / m["m00"] + x0                   # add ROI offset -> full-image pixels
            cy = m["m01"] / m["m00"] + y0
            found.append({
                "color": name,
                "shape": classify(c),
                "cx": cx,
                "cy": cy,
                "area": area,
                "contour": (c + np.array([x0, y0])).astype(np.int32),
            })
    found.sort(key=lambda r: (r["cy"], r["cx"]))
    return found


def draw(frame, results, roi):
    out = frame.copy()
    x, y, w, h = roi
    cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
    for r in results:
        col = DRAW_BGR[r["color"]]
        cv2.drawContours(out, [r["contour"]], -1, col, 3)
        cx, cy = int(round(r["cx"])), int(round(r["cy"]))
        cv2.line(out, (cx - 12, cy), (cx + 12, cy), (0, 0, 0), 2)
        cv2.line(out, (cx, cy - 12), (cx, cy + 12), (0, 0, 0), 2)
        lines = [f'{r["color"]} {r["shape"]}', f'({r["cx"]:.1f}, {r["cy"]:.1f})']
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
        width = max(cv2.getTextSize(t, font, scale, thick)[0][0] for t in lines)
        sx, sy, sw, sh = cv2.boundingRect(r["contour"])            # put the label above (or below) the shape
        bx = sx
        by = sy - 66 if sy - 66 > 4 else sy + sh + 10
        cv2.rectangle(out, (bx - 4, by - 4), (bx + width + 4, by + 56), (235, 235, 235), -1)
        cv2.rectangle(out, (bx - 4, by - 4), (bx + width + 4, by + 56), col, 2)
        for i, t in enumerate(lines):
            cv2.putText(out, t, (bx, by + 18 + 26 * i), font, scale, (0, 0, 0), thick)
    return out


def print_results(results):
    if not results:
        print("No shapes found.")
    for r in results:
        print(f'{r["color"]:7s} {r["shape"]:10s} center = ({r["cx"]:.1f}, {r["cy"]:.1f}) px   area = {r["area"]:.0f}')


def save_results(frame, annotated, results):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("results", exist_ok=True)
    cv2.imwrite(f"results/{stamp}_raw.png", frame)
    cv2.imwrite(f"results/{stamp}_result.png", annotated)
    new_file = not os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new_file:
            wr.writerow(["time", "color", "shape", "cx_px", "cy_px", "area_px"])
        for r in results:
            wr.writerow([stamp, r["color"], r["shape"], f'{r["cx"]:.2f}', f'{r["cy"]:.2f}', f'{r["area"]:.0f}'])
    print(f"Saved results/{stamp}_*.png and appended {len(results)} rows to {CSV_FILE}")


def pick_hsv(image_path):
    img = cv2.imread(image_path)
    if img is None:
        sys.exit(f"Cannot read {image_path}")
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    win = "Click on a colored shape (q = quit)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            patch = hsv[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
            h, s, v = patch.mean(axis=0).astype(int)
            print(f"pixel ({x}, {y})  HSV = ({h}, {s}, {v})")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, img)
        if cv2.waitKey(20) == ord("q"):
            break
    cv2.destroyAllWindows()


def run_still(path, roi_arg, show):
    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Cannot read {path}")
    roi = tuple(roi_arg) if roi_arg else load_roi()
    if roi is None:
        if not show:
            sys.exit("No ROI: give --roi x y w h")
        roi = select_roi(frame)
        if roi is None:
            return
        save_roi(roi)
    results = detect(frame, roi)
    print_results(results)
    annotated = draw(frame, results, roi)
    cv2.imwrite("result.png", annotated)
    print("Saved result.png")
    if show:
        cv2.namedWindow("result (any key = close)", cv2.WINDOW_NORMAL)
        cv2.imshow("result (any key = close)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_live(roi_arg):
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        sys.exit("Camera not found. Change CAMERA_INDEX at the top of the file.")
    roi = tuple(roi_arg) if roi_arg else load_roi()
    win = "vision (q quit, r new ROI, s save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if roi is None:
            roi = select_roi(frame)
            if roi is None:
                break
            save_roi(roi)
        results = detect(frame, roi)
        annotated = draw(frame, results, roi)
        cv2.imshow(win, annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            roi = select_roi(frame) or roi
            save_roi(roi)
        if key == ord("s"):
            print_results(results)
            save_results(frame, annotated, results)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="image file (omit with --live)")
    ap.add_argument("--live", action="store_true", help="use the webcam")
    ap.add_argument("--pick", action="store_true", help="click to print HSV values")
    ap.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--no-show", action="store_true", help="do not open windows")
    a = ap.parse_args()

    if a.pick:
        if not a.image:
            sys.exit("Usage: python vision.py --pick image.png")
        pick_hsv(a.image)
    elif a.live:
        run_live(a.roi)
    elif a.image:
        run_still(a.image, a.roi, not a.no_show)
    else:
        ap.print_help()
