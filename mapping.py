"""
mapping.py - link camera pixels to robot coordinates (mm) for a flat table.

1) Calibrate (once, after the camera is fixed and does not move any more):
     python mapping.py calibrate frame.png
   - Click each reference dot in the image (P1, P2, P3, ...). The click snaps to the dot center.
   - Press ENTER (or ESC) when done. Then type the robot X Y in mm of the SAME dot
     (marker tip touching the dot, read from DOBOT Studio, same coordinate system you will
     use for the move commands).
   - Needs 3 points (exact fit) - use 4 or more so the program can show the error.

2) Check (use dots that were NOT used for the calibration):
     python mapping.py check frame.png
   Same clicking and typing, but it only prints how far the prediction is from the robot value.

3) In your own code:
     from mapping import load_mapping, pixel_to_robot
     m = load_mapping()
     x_mm, y_mm = pixel_to_robot(m, cx, cy)       # cx, cy from vision.py
"""
import json
import sys

import cv2
import numpy as np

MAP_FILE = "mapping.json"


def fit(pix, rob):
    """Return a 3x3 matrix that maps pixel (u, v) to robot (x, y) in mm."""
    pix = np.asarray(pix, np.float64)
    rob = np.asarray(rob, np.float64)
    if len(pix) < 3:
        raise ValueError("need at least 3 points")
    if len(pix) == 3:                                   # exact affine fit
        a = cv2.getAffineTransform(pix.astype(np.float32), rob.astype(np.float32))
        return np.vstack([a, [0, 0, 1]])
    h, _ = cv2.findHomography(pix, rob, 0)             # least-squares fit, flat table
    return h


def apply(m, u, v):
    p = np.asarray(m, np.float64) @ np.array([u, v, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def pixel_to_robot(mapping, u, v):
    return apply(mapping["matrix"], u, v)


def errors(m, pix, rob):
    return [float(np.hypot(*(np.array(apply(m, u, v)) - np.array(r)))) for (u, v), r in zip(pix, rob)]


def save_mapping(m, pix, rob, path=MAP_FILE):
    with open(path, "w") as f:
        json.dump({"matrix": np.asarray(m).tolist(), "pixels": np.asarray(pix).tolist(),
                   "robot_mm": np.asarray(rob).tolist()}, f, indent=2)


def load_mapping(path=MAP_FILE):
    with open(path) as f:
        return json.load(f)


def snap_to_dot(gray, x, y, r=12):
    """Move a click to the center of the small dark dot nearest to it (sub-pixel)."""
    h, w = gray.shape
    x0, y0 = max(0, int(round(x)) - r), max(0, int(round(y)) - r)
    patch = gray[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1].astype(np.float32)
    if patch.size == 0:
        return float(x), float(y)
    mask = (patch < np.median(patch) - 40).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    best, bd = None, 1e9
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 6:
            continue
        d = np.hypot(cent[i][0] + x0 - x, cent[i][1] + y0 - y)
        if d < bd:
            best, bd = i, d
    if best is None:
        return float(x), float(y)
    return float(cent[best][0] + x0), float(cent[best][1] + y0)


def click_points(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    pts, view = [], image.copy()
    win = "Click each reference dot (ENTER = done)"

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            sx, sy = snap_to_dot(gray, x, y)
            pts.append((sx, sy))
            cv2.circle(view, (int(round(sx)), int(round(sy))), 10, (0, 0, 255), 2)
            cv2.putText(view, str(len(pts)), (int(sx) + 12, int(sy) - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            print(f"point {len(pts)}: pixel ({sx:.2f}, {sy:.2f})")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, view)
        if cv2.waitKey(30) in (13, 27):
            break
    cv2.destroyAllWindows()
    return pts


def ask_robot_xy(n):
    rob = []
    for i in range(n):
        s = input(f"Robot X Y (mm) of point {i + 1}, e.g. 250.5 -40.2 : ").replace(",", " ").split()
        rob.append((float(s[0]), float(s[1])))
    return rob


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("calibrate", "check"):
        sys.exit("Usage: python mapping.py calibrate|check frame.png")
    img = cv2.imread(sys.argv[2])
    if img is None:
        sys.exit("Cannot read image")
    pix = click_points(img)
    if len(pix) < (3 if sys.argv[1] == "calibrate" else 1):
        sys.exit("Not enough points")
    rob = ask_robot_xy(len(pix))
    if sys.argv[1] == "calibrate":
        m = fit(pix, rob)
        save_mapping(m, pix, rob)
        print("Saved", MAP_FILE)
        if len(pix) == 3:
            print("Only 3 points: the fit is exact, so there is no error estimate. Add a 4th point and run 'check'.")
        else:
            e = errors(m, pix, rob)
            print("Error at each calibration point (mm):", [round(x, 2) for x in e])
    else:
        m = np.array(load_mapping()["matrix"])
        e = errors(m, pix, rob)
        print("Error at each check point (mm):", [round(x, 2) for x in e])
        print(f"mean {np.mean(e):.2f} mm, max {np.max(e):.2f} mm")


if __name__ == "__main__":
    main()
