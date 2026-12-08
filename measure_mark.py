"""Measure how far the robot's ink dot is from each shape's center, in one photo.
   python measure_mark.py captures\\after_blue.png            -> prints red, green, blue
   python measure_mark.py captures\\after_blue.png label      -> also appends to results\\trials.csv
Uses roi.json for the search box and mapping.json (if present) to convert pixels to mm."""
import csv, json, os, sys, time
import cv2, numpy as np

SCALE = 0.4238                      # mm per pixel, fallback if no mapping.json

def load_roi():
    try:
        return json.load(open("roi.json"))
    except Exception:
        return [840, 40, 400, 640]

def mm_distance(p, q):
    try:
        from mapping import load_mapping, pixel_to_robot
        m = load_mapping()
        a, b = pixel_to_robot(m, *p), pixel_to_robot(m, *q)
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))
    except Exception:
        return float(np.hypot(p[0] - q[0], p[1] - q[1])) * SCALE

def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit("Cannot open " + sys.argv[1])
    label = sys.argv[2] if len(sys.argv) > 2 else None
    x0, y0, w, h = load_roi()
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ranges = {
        "red circle":      [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
        "green rectangle": [((40, 60, 40), (85, 255, 255))],
        "blue triangle":   [((95, 60, 40), (135, 255, 255))],
    }
    rows = []
    for name, rs in ranges.items():
        m = np.zeros(g.shape, np.uint8)
        for lo, hi in rs:
            m |= cv2.inRange(hsv, lo, hi)
        box = np.zeros_like(m); box[y0:y0 + h, x0:x0 + w] = m[y0:y0 + h, x0:x0 + w]
        m = cv2.morphologyEx(box, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            print(f"{name}: not found"); continue
        c = max(cs, key=cv2.contourArea)
        f = np.zeros(g.shape, np.uint8); cv2.drawContours(f, [c], -1, 255, -1)   # filled: the dot hole does not bias the center
        M = cv2.moments(f, binaryImage=True)
        cen = (M["m10"] / M["m00"], M["m01"] / M["m00"])
        fe = cv2.erode(f, np.ones((13, 13), np.uint8))
        sm = cv2.GaussianBlur(g, (0, 0), 1.2).astype(float); sm[fe == 0] = 255
        yy, xx = np.unravel_index(np.argmin(sm), sm.shape)
        wgt = (255 - sm[yy - 8:yy + 9, xx - 8:xx + 9]) ** 2
        mx = (wgt * np.arange(xx - 8, xx + 9)[None, :]).sum() / wgt.sum()
        my = (wgt * np.arange(yy - 8, yy + 9)[:, None]).sum() / wgt.sum()
        fill = float(np.median(g[fe > 0]))
        contrast = fill - sm.min()
        dx, dy = mx - cen[0], my - cen[1]
        err = mm_distance(cen, (mx, my))
        flag = "" if contrast > 20 else "  (WEAK mark, check by eye)"
        print(f"{name:16s} center ({cen[0]:.1f},{cen[1]:.1f})  mark ({mx:.1f},{my:.1f})  dx {dx:+.1f}  dy {dy:+.1f} px   error {err:.2f} mm{flag}")
        rows.append([time.strftime("%Y-%m-%d %H:%M:%S"), label or "", name, round(cen[0], 1), round(cen[1], 1),
                     round(mx, 1), round(my, 1), round(dx, 2), round(dy, 2), round(err, 3), round(contrast, 1)])
    if label and rows:
        os.makedirs("results", exist_ok=True)
        path = os.path.join("results", "trials.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            wr = csv.writer(fh)
            if new:
                wr.writerow(["time", "label", "shape", "cx", "cy", "mark_x", "mark_y", "dx_px", "dy_px", "error_mm", "contrast"])
            wr.writerows(rows)
        print("saved to", path)

main()
