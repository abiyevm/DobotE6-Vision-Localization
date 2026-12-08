"""One full automatic trial.
   python run_trial.py red        (or green / blue)
Steps: photo -> find the shape -> pixel to mm -> robot touches the center -> robot parks ->
second photo -> measure the error -> save to results\\trials.csv
Also saves, for every trial, the before/after photos and a figure into results\\photos\\ and logs the times.
Offline test with two photos (no robot):  python run_trial.py green --photos before.png after.png
Needs in this folder: capture.py, move_to.py, mapping.py, mapping.json, roi.json, park.json (optional)."""
import csv, json, os, subprocess, sys, time
import cv2, numpy as np
from mapping import load_mapping, pixel_to_robot

COLORS = {
    "red":   ("circle",    [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))]),
    "green": ("rectangle", [((40, 60, 40), (85, 255, 255))]),
    "blue":  ("triangle",  [((95, 60, 40), (135, 255, 255))]),
}
MIN_AREA = 800
PRINTED = {"red": (963.2, 195.2), "green": (1118.3, 400.2), "blue": (982.1, 578.5)}   # the shapes printed on the sheet (camera is fixed)
LIMITS = (-130, 150, -370, -170)           # X min, X max, Y min, Y max (calibrated sheet area, mm)
FRAME = os.path.join("captures", "frame_0.png")

def photo(save_as=None):
    t0 = time.time()
    subprocess.run([sys.executable, "capture.py"], check=True)
    if not os.path.exists(FRAME) or os.path.getmtime(FRAME) < t0 - 1:
        sys.exit("capture.py did not save a new frame_0.png")
    img = cv2.imread(FRAME)
    if save_as:
        cv2.imwrite(save_as, img)
    return img

def classify(c):
    area, per = cv2.contourArea(c), cv2.arcLength(c, True)
    circ = 4 * np.pi * area / (per * per)
    n = len(cv2.approxPolyDP(c, 0.03 * per, True))
    if circ > 0.85:
        return "circle"
    return {3: "triangle", 4: "rectangle"}.get(n, f"{n}-corner shape")

def blobs(img, color, roi):
    x0, y0, w, h = roi
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = np.zeros(g.shape, np.uint8)
    for lo, hi in COLORS[color][1]:
        m |= cv2.inRange(hsv, lo, hi)
    box = np.zeros_like(m); box[y0:y0 + h, x0:x0 + w] = m[y0:y0 + h, x0:x0 + w]
    m = cv2.morphologyEx(box, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < MIN_AREA:
            continue
        f = np.zeros(g.shape, np.uint8); cv2.drawContours(f, [c], -1, 255, -1)
        M = cv2.moments(f, binaryImage=True)
        cen = (M["m10"] / M["m00"], M["m01"] / M["m00"])
        fe = cv2.erode(f, np.ones((13, 13), np.uint8))
        fill = float(np.median(g[fe > 0]))
        marked = float(fill - cv2.GaussianBlur(g, (0, 0), 1.2)[fe > 0].min()) > 35   # already has an ink dot
        px, py = PRINTED[color]
        printed = float(np.hypot(cen[0] - px, cen[1] - py)) < 25
        out.append(dict(c=c, cen=cen, area=cv2.contourArea(c), marked=marked, printed=printed, shape=classify(c), mask=fe))
    return out

def pick(img, color, roi):
    bl = blobs(img, color, roi)
    if not bl:
        sys.exit(f"No {color} shape found. Check roi.json and the light.")
    bl.sort(key=lambda b: (b["printed"], b["marked"], -b["area"]))   # prefer a cut-out, then one without an ink dot
    if len(bl) > 1:
        print(f"{len(bl)} {color} shapes found: using the {'cut-out' if not bl[0]['printed'] else 'printed one'} at ({bl[0]['cen'][0]:.0f}, {bl[0]['cen'][1]:.0f}).")
    return bl[0]

def mm_distance(m, p, q):
    a, b = pixel_to_robot(m, *p), pixel_to_robot(m, *q)
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))

def find_mark(before, after, blob_after):
    """New dark spot = where the shape got darker between the two photos (works for tiny dots)."""
    gb = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (0, 0), 0.5).astype(float)
    ga = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (0, 0), 0.5).astype(float)
    d = np.clip(gb - ga, 0, None); d[blob_after["mask"] == 0] = 0
    if d.max() < 14:
        return None, d.max()
    yy, xx = np.unravel_index(np.argmax(d), d.shape)
    sub = d[yy - 4:yy + 5, xx - 4:xx + 5] ** 2
    mx = (sub * np.arange(xx - 4, xx + 5)[None, :]).sum() / sub.sum()
    my = (sub * np.arange(yy - 4, yy + 5)[:, None]).sum() / sub.sum()
    return (mx, my), float(d.max())


PHOTO_DIR = os.path.join("results", "photos")

def make_figure(before, after, roi, cen, mark, title, path):
    """Figure for the thesis: (a) before, (b) after, (c) 6x zoom with detected center (+) and mark (circle)."""
    x0, y0, w, h = roi
    ca = after.copy()
    cv2.circle(ca, (int(round(cen[0])), int(round(cen[1]))), 38, (0, 255, 255), 2)
    pa = cv2.resize(before[y0:y0 + h, x0:x0 + w], None, fx=0.8, fy=0.8)
    pb = cv2.resize(ca[y0:y0 + h, x0:x0 + w], None, fx=0.8, fy=0.8)
    z = 80
    zx, zy = int(round(cen[0])), int(round(cen[1]))
    zi = after[max(zy - z // 2, 0):zy + z // 2, max(zx - z // 2, 0):zx + z // 2]
    s = pa.shape[0] / zi.shape[0]
    zi = cv2.resize(zi, (int(zi.shape[1] * s), pa.shape[0]), interpolation=cv2.INTER_CUBIC)
    ox, oy = max(zx - z // 2, 0), max(zy - z // 2, 0)
    cv2.drawMarker(zi, (int((cen[0] - ox) * s), int((cen[1] - oy) * s)), (0, 255, 255), cv2.MARKER_CROSS, 36, 2)
    if mark is not None:
        cv2.circle(zi, (int((mark[0] - ox) * s), int((mark[1] - oy) * s)), 22, (0, 0, 255), 2)
    gap = np.full((pa.shape[0], 12, 3), 255, np.uint8)
    row = np.hstack([pa, gap, pb, gap, zi])
    bar = np.full((44, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(path, np.vstack([bar, row]))

def log(row):
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "trials.csv")
    cols = ["time", "label", "shape", "cx", "cy", "mark_x", "mark_y", "dx_px", "dy_px", "error_mm", "contrast",
            "vision_ms", "total_s", "photos"]
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as fh:
            rd = csv.DictReader(fh)
            if rd.fieldnames != cols:          # old file with fewer columns: keep the old rows, add empty cells
                rows = list(rd)
        if rows:
            with open(path, "w", newline="") as fh:
                wr = csv.writer(fh); wr.writerow(cols)
                for r in rows:
                    wr.writerow([r.get(k, "") for k in cols])
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(cols)
        wr.writerow([row.get(k, "") for k in cols])
    print("saved to", path)
    col = str(row.get("label", "")).split("-")[0]
    with open(path, newline="") as fh:
        n = sum(1 for r in csv.DictReader(fh) if str(r["label"]).startswith(col + "-"))
    print(f"Trials so far for {col}: {n} (goal: 10 per shape)")

def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COLORS:
        sys.exit(__doc__)
    color = sys.argv[1]
    expected = COLORS[color][0]
    roi = json.load(open("roi.json"))
    m = load_mapping()
    offline = "--photos" in sys.argv
    t_start = time.perf_counter()
    before = cv2.imread(sys.argv[sys.argv.index("--photos") + 1]) if offline else photo()
    t_v0 = time.perf_counter()
    b = pick(before, color, roi)
    u, v = b["cen"]
    X, Y = pixel_to_robot(m, u, v)
    vision_ms = (time.perf_counter() - t_v0) * 1000
    ok = b["shape"] == expected
    print(f"Found {color} {b['shape']} (expected {expected}: {'OK' if ok else 'WRONG'})  center ({u:.1f},{v:.1f}) px  ->  X {X:.2f}  Y {Y:.2f} mm")
    if not (LIMITS[0] <= X <= LIMITS[1] and LIMITS[2] <= Y <= LIMITS[3]):
        sys.exit("Target is outside the calibrated sheet area. Move the shape inside the 4 corner dots.")
    if offline:
        after = cv2.imread(sys.argv[sys.argv.index("--photos") + 2])
    else:
        if input("Hand near the red button? type yes to touch: ").strip().lower() != "yes":
            sys.exit("Cancelled.")
        r = subprocess.run([sys.executable, "move_to.py", f"{X:.2f}", f"{Y:.2f}", "touch"], input="yes\n", text=True)
        if r.returncode != 0:
            sys.exit("The robot move failed. Read the lines above.")
        after = photo()
    a = pick(after, color, roi) if not offline else None
    if offline:
        bl = blobs(after, color, roi)
        a = min(bl, key=lambda t: np.hypot(t["cen"][0] - u, t["cen"][1] - v))
    shift = float(np.hypot(a["cen"][0] - u, a["cen"][1] - v))
    if shift > 2.0:
        sys.exit(f"STOP: the shape moved {shift:.1f} px between the photos (camera or sheet moved). Result is unreliable and NOT saved. Fix the camera, calibrate again, repeat the trial.")
    mark, contrast = find_mark(before, after, a)
    if mark is None:
        print(f"No new ink dot found (contrast {contrast:.0f}). Did the marker touch the paper?")
        return
    dx, dy = mark[0] - a["cen"][0], mark[1] - a["cen"][1]
    err = mm_distance(m, a["cen"], mark)
    total_s = "" if offline else round(time.perf_counter() - t_start, 1)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(PHOTO_DIR, exist_ok=True)
    base = os.path.join(PHOTO_DIR, f"{stamp}_{color}")
    cv2.imwrite(base + "_before.png", before)
    cv2.imwrite(base + "_after.png", after)
    make_figure(before, after, roi, a["cen"], mark, f"{color} {b['shape']}: error {err:.2f} mm", base + "_figure.png")
    print(f"\nRESULT  dx {dx:+.1f} px  dy {dy:+.1f} px   ERROR = {err:.2f} mm   (recognition: {'OK' if ok else 'WRONG'})")
    print(f"vision time {vision_ms:.0f} ms" + ("" if offline else f", whole trial {total_s} s"))
    print("photos and figure saved as", base + "_*.png")
    log(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), label=f"{color}-{'OK' if ok else 'WRONGSHAPE'}", shape=b["shape"],
             cx=round(a["cen"][0], 1), cy=round(a["cen"][1], 1), mark_x=round(mark[0], 1), mark_y=round(mark[1], 1),
             dx_px=round(dx, 2), dy_px=round(dy, 2), error_mm=round(err, 3), contrast=round(contrast, 1),
             vision_ms=round(vision_ms), total_s=total_s, photos=os.path.basename(base)))

main()
