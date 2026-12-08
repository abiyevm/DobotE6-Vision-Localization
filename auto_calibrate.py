"""AUTOMATIC calibration: the robot touches 9 known points on the white paper, one photo,
the script finds the 9 ink dots and builds mapping.json (pixel -> robot mm). No hand guiding.
   python auto_calibrate.py
Offline test (no robot):  python auto_calibrate.py --photos before.png after.png
Before you start: paper taped down, camera fixed, robot enabled (green ring) and PARKED,
black marker, mapping.json present (the old one is only used to pick safe touch points)."""
import json, os, shutil, socket, subprocess, sys, time
import cv2, numpy as np
from mapping import load_mapping, apply, fit, save_mapping

IP, PORT = "192.168.5.2", 29999
RX, RY, RZ = -175.97, -5.47, 163.71
Z_TABLE, Z_HOVER = -10.5, 29.5
V_FAST, V_SLOW = 60, 15
LIMITS = (-130, 150, -370, -170)
FRAME = os.path.join("captures", "frame_0.png")

# 9 touch points, in PIXELS of the current photo: all on white paper, away from shapes and from the P1-P5 dots
PIX_TARGETS = [(880, 125), (1245, 150), (1130, 235), (860, 305), (1240, 305),
               (860, 520), (1130, 525), (1240, 600), (1090, 680)]

def photo():
    t0 = time.time()
    subprocess.run([sys.executable, "capture.py"], check=True)
    if not os.path.exists(FRAME) or os.path.getmtime(FRAME) < t0 - 1:
        sys.exit("capture.py did not save a new frame_0.png")
    return cv2.imread(FRAME)

# ---------------- robot -----------------
def ask(s, cmd, quiet=True):
    s.settimeout(30); s.sendall((cmd + "\n").encode()); data = b""
    while b";" not in data:
        data += s.recv(4096)
    r = data.decode(errors="ignore").strip()
    if not quiet:
        print(f"{cmd[:50]:50s} -> {r}")
    return r

def code(r):
    try: return int(r.split(",")[0])
    except ValueError: return None

def vals(r):
    return [float(v) for v in r.split("{")[1].split("}")[0].split(",")[:6]]

def go(s, x, y, z, v=V_FAST, joint=False):
    r = ask(s, f"{'MovJ' if joint else 'MovL'}(pose={{{x:.2f},{y:.2f},{z:.2f},{RX},{RY},{RZ}}},user=0,tool=2,v={v})")
    if code(r) != 0:
        for c in ("GetErrorID()", "RobotMode()", "GetPose()"):
            print(ask(s, c, False))
        sys.exit("Move refused. Robot enabled? (get_pose.py: p, e). Nothing else was moved.")
    t0, ok = time.time(), 0
    while time.time() - t0 < 60:
        time.sleep(0.4)
        p = vals(ask(s, "GetPose()"))
        ok = ok + 1 if abs(p[0]-x) < 0.6 and abs(p[1]-y) < 0.6 and abs(p[2]-z) < 0.6 else 0
        if ok >= 3:
            return
    sys.exit("Robot did not arrive. Stopped.")

def park(s):
    if not os.path.exists("park.json"):
        print("No park.json: the arm stays above the sheet. The photo will be blocked!"); return
    j = json.load(open("park.json"))
    r = ask(s, "MovJ(joint={%s},v=%d)" % (",".join(f"{a:.3f}" for a in j), V_FAST))
    if code(r) != 0:
        sys.exit("Park move refused.")
    t0, ok = time.time(), 0
    while time.time() - t0 < 60:
        time.sleep(0.4)
        cur = vals(ask(s, "GetAngle()"))
        ok = ok + 1 if max(abs(a - b) for a, b in zip(cur, j)) < 0.5 else 0
        if ok >= 3:
            return

def touch_all(points):
    s = socket.create_connection((IP, PORT), timeout=10)
    for c in ("ClearError()", "User(0)", "Tool(2)", "SpeedFactor(50)"):
        if code(ask(s, c, False)) != 0:
            sys.exit("Startup command failed. Enable the robot first (get_pose.py: p, e).")
    for i, (x, y) in enumerate(points, 1):
        print(f"touch {i}/{len(points)}  X {x:.2f}  Y {y:.2f}")
        go(s, x, y, Z_HOVER, joint=(i == 1))
        go(s, x, y, Z_TABLE + 8, V_SLOW)
        go(s, x, y, Z_TABLE, V_SLOW)
        time.sleep(0.8)
        go(s, x, y, Z_HOVER)
    park(s)
    time.sleep(1.0)

# ---------------- vision -----------------
def find_dots(before, after):
    gb = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    ga = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    d = np.clip(gb - ga, 0, None)
    m = (d > 40).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    dots = []
    for i in range(1, n):
        if not (4 <= st[i][4] <= 600):
            continue
        x0, y0, w, h = st[i][:4]
        sub = d[y0:y0 + h, x0:x0 + w] * (lab[y0:y0 + h, x0:x0 + w] == i)
        ys, xs = np.mgrid[y0:y0 + h, x0:x0 + w]
        dots.append(((sub * xs).sum() / sub.sum(), (sub * ys).sum() / sub.sum()))
    return np.array(dots)

def match(pred, dots):
    t = np.zeros(2)
    for _ in range(4):
        idx = [int(np.argmin(np.linalg.norm(dots - (p + t), axis=1))) for p in pred]
        t = np.median(np.array([dots[j] - p for j, p in zip(idx, pred)]), axis=0)
    idx = [int(np.argmin(np.linalg.norm(dots - (p + t), axis=1))) for p in pred]
    if len(set(idx)) != len(pred):
        sys.exit("Could not match the dots to the touch points one-to-one. Send me the two photos.")
    worst = max(np.linalg.norm(dots[j] - (p + t)) for j, p in zip(idx, pred))
    return [dots[j] for j in idx], t, worst

def main():
    offline = "--photos" in sys.argv
    old = load_mapping()["matrix"]
    inv = np.linalg.inv(np.asarray(old))
    rob = [apply(old, u, v) for u, v in PIX_TARGETS]
    for (x, y) in rob:
        if not (LIMITS[0] <= x <= LIMITS[1] and LIMITS[2] <= y <= LIMITS[3]):
            sys.exit(f"Touch point X {x:.1f} Y {y:.1f} is outside the safe area. Send me this message.")
    print("Touch points (robot mm):")
    for i, (x, y) in enumerate(rob, 1):
        print(f"  {i}: X {x:7.2f}  Y {y:8.2f}")
    if offline:
        i0 = sys.argv.index("--photos"); before = cv2.imread(sys.argv[i0 + 1]); after = cv2.imread(sys.argv[i0 + 2])
    else:
        print("\nCheck: arm parked and not covering the sheet, paper taped, camera fixed, black marker.")
        before = photo(); cv2.imwrite(os.path.join("captures", "autocal_before.png"), before)
        if input("Hand near the red button? type yes to start touching 9 points: ").strip().lower() != "yes":
            sys.exit("Cancelled.")
        touch_all(rob)
        after = photo(); cv2.imwrite(os.path.join("captures", "autocal_after.png"), after)
    dots = find_dots(before, after)
    print(f"\nFound {len(dots)} new ink dots (expected {len(rob)}).")
    if len(dots) < len(rob):
        sys.exit("Fewer dots than touch points. Is the marker black and touching? Send me autocal_before.png and autocal_after.png.")
    pred = np.array([apply(inv, x, y) for x, y in rob])
    matched, t, worst = match(pred, dots)
    print(f"Old mapping vs reality: the paper/camera is shifted by about ({t[0]:+.1f}, {t[1]:+.1f}) px = {np.hypot(*t)*0.4238:.1f} mm")
    if worst > 25:
        sys.exit(f"A dot is {worst:.0f} px from where it should be. Not building a mapping. Send me the two photos.")
    pix = np.array(matched); R = np.array(rob)
    M = fit(pix, R)
    res = [np.hypot(*(np.array(apply(M, u, v)) - r)) for (u, v), r in zip(pix, R)]
    loo = []
    for i in range(len(pix)):                          # leave one out: predict a dot the fit never saw
        keep = [j for j in range(len(pix)) if j != i]
        Mi = fit(pix[keep], R[keep])
        loo.append(np.hypot(*(np.array(apply(Mi, *pix[i])) - R[i])))
    print("\nFit error per dot (mm):", [round(float(e), 2) for e in res])
    print(f"Leave-one-out error (honest): mean {np.mean(loo):.2f} mm   max {np.max(loo):.2f} mm")
    if offline:
        print("(offline test: mapping.json NOT written)"); return
    if os.path.exists("mapping.json"):
        shutil.copy("mapping.json", "mapping_old.json")
    save_mapping(M, pix, R)
    print("Saved mapping.json (old one kept as mapping_old.json)")

main()
