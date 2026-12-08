"""Let the ROBOT go to a point (robot mm). Default = hover 40 mm above the table (no touching).
   python move_to.py -63.75 -313.98            -> hover above the point
   python move_to.py -63.75 -313.98 touch      -> go down and touch (marker tip on paper)
   python move_to.py save_park                 -> remember the CURRENT arm position as the park position
   python move_to.py park                      -> go to the park position (out of the camera's view)
After every touch the robot goes to the park position automatically, if park.json exists.
Keep your hand near the red emergency button. Robot must already be powered on + enabled."""
import json, os, socket, sys, time

PARK_FILE = "park.json"

IP, PORT = "192.168.5.2", 29999
RX, RY, RZ = -175.97, -5.47, 163.71      # marker pointing down (from my P5 reading)
Z_TABLE = -11.3                           # a little below the paper (-10.5) so the marker really leaves a dot
Z_HOVER = Z_TABLE + 40                    # 40 mm above the table
SPEED_FAST = 60                           # percent, for moves high above the table
SPEED_SLOW = 15                           # percent, for the last 3 cm near the paper

def ask(sock, cmd, quiet=False):
    sock.settimeout(30)
    sock.sendall((cmd + "\n").encode())
    data = b""
    while b";" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionResetError("the controller closed the connection")
        data += chunk
    reply = data.decode(errors="ignore").strip()
    if not quiet:
        print(f"{cmd[:60]:60s} -> {reply}")
    return reply

def code(reply):
    try:
        return int(reply.split(",")[0])
    except ValueError:
        return None

def pose(sock):
    r = ask(sock, "GetPose()", quiet=True)
    vals = r.split("{")[1].split("}")[0].split(",")
    return [float(v) for v in vals[:6]]

if len(sys.argv) < 2:
    sys.exit(__doc__)
cmd = sys.argv[1]
s = socket.create_connection((IP, PORT), timeout=10)

def user_ok():
    """True if the robot answers User(0) with 0. Reconnects if the controller closed the connection."""
    global s
    try:
        return code(ask(s, "User(0)", quiet=True)) == 0
    except (OSError, socket.timeout):
        try:
            s.close()
        except OSError:
            pass
        time.sleep(2)
        try:
            s = socket.create_connection((IP, PORT), timeout=10)
        except OSError:
            pass
        return False

def ensure_ready():
    """If the robot is switched on but disabled (User(0) is refused), enable it and wait until it answers."""
    global s
    if user_ok():
        return
    print("Robot is not ready (User(0) refused). Enabling it now, please wait...")
    try:
        ask(s, "ClearError()")
        ask(s, "EnableRobot()")
    except (OSError, socket.timeout):
        print("The controller closed the connection while enabling; reconnecting...")
        time.sleep(2)
        s = socket.create_connection((IP, PORT), timeout=10)
    t0 = time.time()
    while time.time() - t0 < 40:
        time.sleep(1.5)
        if user_ok():
            print("Robot is ready.")
            time.sleep(1)
            return
    sys.exit("The robot did not become ready. Run robot_status.py and paste the output.")

def joints():
    r = ask(s, "GetAngle()", quiet=True)
    return [float(v) for v in r.split("{")[1].split("}")[0].split(",")[:6]]

def go_park():
    if not os.path.exists(PARK_FILE):
        print("No park.json yet: the arm stays above the sheet. Run: python move_to.py save_park")
        return
    j = json.load(open(PARK_FILE))
    r = ask(s, "MovJ(joint={%s},v=%d)" % (",".join(f"{v:.3f}" for v in j), SPEED_FAST))
    if code(r) != 0:
        sys.exit("Park move was refused. Paste the line above.")
    t0, ok = time.time(), 0
    while time.time() - t0 < 90:
        time.sleep(0.4)
        ok = ok + 1 if max(abs(a - b) for a, b in zip(joints(), j)) < 0.5 else 0
        if ok >= 3:
            break
    print("Parked. The camera view of the sheet should be free.")

if cmd == "save_park":
    j = joints()
    json.dump(j, open(PARK_FILE, "w"))
    sys.exit(f"Saved park position (joint angles): {[round(v, 1) for v in j]}")
if len(sys.argv) < 3 and cmd != "park":
    sys.exit(__doc__)
if cmd == "park":
    ensure_ready()
    for c in ("ClearError()", "User(0)", "Tool(2)", "SpeedFactor(50)"):
        ask(s, c)
    if input("Hand near the red button? type yes to move: ").strip().lower() != "yes":
        sys.exit("Cancelled.")
    go_park()
    sys.exit()
x, y = float(sys.argv[1]), float(sys.argv[2])
touch = len(sys.argv) > 3 and sys.argv[3] == "touch"
if not (-130 <= x <= 150 and -370 <= y <= -170):
    sys.exit("Point is outside the calibrated sheet area. Stopping for safety.")
ensure_ready()
for c in ("ClearError()", "User(0)", "Tool(2)", "SpeedFactor(50)"):
    if code(ask(s, c)) != 0:
        sys.exit("Startup command failed. Fix it first (robot enabled? press p then e in get_pose.py).")

print(f"\nTarget X={x:.2f} Y={y:.2f}  ({'TOUCH' if touch else 'HOVER 40 mm above table'})")
if input("Hand near the red button? type yes to move: ").strip().lower() != "yes":
    sys.exit("Cancelled.")

def diagnose():
    print("\nRobot state:")
    for c in ("GetErrorID()", "RobotMode()", "GetPose()"):
        ask(s, c)

def go(z, v=SPEED_FAST, joint=False):
    # joint=True: joint-space move (safe from any start pose); False: straight line
    name = "MovJ" if joint else "MovL"
    r = ask(s, f"{name}(pose={{{x:.2f},{y:.2f},{z:.2f},{RX},{RY},{RZ}}},user=0,tool=2,v={v})")
    if code(r) != 0:
        diagnose()
        sys.exit("Move was refused. Paste everything above. Then run get_pose.py, press p and e.")
    t0, ok = time.time(), 0
    while time.time() - t0 < 60:             # wait until the robot has arrived
        time.sleep(0.4)
        p = pose(s)
        near = abs(p[0]-x) < 0.6 and abs(p[1]-y) < 0.6 and abs(p[2]-z) < 0.6
        ok = ok + 1 if near else 0
        if ok >= 3:
            return
    diagnose()
    sys.exit("Robot did not arrive. Stopping. Paste everything above.")

go(Z_HOVER, joint=True)
if touch:
    go(Z_TABLE + 8, SPEED_SLOW)   # 8 mm above paper, then the last part slowly
    go(Z_TABLE, SPEED_SLOW)
    time.sleep(1)
print("\nPose now:", [round(v, 2) for v in pose(s)])
if touch:
    go(Z_HOVER)
    print("Lifted back up.")
    go_park()
