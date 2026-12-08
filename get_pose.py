import re, socket

ROBOT_IP = "192.168.5.2"  
PORT = 29999              
TOOL = 2
USER = 0

s = socket.create_connection((ROBOT_IP, PORT), timeout=30)

def cmd(text):
    s.sendall((text + "\n").encode())
    return s.recv(4096).decode(errors="replace").strip()

print("connected to", ROBOT_IP)
print("ClearError ->", cmd("ClearError()"))
print("User ->", cmd(f"User({USER})"))
print("Tool ->", cmd(f"Tool({TOOL})"))
print("Slow speed ->", cmd("SpeedFactor(10)"))

n = 0
while True:
    t = input("\n[Enter]=read position, p=power on, e=enable, d=drag on, f=drag off, x=disable, q=quit: ").strip().lower()
    if t == "q":
        break
    elif t == "p":
        print("Powering on, please wait...")
        print(cmd("PowerOn()"))
    elif t == "e":
        print(cmd("EnableRobot()"))
    elif t == "d":
        print(cmd("StartDrag()"))
    elif t == "f":
        print(cmd("StopDrag()"))
    elif t == "x":
        print(cmd("DisableRobot()"))
    else:
        reply = cmd("GetPose()")
        m = re.search(r"\{([^}]*)\}", reply)
        if not m:
            print("Could not read pose. Raw reply:", reply)
            continue
        v = [float(x) for x in m.group(1).split(",")]
        n += 1
        print(f"P{n}: X = {v[0]:.2f}  Y = {v[1]:.2f}   (Z = {v[2]:.2f})   raw: {reply}")
        with open("robot_dots.txt", "a") as f:
            f.write(f"P{n} {v[0]:.2f} {v[1]:.2f}\n")
s.close()
