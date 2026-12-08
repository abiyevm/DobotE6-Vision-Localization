"""Shows the state of the robot and tests whether it accepts commands. Does NOT move the robot.
   python robot_status.py
Paste the whole output into the chat."""
import socket, time

IP, PORT = "192.168.5.2", 29999

def ask(s, cmd):
    s.settimeout(15)
    s.sendall((cmd + "\n").encode())
    data = b""
    while b";" not in data:
        chunk = s.recv(4096)
        if not chunk:
            raise ConnectionResetError("the controller closed the connection")
        data += chunk
    reply = data.decode(errors="ignore").strip()
    print(f"{cmd:18s} -> {reply}")
    return reply

s = socket.create_connection((IP, PORT), timeout=10)
print("--- state now ---")
ask(s, "RobotMode()")
ask(s, "GetErrorID()")
ask(s, "User(0)")
print("--- ask the controller for control (TCP mode) ---")
ask(s, "RequestControl()")
time.sleep(1)
ask(s, "RobotMode()")
ask(s, "User(0)")
ask(s, "Tool(2)")
print("--- watch the mode for 10 s ---")
for _ in range(5):
    time.sleep(2)
    ask(s, "RobotMode()")
s.close()
