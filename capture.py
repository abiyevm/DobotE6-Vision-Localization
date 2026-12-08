import cv2, os

os.makedirs("captures", exist_ok=True)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # try 1 if it shows the laptop camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print("Resolution:", w, "x", h)

n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("SPACE = save, q = quit", frame)
    k = cv2.waitKey(1)
    if k == 32:
        cv2.imwrite(f"captures/frame_{n}.png", frame)
        print("saved", n)
        n += 1
    elif k == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()