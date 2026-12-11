import cv2, time, sys
url = sys.argv[1]
cap = cv2.VideoCapture(url)
if not cap.isOpened():
    sys.exit(f"Could not open {url}")
n, t0 = 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        print("no frame"); break
    n += 1
    if n % 30 == 0:
        print(f"{n/(time.time()-t0):.1f} FPS, {frame.shape}")
