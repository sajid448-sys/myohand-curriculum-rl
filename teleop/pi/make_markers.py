import cv2, numpy as np
from PIL import Image
DPI = 300
mm = lambda x: int(round(x / 25.4 * DPI))
sheet = np.full((mm(297), mm(210)), 255, np.uint8)   # A4
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
y = mm(20)
for size in (20, 25, 30):                 # three sizes to test
    for i, mid in enumerate((0, 1, 2)):   # thumb, index, hand
        m = cv2.aruco.generateImageMarker(d, mid, mm(size))
        x = mm(20) + i * mm(size + 25)
        sheet[y:y+mm(size), x:x+mm(size)] = m
        cv2.putText(sheet, f"ID{mid} {size}mm", (x, y+mm(size)+mm(6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
    y += mm(size + 20)
cv2.line(sheet, (mm(20), y), (mm(120), y), 0, 6)          # scale check
cv2.putText(sheet, "this line = 100 mm", (mm(20), y+mm(8)),
            cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 3)
Image.fromarray(sheet).save("print/markers_A4.pdf", resolution=DPI)

sq, cols, rows = 120, 10, 7                # 9x6 inner corners
cb = np.full((rows*sq + 2*sq, cols*sq + 2*sq), 255, np.uint8)
for r in range(rows):
    for c in range(cols):
        if (r + c) % 2 == 0:
            cb[sq+r*sq:sq+(r+1)*sq, sq+c*sq:sq+(c+1)*sq] = 0
cv2.imwrite("print/checkerboard_9x6.png", cb)
print("done: print/markers_A4.pdf, print/checkerboard_9x6.png")
