import cv2
import numpy as np

img = cv2.imread("img.jpg")
g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
g = cv2.GaussianBlur(g, (3, 3), 0)
h = cv2.cornerHarris(np.float32(g), 2, 3, 0.04)
h = cv2.dilate(h, None)
mask = h > 0.01 * h.max()
hy, hx = np.where(mask)

himg = img.copy()
for x, y in zip(hx, hy):
    cv2.circle(himg, (int(x), int(y)), 2, (0, 255, 255), -1)

simg = img.copy()
pts = cv2.goodFeaturesToTrack(g, maxCorners=200, qualityLevel=0.01, minDistance=10)
if pts is not None:
    for p in pts.reshape(-1, 2):
        x, y = p
        cv2.circle(simg, (int(x), int(y)), 2, (0, 0, 255), -1)

cv2.imshow("harris", himg)
cv2.imshow("shi-tomasi", simg)
cv2.waitKey(0)