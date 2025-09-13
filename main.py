import cv2,matplotlib.pyplot as scatter
imgOld = cv2.imread("img.jpg")

img = cv2.cvtColor(imgOld, cv2.COLOR_BGR2GRAY)
corners= cv2.goodFeaturesToTrack(img, 30, 0.5, 10, useHarrisDetector=True, k=0.05)
print(corners)
for i, array in corners:
    x = array[0]
    y = array[1]
    scatter.scatter(x, y)
    scatter.show()