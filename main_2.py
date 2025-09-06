import numpy as np
import cv2 as cv
from helper import *
import matplotlib.pyplot as plt

def disk(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (int(r * 2 + 1), int(r * 2 + 1)))

img = cv.imread('eye.png', cv.IMREAD_GRAYSCALE)
M, N = img.shape
cv.imshow('Image', img)
cv.imwrite('vessels.png', img)
cv.waitKey(0)

disk3 = disk(3)
post_erode = grayscale_erode(img, disk3)
cv.imwrite('eye_erode.png', post_erode)
post_dilate = grayscale_dilate(img, disk3)
cv.imwrite('eye_dilate.png', post_dilate)
post_open = grayscale_open(img, disk3)
cv.imwrite('eye_open.png', post_open)
post_close = grayscale_close(img, disk3)
cv.imwrite('eye_close.png', post_close)

img = cv.GaussianBlur(img, (5, 5), 1.6)
th = cv.morphologyEx(img, cv.MORPH_TOPHAT, disk(2))

r = 4
bo = cv.morphologyEx(img, cv.MORPH_BLACKHAT, disk(r))
bo = contrast(gamma(bo, 2))
cv.imwrite(f'vessels_{r}.png', bo)

mask = cv.morphologyEx(img, cv.MORPH_BLACKHAT, disk(r+5))
bom = bo
for _ in range(4):
    bom = cv.morphologyEx(bo, cv.MORPH_DILATE, disk(2))
    bom = np.where(mask < bom, mask, bom)

vessels_img = cv.morphologyEx(bom, cv.MORPH_OPEN, disk(1)).astype(np.float64)
mn = np.mean(vessels_img)

v_img_2 = contrast(np.where(vessels_img < 2 * mn, vessels_img / 3, vessels_img * 3))
v_img_2 = cv.GaussianBlur(v_img_2, (9, 9), 1.5)
cv.imwrite(f'vessels2_{r}.png', quantize(v_img_2))

radii = range(1, 20)
areas = []
bo2 = cv.imread('vessels2_4.png', cv.IMREAD_GRAYSCALE)

for r in radii:
    disk = np.zeros((2 * r + 1, 2 * r + 1))
    cv.circle(disk, (r+1, r+1), r, (255), -1)
    closed = cv.morphologyEx(bo2, cv.MORPH_OPEN, disk.astype(np.uint8))
    area = np.sum(closed) / 255
    areas.append(area)

plt.plot(radii, areas, marker='o')
plt.xlabel("Structuring Element Radius")
plt.ylabel("Area after Opening")
plt.title("Granulometry Analysis of Vessel Thickness")
plt.show()

radii = range(20)
areas = []
area_orig = np.sum(bo2) / 255

for r in radii:
    disk = np.zeros((2 * r + 1, 2 * r + 1))
    cv.circle(disk, (r+1, r+1), r, (255), -1)
    closed = cv.morphologyEx(bo2, cv.MORPH_OPEN, disk.astype(np.uint8))
    area = np.sum(closed) / 255
    areas.append(area_orig - area)
    area_orig = area
    

plt.plot(radii, areas, marker='o')
plt.xlabel("Structuring Element Radius")
plt.ylabel("Diference of Surface Areas")
plt.title("Granulometry Analysis of Vessel Thickness")
plt.show()

cv.destroyAllWindows()