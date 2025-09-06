import cv2 as cv
import numpy as np
from helper import *

img = cv.imread('ashcroft.png', cv.IMREAD_GRAYSCALE)
M, N = img.shape

img = np.where(img > 160, 0, 1).astype(np.uint8)
cv.imwrite('a.png', img * 255)

disk = np.zeros((20, 20))
cv.circle(disk, (10, 10), 10, (255), -1)

dilated_img = dilate(img, disk)
cv.imwrite('post_dilate.png', dilated_img * 255)

closed_img = close(img, disk)
cv.imwrite('post_close.png', closed_img * 255)

c = cv.imread('c.png', cv.IMREAD_GRAYSCALE) // 255

res = np.zeros((M, N, 3))
res[:,:,2] = img.copy()
res[:, :, :2] = open(img, c).reshape(M, N, 1)
# res[:, :, :2] = cv.morphologyEx(cv.morphologyEx(img, cv.MORPH_ERODE, c.astype(np.uint8)), cv.MORPH_DILATE, c[::-1,::-1]).reshape(M,N,1)
cv.imwrite('c_extract_1.png', res * 255)

c2 = erode(c, np.array([[0,1,0],[1,1,1],[0,1,0]]))

marker = open(img, c2)
# marker = cv.morphologyEx(cv.morphologyEx(img, cv.MORPH_ERODE, c2.astype(np.uint8)), cv.MORPH_DILATE, c2[::-1,::-1])
mask = img
marker = geodesic_dilate(marker, mask)

res = np.zeros((M, N, 3))
res[:,:,2] = img.copy()
res[:, :, :2] = marker.reshape(M, N, 1)
cv.imwrite('c2.png', quantize(c2 * 255))
cv.imwrite('c_extract_2.png', res * 255)

c3 = dilate(c, np.array([[0,1,0],[1,1,1],[0,1,0]]))
c4 = np.where(c2 == 1, 1, np.where(c3 == 0, 0, 0.5))

marker = hit_or_miss(img, c4)
marker = dilate(marker, c)
# marker = cv.morphologyEx(marker, cv.MORPH_DILATE, c[::-1,::-1])
mask = img
marker = geodesic_dilate(marker, mask)

res = np.zeros((M, N, 3))
res[:,:,2] = img.copy()
res[:, :, :2] = marker.reshape(M, N, 1)
cv.imwrite('c3.png', quantize(c4 * 255))
cv.imwrite('c_extract_3.png', res * 255)

cv.destroyAllWindows()