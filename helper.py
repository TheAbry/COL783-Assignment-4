import cv2 as cv
import numpy as np
from tqdm import tqdm

def erode(A, B, pad=1):
    M, N = A.shape
    m, n = B.shape
    m_, n_ = m // 2, n // 2

    A_ = np.pad(1-A, ((m_, m_), (n_, n_)), mode='constant', constant_values=pad)
    ret = np.zeros_like(A)
    
    for i in tqdm(range(M)):
        for j in range(N):
            roi = A_[i:i+m, j:j+n]
            ret[i, j] = np.sum(roi * B) == 0

    return ret

def dilate(A, B,pad=0):
    M, N = A.shape
    m, n = B.shape
    m_, n_ = m // 2, n // 2

    A_ = np.pad(A, ((m_, m_), (n_, n_)), mode='constant', constant_values=pad)
    B_ = B[::-1,::-1]
    ret = np.zeros_like(A)
    
    for i in tqdm(range(M)):
        for j in range(N):
            roi = A_[i:i+m, j:j+n]
            ret[i, j] = np.sum(roi * B_) > 0

    return ret

def open(A, B):
    return dilate(erode(A, B), B)

def close(A, B):
    return erode(dilate(A, B), B)

def hit_or_miss(A, B):
    img1 = erode(A, np.floor(B))
    img2 = erode(1-A, np.floor(1-B), pad=0)
    return img1 * img2

def thin(A, B):
    return (A + (1 - hit_or_miss(A, B))) // 2

def thick(A, B):
    return 1 - (1 - A) * (1 - hit_or_miss(A, B))

def geodesic_dilate(marker, mask, elem=None, iter=10):
    if elem is None:
        elem = np.array([[1,1,1],[1,1,1],[1,1,1]])
    mrk = marker.copy()
    for _ in range(iter):
        # marker = dilate(marker, elem)
        mrk = cv.morphologyEx(mrk, cv.MORPH_DILATE, elem)
        mrk = mrk * mask
    return mrk


def grayscale_erode(A, B, S=None, pad=0):
    M, N = A.shape
    m, n = B.shape
    m_, n_ = m // 2, n // 2

    if not S:
        b = (B.astype(np.float64) - 1) * 255
    else:
        b = np.where(S.astype(np.float64), B.astype(np.float64), -255)

    A_ = np.pad(A, ((m_, m_), (n_, n_)), mode='constant', constant_values=pad)
    ret = np.zeros_like(A).astype(np.float64)
    
    for i in tqdm(range(M)):
        for j in range(N):
            roi = A_[i:i+m, j:j+n]
            ret[i, j] = np.min(roi - b)

    return np.clip(ret, 0, 255)

def grayscale_dilate(A, B, S=None, pad=0):
    M, N = A.shape
    m, n = B.shape
    m_, n_ = m // 2, n // 2

    if not S:
        b = ((B.astype(np.float64) - 1) * 255)[::-1, ::-1]
    else:
        b = np.where(S.astype(np.float64), B.astype(np.float64), -255)[::-1, ::-1]

    A_ = np.pad(A, ((m_, m_), (n_, n_)), mode='constant', constant_values=pad)
    ret = np.zeros_like(A, dtype=np.float64)
    
    for i in tqdm(range(M)):
        for j in range(N):
            roi = A_[i:i+m, j:j+n]
            ret[i, j] = np.max(roi + b)

    return np.clip(ret, 0, 255)

def grayscale_open(A, B, S=None):
    return grayscale_dilate(grayscale_erode(A, B, S), B, S)

def grayscale_close(A, B, S=None):
    return grayscale_erode(grayscale_dilate(A, B, S), B, S)

def quantize(img):
    return np.clip(np.round(img), 0, 255).astype(np.uint8)

def contrast(img):
    f_img = img.astype(np.float64)
    mn = np.min(f_img)
    mx = np.max(f_img)

    return 255 * (f_img - mn) / (mx - mn)

def gamma(img, ex=2.2):
    return ((img / 255) ** ex) * 255