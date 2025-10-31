# algos/common.py
import numpy as np
import cv2

def ensure_rgb(img):
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    return img

def rgb2bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def to_uint8_rgb(img):
    if img is None:
        return None
    arr = np.nan_to_num(img).astype(np.float32)
    if arr.ndim == 2:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr

def box_filter(src, r):
    k = 2 * r + 1
    return cv2.blur(src, (k, k))
