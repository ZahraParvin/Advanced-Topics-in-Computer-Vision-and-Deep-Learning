import numpy as np

from labels import COLORS


def colored_gt(gt: np.ndarray[np.uint8], original=False):
    colors = COLORS.copy()
    n = 20
    if original:
        colors = colors[1:]
        n -= 1
    img = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
    for id in range(n):
        img[gt==id] = colors[id]
    return img
