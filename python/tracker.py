""" Multi Object tracker: Kalman prediction + IoU matching + ID lifecycle"""

import numpy as np 
from kalman import box_tracker
from postprocess import compute_IoU

def xyxy_to_cxcywh(b): # convert corner coordinate to center and size
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2, x2 - x1, y2 - y1])

def cxcywh_to_xyxy(s): # this convert back to xyxy
    cx, cy, w, h = s[0], s[1], max(s[2], 1), max(s[3], 1)
    