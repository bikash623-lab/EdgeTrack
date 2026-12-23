""" Multi Object tracker: Kalman prediction + IoU matching + ID lifecycle"""

import numpy as np 
from kalman import box_tracker
from postprocess import compute_IoU

def xyxy_to_cxcywh(b): # convert corner coordinate to center and size
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2, x2 - x1, y2 - y1])

def cxcywh_to_xyxy(s): # this convert back to xyxy
    cx, cy, w, h = s[0], s[1], max(s[2], 1), max(s[3], 1) # keep size positive
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])

class Track(object):
    """One object: it's kalman filter plus bookkeeping"""
    
    def __init__(self, track_id, box, class_id, score):
        cx, cy, w, h = xyxy_to_cxcywh(box)
        self.id = track_id
        self.kf = box_tracker(cx, cy, w, h)
        self.class_id = class_id
        self.score = score
        self.hits = 1   # how many frames it was really detected
        self.missed = 0 # frames in a row without a detection
        
    def predict(self):
        self.kf.predict()
        return cxcywh_to_xyxy(self.kf.x[:4]) 
    
    def update(self, box, class_id, score):
        self.kf.update(xyxy_to_cxcywh(box))
        self.class_id = class_id
        self.score = score
        self.hits += 1
        self.missed = 0
    
    def box(self):
        return cxcywh_to_xyxy(self.kf.x[:4])
    


class Tracker(object):
    def __init__(self, iou_threshold=0.3, max_missed=15, min_hits=3):
        self.iou_threshold = iou_threshold  # min overlap to call it "same object"
        self.max_missed = max_missed    # frames an unseen track survives
        self.min_hits = min_hits        # detection before and ID is shown
        self.tracks = []
        self.next_id = 1
    
    def update(self, boxes, scores, class_ids):
        boxes = [np.asarray(b, dtype=float) for b in boxes]
        
        # 1. PREDICT: every track guesses where its object is now
        predicted = [t.predict() for t in self.tracks] 
        
        # 2. MATCH: pair predicted boxes with detection by IoU (best pairs first,
        #  only same class, each box used one)
        pairs = []
        for ti, pb in enumerate(predicted):
            for di, db in enumerate(boxes):
                if self.tracks[ti].class_ids != class_ids[di]:
                    continue
                iou = compute_IoU(pb, db)
                if iou >= self.iou_threshold:
                    pairs.append(())    