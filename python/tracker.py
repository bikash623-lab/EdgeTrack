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

VEHICLE = {2, 3, 5, 7}      # car, motorcycle, bus, track
def same_group(a, b):
    a, b = int(a), int(b)
    return a == b or (a in VEHICLE and b in VEHICLE)


class Track(object):
    """One object: its Kalman filter plus bookkeeping"""
    
    def __init__(self, track_id, box, class_id, score):
        cx, cy, w, h = xyxy_to_cxcywh(box)
        self.id = track_id
        self.kf = box_tracker(cx, cy, w, h)
        self.class_id = class_id
        self.score = score
        self.votes = {int(class_id) : float(score)}     # total score per class seen so far
        self.hits = 1   # how many frames it was really detected
        self.missed = 0 # frames in a row without a detection
        
    def predict(self):
        self.kf.predict()
        return cxcywh_to_xyxy(self.kf.x[:4]) 
    
    def update(self, box, class_id, score):
        self.kf.update(xyxy_to_cxcywh(box))
        c = int(class_id)
        self.votes[c] = self.votes.get(c, 0.0) + float(score)
        self.class_id = max(self.votes, key=self.votes.get)     # label wit the most total score
        self.score = score
        self.hits += 1
        self.missed = 0
    
    def box(self):
        return cxcywh_to_xyxy(self.kf.x[:4])
    


class Tracker(object):
    def __init__(self, iou_threshold=0.3, max_missed=45, min_hits=3, tentative_misses=2):
        self.iou_threshold = iou_threshold  # min overlap to call it "same object"
        self.tentative_misses = tentative_misses   # misses a not-yet-confirmed track may have
        self.max_missed = max_missed    # frames an unseen track survives
        self.min_hits = min_hits        # detections before an ID is shown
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
                if not same_group(self.tracks[ti].class_id, class_ids[di]):
                    continue
                iou = compute_IoU(pb, db)
                if iou >= self.iou_threshold:
                    pairs.append((iou, ti, di))    
        pairs.sort(reverse=True)
        
        matched_t, matched_d = set(), set()
        for iou, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            
            # 3. UPDATE: matched track blends the detection into its filter
            self.tracks[ti].update(boxes[di], class_ids[di], scores[di])
        
        # 4a. unmatched tracks: object not seen this frame
        for ti, t in enumerate(self.tracks):
            if ti not in matched_t:
                t.missed += 1
        
        # 4b. unmatched detections: new objects get new tracks (ID is assigned later, when confirmed)
        for di, b in enumerate(boxes):
            if di not in matched_d:
                self.tracks.append(Track(None, b, class_ids[di], scores[di]))
                
        # 5. drop tracks that were gone too long. Unconfirmed tracks (likely a
        #    one-off false detection) go on their first miss, so no ghosts linger.
        kept = []
        for t in self.tracks:
            too_old = t.missed > self.max_missed
            unconfirmed_miss = t.hits < self.min_hits and t.missed > self.tentative_misses
            if too_old or unconfirmed_miss:
                if t.id is not None:
                    print("DROP track", t.id, "class", t.class_id, "hits", t.hits, "missed", t.missed)
            else:
                kept.append(t)
        self.tracks = kept
        
        # 6. report: confirmed tracks that were seen this frame
        out = []
        for t in self.tracks:
            if t.missed == 0 and t.hits >= self.min_hits:
                if t.id is None:                 # first time confirmed: give it a real ID now
                    t.id = self.next_id
                    self.next_id += 1
                b = t.box()
                out.append((t.id, b[0], b[1], b[2], b[3], t.class_id, t.score))
        return out