def compute_IoU(pred_boxes, target_boxes):
    # Step 1: find the coordinates of the intersection rectangle
    x1_inter = max(pred_boxes[0], target_boxes[0])
    y1_inter = max(pred_boxes[1], target_boxes[1])
    x2_inter = min(pred_boxes[2], target_boxes[2])
    y2_inter = min(pred_boxes[3], target_boxes[3])
    
    # Step 2: compute intersection area(handle no-overlap case)
    inter_width = max(0, x2_inter - x1_inter)
    inter_height = max(0, y2_inter - y1_inter)
    intersection = inter_width * inter_height
    
    
    # Step 3: computer each box's area
    area1 = (pred_boxes[2] - pred_boxes[0]) * (pred_boxes[3] - pred_boxes[1])
    area2 = (target_boxes[2] - target_boxes[0]) * (target_boxes[3] - target_boxes[1])
    
    # Step 4: union = both area minus the  double-counted overlap
    union = area1 + area2 - intersection
    
    # Step 5: avoid divide by zero
    if union == 0:
        return 0.0
    return intersection/union


def iou_matrix(a, b):
    """IoU of every box in a (N,4) with every box in b (M,4) -> (N, M). xyxy boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)

# pred_boxes = [11,10,50,51]
# target_boxes = [10,10,50,50]
# print(compute_IoU(pred_boxes, target_boxes))


def nms(boxes, scores, class_ids, iou_threshold=0.5):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores)
    class_ids = np.asarray(class_ids)

    order = np.argsort(-scores, kind="mergesort")    # best score first; ties keep input order
    keep = []

    while order.size:
        current = order[0]
        keep.append(int(current))
        rest = order[1:]
        if rest.size == 0:
            break
        ious = iou_matrix(boxes[current], boxes[rest])[0]       # current vs ALL the rest at once
        same_class = class_ids[rest] == class_ids[current]
        order = rest[~(same_class & (ious > iou_threshold))]    # drop same-class overlaps
    return keep

# decode

import numpy as np

def decode(output, conf_threshold = 0.5):
    #output has shape(1, 84, 8400)
    preds = output[0].T  #[0] drops the batch dim -> (84, 8400)
    boxes_cxcywh = preds[:, :4] # all rows, first 4 columns: cx, cy, w, h
    class_scores = preds[:, 4:] # all rows, remaining 80 columns: one scores per class
    
    scores = class_scores.max(axis=1)   # best score in each row = the confidence
    class_ids = class_scores.argmax(axis=1) # position of that best score = the class number
    
    mask = scores > conf_threshold  # True/False for each of the 8400 rows
    boxes_cxcywh = boxes_cxcywh[mask] # keep only rows marked true
    scores = scores[mask]
    class_ids = class_ids[mask]
    
    # center- format -> corner-format
    cx, cy = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1]
    w, h = boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    
    return boxes, scores, class_ids
    

def undo_letterbox(boxes, scale, pad_x, pad_y, orig_w, orig_h):
    boxes = boxes.copy()    # don't change the caller's array
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale     # x1, x2: remove side padding, undo the shrink
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) /scale     # y1, y2: remove top padding, undo the shrink
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w) # keep x inside the frame
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h) ## keep y inside the frame
    return boxes
    


def postprocess(output, scale, pad_x, pad_y, orig_w, orig_h,
                conf_threshold= 0.25, iou_threshold=0.30):
    boxes, scores, class_ids = decode(output, conf_threshold) # 1. filter + convert
    if len(boxes) == 0:
        return boxes, scores, class_ids
    
    keep =nms(boxes.tolist(), scores.tolist(), class_ids.tolist(), iou_threshold)   #remove duplicates
    boxes, scores, class_ids = boxes[keep], scores[keep] , class_ids[keep]
    
    boxes = undo_letterbox(boxes, scale, pad_x, pad_y, orig_w, orig_h)
    return boxes, scores, class_ids


if __name__ == "__main__":
    # nms test and fake data decode test go here
    boxes = [(10,10,50,50), (12,12,52,52), (100,100,150,150)]
    scores = [0.9, 0.75, 0.6]
    print("Test 1:", nms(boxes, scores, [0, 0, 1], iou_threshold=0.5))
    
    fake = np.zeros((1, 84, 8400), dtype=np.float32)
    fake[0,0:4, 5] = [320, 240, 100, 60]
    fake[0,4 + 16, 5] = 0.9
    print(decode(fake))
    
    boxes_in = np.array([[100, 200, 300, 400]], dtype=np.float32)
    print(undo_letterbox(boxes_in, scale=0.5, pad_x=0, pad_y=140, orig_w=1280, orig_h=720))
    # expect [[200. 120. 600. 520.]]
