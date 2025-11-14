import cv2
import numpy as np
import math
from ultralytics import YOLO
import mediapipe as mp
import time

# ----------------- CONFIG / THRESHOLDS (tune if needed) -----------------
YOLO_MODEL = "yolov8n.pt"   # ultralytics small model (downloads automatically first run)
PERSON_CLASS_ID = 0         # COCO class id for 'person'

# Activity thresholds (based on your calibrated values). These work in FULL-FRAME normalized coords (0..1)
# We compute hip_pixel and then hip_norm = hip_pixel / frame_h to compare.
SIT_HIP_NORM = 0.80        # hip_norm > this => likely sitting (you used ~0.83 earlier)
STAND_HIP_NORM = 0.60      # hip_norm < this => likely standing (tuned to your standing readings)
MOVE_WALK_MIN = 0.003
MOVE_RUN_MIN = 0.015
JUMP_VERTICAL_MIN = 0.050

# Tracking
MAX_TRACK_DIST = 120  # pixels - max distance to consider same person between frames
MAX_MISSING_FRAMES = 12

# -------------------------------------------------------------------------

# Initialize models
yolo = YOLO(YOLO_MODEL)
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.3)

# Simple tracker structure
next_track_id = 0
tracks = {}  # track_id -> dict with keys: bbox (x1,y1,x2,y2), center (x,y), missing, movement_list, vertical_list, prev_hip_y_pixel

def get_center(box):
    x1,y1,x2,y2 = box
    return int((x1+x2)/2), int((y1+y2)/2)

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA); interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0,(boxA[2]-boxA[0])) * max(0,(boxA[3]-boxA[1]))
    boxBArea = max(0,(boxB[2]-boxB[0])) * max(0,(boxB[3]-boxB[1]))
    if boxAArea + boxBArea - interArea == 0: return 0
    return interArea / float(boxAArea + boxBArea - interArea)

def match_detections_to_tracks(detections, frame_w, frame_h):
    """
    detections: list of boxes [x1,y1,x2,y2]
    returns mapping: det_idx -> track_id (or None)
    """
    global next_track_id, tracks
    det_centers = [get_center(b) for b in detections]
    assigned = {}  # det_idx -> track_id

    # build list of candidate distances
    distances = []
    for di, dc in enumerate(det_centers):
        for tid, t in tracks.items():
            tx, ty = t['center']
            dist = math.hypot(dc[0]-tx, dc[1]-ty)
            distances.append((dist, di, tid))
    distances.sort(key=lambda x:x[0])

    used_dets = set()
    used_tracks = set()
    for dist, di, tid in distances:
        if di in used_dets or tid in used_tracks: 
            continue
        if dist < MAX_TRACK_DIST:
            assigned[di] = tid
            used_dets.add(di); used_tracks.add(tid)

    # create new tracks for unassigned detections
    for di, box in enumerate(detections):
        if di not in assigned:
            tid = next_track_id
            next_track_id += 1
            cx,cy = det_centers[di]
            tracks[tid] = {
                'bbox': box,
                'center': (cx,cy),
                'missing': 0,
                'movement_list': [],
                'vertical_list': [],
                'prev_hip_y_pixel': None,
                'last_seen_time': time.time()
            }
            assigned[di] = tid

    # update track info for assigned detections
    for di, tid in assigned.items():
        box = detections[di]
        cx,cy = det_centers[di]
        tracks[tid]['bbox'] = box
        tracks[tid]['center'] = (cx,cy)
        tracks[tid]['missing'] = 0
        tracks[tid]['last_seen_time'] = time.time()

    # increase missing counter for tracks not matched this frame
    matched_tids = set(assigned.values())
    for tid in list(tracks.keys()):
        if tid not in matched_tids:
            tracks[tid]['missing'] += 1
            if tracks[tid]['missing'] > MAX_MISSING_FRAMES:
                del tracks[tid]

    return assigned

def detect_and_pose(frame):
    frame_h, frame_w = frame.shape[:2]
    # YOLO inference
    results = yolo(frame)[0]  # ultralytics returns list; use first
    boxes = []
    if results.boxes is not None and len(results.boxes) > 0:
        for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
            cls = int(cls)
            if cls == PERSON_CLASS_ID:
                x1,y1,x2,y2 = map(int, box.tolist())
                # clip
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(frame_w-1, x2); y2 = min(frame_h-1, y2)
                # ignore tiny boxes
                if x2-x1 < 30 or y2-y1 < 50: 
                    continue
                boxes.append((x1,y1,x2,y2))
    return boxes

# Activity decision function (uses full-frame hip pixel coordinate)
def decide_activity(track, hip_pixel_y, frame_h, leg_angle=None, avg_move=None, avg_vertical=None):
    # normalize hip to full frame
    hip_norm = hip_pixel_y / frame_h

    # fallback compute if not provided
    avg_move = avg_move if avg_move is not None else (np.mean(track['movement_list']) if track['movement_list'] else 0)
    avg_vertical = avg_vertical if avg_vertical is not None else (np.mean(track['vertical_list']) if track['vertical_list'] else 0)

    # Use the calibrated rules (you can tune constants at top)
    if hip_norm > SIT_HIP_NORM and avg_move < 0.01:
        return "SITTING"
    if hip_norm < STAND_HIP_NORM and avg_move < 0.003 and avg_vertical < 0.003:
        return "STANDING"
    if avg_vertical > JUMP_VERTICAL_MIN:
        return "JUMPING"
    if avg_move > MOVE_RUN_MIN and avg_vertical < JUMP_VERTICAL_MIN:
        return "RUNNING"
    if MOVE_WALK_MIN < avg_move <= MOVE_RUN_MIN:
        return "WALKING"
    return "UNKNOWN"

# Colors per activity
ACT_COLORS = {
    "SITTING": (0,255,255),
    "STANDING": (0,200,0),
    "WALKING": (255,200,0),
    "RUNNING": (0,100,255),
    "JUMPING": (0,0,255),
    "UNKNOWN": (200,200,200)
}

# ----------------- MAIN LOOP -----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Starting multi-person HAR. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_h, frame_w = frame.shape[:2]

    # 1) Detect people
    boxes = detect_and_pose(frame)

    # 2) Match detections to existing tracks (simple centroid matching)
    det_to_tid = match_detections_to_tracks(boxes, frame_w, frame_h)

    # 3) For each detection: crop and run MediaPipe Pose on crop
    for di, box in enumerate(boxes):
        tid = det_to_tid[di]
        x1,y1,x2,y2 = box
        # Slight padding to include full person
        pad = 10
        cx1,cy1 = max(0,x1-pad), max(0,y1-pad)
        cx2,cy2 = min(frame_w-1, x2+pad), min(frame_h-1, y2+pad)
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        # run pose on the crop
        res = pose.process(crop_rgb)
        hip_pixel_y_full = None
        leg_angle = None

        if res and res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            # Use LEFT_HIP, LEFT_KNEE, LEFT_ANKLE to compute leg angle and hip position (in crop coords)
            left_hip = lm[mp_pose.PoseLandmark.LEFT_HIP]
            left_knee = lm[mp_pose.PoseLandmark.LEFT_KNEE]
            left_ankle = lm[mp_pose.PoseLandmark.LEFT_ANKLE]

            # convert hip y from crop normalized to full-frame pixel
            hip_y_crop_px = left_hip.y * (cy2 - cy1)
            hip_pixel_y_full = cy1 + hip_y_crop_px

            # compute leg angle function (in crop-normal coords)
            def angle(a,b,c):
                return abs(math.degrees(math.atan2(c.y-b.y, c.x-b.x) -
                                        math.atan2(a.y-b.y, a.x-b.x)))
            try:
                leg_angle = angle(left_hip, left_knee, left_ankle)
            except:
                leg_angle = None

            # --- update movement & vertical lists for this track (use full-frame hip pixel) ---
            t = tracks[tid]
            # movement speed: compare previous hip pixel (full-frame)
            if t['prev_hip_y_pixel'] is not None:
                vertical = abs(hip_pixel_y_full - t['prev_hip_y_pixel']) / float(frame_h)  # normalized vertical delta
                t['vertical_list'].append(vertical)
                if len(t['vertical_list']) > 8:
                    t['vertical_list'].pop(0)
            else:
                vertical = 0.0
            # movement speed: use center displacement (already updated in tracking) compute displacement normalized
            # approximate movement by track center differences vs previous stored center
            prev_center = t.get('prev_center', None)
            cur_center = tracks[tid]['center']
            if prev_center is not None:
                dx = (cur_center[0] - prev_center[0]) / float(frame_w)
                dy = (cur_center[1] - prev_center[1]) / float(frame_h)
                move = math.hypot(dx, dy)
                t['movement_list'].append(move)
                if len(t['movement_list']) > 8:
                    t['movement_list'].pop(0)
            else:
                move = 0.0

            # store prev values
            t['prev_hip_y_pixel'] = hip_pixel_y_full
            t['prev_center'] = cur_center

            # compute averaged values
            avg_vertical = np.mean(t['vertical_list']) if t['vertical_list'] else 0.0
            avg_move = np.mean(t['movement_list']) if t['movement_list'] else 0.0

            # decide activity for this track
            activity = decide_activity(t, hip_pixel_y_full, frame_h, leg_angle, avg_move, avg_vertical)
        else:
            # no pose found inside crop -> fallback to using track movement lists
            t = tracks[tid]
            avg_vertical = np.mean(t['vertical_list']) if t['vertical_list'] else 0.0
            avg_move = np.mean(t['movement_list']) if t['movement_list'] else 0.0
            activity = decide_activity(t, t['prev_hip_y_pixel'] if t['prev_hip_y_pixel'] is not None else frame_h*0.9, frame_h, None, avg_move, avg_vertical)

        # Draw per-person box and label (color by activity)
        color = ACT_COLORS.get(activity, (200,200,200))
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        label = f"ID:{tid} {activity}"
        cv2.putText(frame, label, (x1, max(15,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # show active tracks count
    cv2.putText(frame, f"Tracks: {len(tracks)}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.imshow("Multi-person HAR", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pose.close()
cap.release()
cv2.destroyAllWindows()


