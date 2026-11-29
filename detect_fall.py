import sys
import math
import cv2
import time
import argparse
import numpy as np
from ultralytics import YOLO

# --- Shared Helpers ---
SKELETON_PAIRS = [
    ('nose', 'left eye'), ('nose', 'right eye'), ('left eye', 'left ear'), ('right eye', 'right ear'),
    ('left shoulder', 'right shoulder'), ('left shoulder', 'left hip'), ('right shoulder', 'right hip'),
    ('left hip', 'right hip'), ('left shoulder', 'left elbow'), ('left elbow', 'left wrist'),
    ('right shoulder', 'right elbow'), ('right elbow', 'right wrist'), ('left hip', 'left knee'),
    ('left knee', 'left ankle'), ('right hip', 'right knee'), ('right knee', 'right ankle'),
]

YOLO_KPTS_MAP = {
    0: 'nose', 1: 'left eye', 2: 'right eye', 3: 'left ear', 4: 'right ear',
    5: 'left shoulder', 6: 'right shoulder', 7: 'left elbow', 8: 'right elbow',
    9: 'left wrist', 10: 'right wrist', 11: 'left hip', 12: 'right hip',
    13: 'left knee', 14: 'right knee', 15: 'left ankle', 16: 'right ankle'
}

def draw_pose_skeleton(frame, pts, is_fall=False):
    """Draws skeleton on the frame. pts is a dict mapping joint name to (x, y) tuple."""
    h, w = frame.shape[:2]
    line_color = (0, 0, 255) if is_fall else (0, 255, 0)
    
    # Draw skeleton lines (thin 1px)
    for p1, p2 in SKELETON_PAIRS:
        if p1 in pts and p2 in pts:
            cv2.line(frame, pts[p1], pts[p2], line_color, 1, cv2.LINE_AA)

    # Draw joint dots (small 2px)
    dot_color = (0, 165, 255) if is_fall else (0, 255, 255)
    for pt in pts.values():
        cv2.circle(frame, pt, 2, dot_color, -1, cv2.LINE_AA)

    # Draw bounding box (thin 1px)
    if len(pts) >= 2:
        xs = [p[0] for p in pts.values()]
        ys = [p[1] for p in pts.values()]
        pad = 15
        x1 = max(0, min(xs) - pad)
        y1 = max(0, min(ys) - pad)
        x2 = min(w - 1, max(xs) + pad)
        y2 = min(h - 1, max(ys) + pad)
        box_color = (0, 0, 255) if is_fall else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1, cv2.LINE_AA)


# --- YOLO Runner ---
def run_yolo_fall_detection(source=0):
    model = YOLO("ai_models/yolo26n-pose.pt")
    is_file = isinstance(source, str)
    wait_ms = 30 if is_file else 1
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open {source}")
        return

    print(f"Running YOLO on {source}. Press 'q' to quit.")
    fall_alert_until = 0.0

    while True:
        ret, frame = cap.read()
        if not ret: break
            
        now = time.time()
        results = model(frame, verbose=False)
        annotated_frame = frame.copy()
        
        is_fall, spine_angle = False, 0.0
        
        all_pts = []
        if results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
            for i, kpts in enumerate(results[0].keypoints.xy):
                confs = results[0].keypoints.conf[i] if results[0].keypoints.conf is not None else [1]*17
                
                # Extract dict of pts for custom drawing mapping YOLO index to name
                pts = {}
                for idx, (x, y) in enumerate(kpts):
                    if idx in YOLO_KPTS_MAP and confs[idx] > 0.35:
                        pts[YOLO_KPTS_MAP[idx]] = (int(x), int(y))
                all_pts.append(pts)

                if len(kpts) > 12:
                    ls, rs, lh, rh = kpts[5], kpts[6], kpts[11], kpts[12]
                    if ls[0] > 0 and lh[0] > 0:
                        sh_c = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
                        hp_c = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
                        dx, dy = abs(sh_c[0] - hp_c[0]), abs(sh_c[1] - hp_c[1]) + 1e-5
                        spine_angle = math.degrees(math.atan2(dx, dy))
                        if spine_angle > 60.0:
                            is_fall = True
                            fall_alert_until = now + 2.0

        is_fall = is_fall or (now < fall_alert_until)

        # Draw our custom skeleton for all detected people
        for pts in all_pts:
            draw_pose_skeleton(annotated_frame, pts, is_fall=is_fall)

        if is_fall:
            cv2.putText(annotated_frame, "FALL DETECTED!", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(annotated_frame, f"Angle: {spine_angle:.1f} deg", (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 235, 235), 1, cv2.LINE_AA)
        
        cv2.imshow("Fall Detection (Press q to exit)", annotated_frame)
        if cv2.waitKey(wait_ms) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fall detection using YOLO")
    parser.add_argument("source", nargs="?", default="0", help="Video/image path or camera index (default: 0)")

    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    run_yolo_fall_detection(source=src)
