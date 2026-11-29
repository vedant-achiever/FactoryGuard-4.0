"""FactoryGuard 4.0 — Unified Computer Vision, Robotics & Compliance Engine.

Built primarily around the 3 core project safety & quality models:
1. Worker Fall & Ergonomic Pose Detection (`detect_fall.py` + `ai_models/yolo26n-pose.pt`)
2. Cleanroom Food, Drink & Person Detection (`ai_models/Eatingfood.pt`)
3. Fire / Hazmat Smoking Classification (`ai_models/smoking-nosmoking.pt`)

Also supports:
4. Operator Mobile / Asset Detection (`object.py` -> `ai_models/mobile_using_model.pt` or `ai_models/yolo26n.pt`)
5. Touchless Robotics Hand HMI (`ai_models/hand_landmarker.task` — pure hand landmarks for Cobot XY, gripper & fist E-STOP, no AR filters)
"""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

from detect_fall import YOLO_KPTS_MAP, draw_pose_skeleton
from handtrackfilter import (
    _landmarks,
    ensure_hand_landmarker_model,
    get_hand_circle,
    is_fist,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "ai_models"
IMAGES_DIR = BASE_DIR / "Images"


def select_device() -> str:
    """Selects best available compute backend (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class EngineConfig:
    enable_pose: bool = True
    enable_cleanroom: bool = True
    enable_smoking: bool = True
    enable_object: bool = True
    enable_hand_hmi: bool = True
    draw_hand_mesh: bool = True
    fall_angle_deg: float = 60.0
    strain_angle_deg: float = 35.0
    smoking_conf_threshold: float = 0.90
    det_conf_threshold: float = 0.35


@dataclass
class AlertEvent:
    timestamp: str
    severity: str  # CRITICAL | WARNING | INFO
    module: str
    message: str


@dataclass
class TelemetrySnapshot:
    timestamp: str
    fps: float = 0.0
    source_name: str = "Demo Sequence"
    cobot_state: str = "AUTONOMOUS_RUN"  # AUTONOMOUS_RUN | TELEOP_ACTIVE | SAFETY_E_STOP
    cobot_x_mm: float = 300.0
    cobot_y_mm: float = 250.0
    gripper_pct: float = 100.0
    hands_detected: int = 0
    fist_estop: bool = False
    people_count: int = 0
    food_count: int = 0
    drink_count: int = 0
    max_spine_angle: float = 0.0
    ergonomic_risk: str = "LOW"  # LOW | MODERATE | CRITICAL
    fall_detected: bool = False
    cleanroom_violation: bool = False
    smoking_violation: bool = False
    smoking_confidence: float = 0.0
    notsmoking_confidence: float = 1.0
    phone_distraction: bool = False
    oee_pct: float = 98.5
    safety_score: float = 100.0
    batch_quality_pct: float = 100.0
    supply_chain_gate: str = "RELEASED"  # RELEASED | QA_HOLD | QUARANTINE_STOP
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "frames": 0,
            "falls": 0,
            "ergonomic_strains": 0,
            "cleanroom_violations": 0,
            "smoking_alerts": 0,
            "phone_distractions": 0,
            "touchless_estops": 0,
        }
    )
    active_detections: list[dict[str, Any]] = field(default_factory=list)
    recent_alerts: list[dict[str, str]] = field(default_factory=list)
    models_loaded: dict[str, str] = field(default_factory=dict)


class FactoryGuardEngine:
    """Orchestrates FactoryGuard 4.0 vision models and Industry 4.0 telemetry."""

    def __init__(self, device: str | None = None):
        self.device = device or select_device()
        self.config = EngineConfig()
        self.models_loaded: dict[str, str] = {}

        # Core 1: Pose & Fall Detection (detect_fall.py + yolo26n-pose.pt)
        pose_path = MODELS_DIR / "yolo26n-pose.pt"
        self.pose_model = YOLO(str(pose_path if pose_path.exists() else "yolo26n-pose.pt"))
        self.models_loaded["pose_fall"] = pose_path.name

        # Core 2: Cleanroom Food / Drink / Person Detection (Eatingfood.pt)
        food_path = MODELS_DIR / "Eatingfood.pt"
        self.food_model = YOLO(str(food_path)) if food_path.exists() else None
        self.models_loaded["cleanroom_food"] = food_path.name if self.food_model else "missing"

        # Core 3: Fire / Hazmat Smoking Classification (smoking-nosmoking.pt)
        smoke_path = MODELS_DIR / "smoking-nosmoking.pt"
        self.smoke_model = YOLO(str(smoke_path)) if smoke_path.exists() else None
        self.models_loaded["hazmat_smoking"] = smoke_path.name if self.smoke_model else "missing"

        # Supporting 4: Mobile / Workspace Object Detection (object.py)
        mobile_path = MODELS_DIR / "mobile_using_model.pt"
        coco_path = MODELS_DIR / "yolo26n.pt"
        if mobile_path.exists():
            self.obj_model = YOLO(str(mobile_path))
            self.models_loaded["object_distraction"] = mobile_path.name
        elif coco_path.exists():
            self.obj_model = YOLO(str(coco_path))
            self.models_loaded["object_distraction"] = coco_path.name
        else:
            self.obj_model = None
            self.models_loaded["object_distraction"] = "missing"

        # Supporting 5: Touchless Robotics Hand HMI (hand_landmarker.task, no AR filters)
        hand_model_path = ensure_hand_landmarker_model()
        hand_options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.65,
            min_hand_presence_confidence=0.65,
            min_tracking_confidence=0.65,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)
        self.models_loaded["robotics_hand_hmi"] = Path(hand_model_path).name

        # Rolling state
        self.fall_alert_until = 0.0
        self.manual_estop = False
        self.was_fist = False
        self.prev_time = 0.0
        self.alert_history: deque[AlertEvent] = deque(maxlen=40)
        self.last_alert_ts: dict[str, float] = {}
        self.counts = {
            "frames": 0,
            "falls": 0,
            "ergonomic_strains": 0,
            "cleanroom_violations": 0,
            "smoking_alerts": 0,
            "phone_distractions": 0,
            "touchless_estops": 0,
        }
        self.telemetry = TelemetrySnapshot(
            timestamp=time.strftime("%H:%M:%S"),
            models_loaded=dict(self.models_loaded),
        )

    def _push_alert(self, key: str, severity: str, module: str, message: str, cooldown: float = 3.0) -> None:
        now = time.time()
        if now - self.last_alert_ts.get(key, 0.0) < cooldown:
            return
        self.last_alert_ts[key] = now
        self.alert_history.appendleft(
            AlertEvent(
                timestamp=time.strftime("%H:%M:%S"),
                severity=severity,
                module=module,
                message=message,
            )
        )

    def reset_session(self) -> None:
        self.manual_estop = False
        self.fall_alert_until = 0.0
        self.alert_history.clear()
        self.last_alert_ts.clear()
        for k in self.counts:
            self.counts[k] = 0

    def close(self) -> None:
        self.hand_landmarker.close()

    def _run_pose(self, frame: np.ndarray, annotated: np.ndarray) -> tuple[list[tuple[int, int, int, int]], float, bool, bool]:
        """Runs detect_fall.py YOLO pose estimation; returns person boxes, max spine angle, fall, strain."""
        results = self.pose_model(frame, device=self.device, verbose=False)
        person_boxes: list[tuple[int, int, int, int]] = []
        max_angle = 0.0
        is_fall = False
        is_strain = False
        h, w = frame.shape[:2]

        res0 = results[0]
        if res0.boxes is not None and len(res0.boxes) > 0:
            for box in res0.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = [int(v) for v in box]
                person_boxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))

        if res0.keypoints is not None and len(res0.keypoints.xy) > 0:
            all_pts = []
            for i, kpts in enumerate(res0.keypoints.xy):
                confs = res0.keypoints.conf[i] if res0.keypoints.conf is not None else [1.0] * 17
                pts = {}
                for idx, (x, y) in enumerate(kpts):
                    if idx in YOLO_KPTS_MAP and confs[idx] > 0.35 and x > 0 and y > 0:
                        pts[YOLO_KPTS_MAP[idx]] = (int(x), int(y))
                all_pts.append(pts)

                if len(kpts) > 12:
                    ls, rs, lh, rh = kpts[5], kpts[6], kpts[11], kpts[12]
                    if ls[0] > 0 and rs[0] > 0 and lh[0] > 0 and rh[0] > 0:
                        sh_c = ((float(ls[0]) + float(rs[0])) / 2.0, (float(ls[1]) + float(rs[1])) / 2.0)
                        hp_c = ((float(lh[0]) + float(rh[0])) / 2.0, (float(lh[1]) + float(rh[1])) / 2.0)
                        dx = abs(sh_c[0] - hp_c[0])
                        dy = abs(sh_c[1] - hp_c[1]) + 1e-5
                        angle = math.degrees(math.atan2(dx, dy))
                        max_angle = max(max_angle, angle)
                        if angle > self.config.fall_angle_deg:
                            is_fall = True
                        elif angle > self.config.strain_angle_deg:
                            is_strain = True

            for pts in all_pts:
                draw_pose_skeleton(annotated, pts, is_fall=is_fall)

        return person_boxes, max_angle, is_fall, is_strain

    def _run_cleanroom(
        self, frame: np.ndarray, annotated: np.ndarray, detections: list[dict[str, Any]]
    ) -> tuple[bool, int, int, list[tuple[int, int, int, int]]]:
        """Detects food, drink, and person using Eatingfood.pt."""
        if self.food_model is None:
            return False, 0, 0, []
        violation = False
        food_count = 0
        drink_count = 0
        food_person_boxes: list[tuple[int, int, int, int]] = []
        results = self.food_model(frame, conf=self.config.det_conf_threshold, device=self.device, verbose=False)
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = str(self.food_model.names.get(cls_id, cls_id))
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
            detections.append({"model": "Eatingfood.pt", "label": label, "conf": round(conf, 2), "box": [x1, y1, x2, y2]})
            if label in ("food", "drink"):
                violation = True
                if label == "food":
                    food_count += 1
                else:
                    drink_count += 1
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 140, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    annotated,
                    f"CONTAMINATION: {label.upper()} {conf:.0%}",
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )
            elif label == "person":
                food_person_boxes.append((x1, y1, x2, y2))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 190, 0), 1, cv2.LINE_AA)
                cv2.putText(
                    annotated,
                    f"Worker (Eatingfood) {conf:.0%}",
                    (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 190, 0),
                    1,
                    cv2.LINE_AA,
                )
        return violation, food_count, drink_count, food_person_boxes

    def _run_smoking(
        self, frame: np.ndarray, person_boxes: list[tuple[int, int, int, int]], annotated: np.ndarray, suppress_alert: bool = False
    ) -> tuple[bool, float, float]:
        """Classifies smoking vs notsmoking using smoking-nosmoking.pt on person ROIs / full frame."""
        if self.smoke_model is None:
            return False, 0.0, 1.0
        h, w = frame.shape[:2]
        rois: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for (x1, y1, x2, y2) in person_boxes:
            uy2 = y1 + max(24, int((y2 - y1) * 0.65))
            crop = frame[max(0, y1) : min(h, uy2), max(0, x1) : min(w, x2)]
            if crop.size > 0 and crop.shape[0] >= 24 and crop.shape[1] >= 24:
                rois.append((crop, (x1, y1, x2, uy2)))
        if not rois:
            rois.append((frame, (0, 0, w, h)))

        best_smoke_conf = 0.0
        best_notsmoke_conf = 1.0
        smoking_hit = False
        for crop, (rx1, ry1, rx2, ry2) in rois:
            res = self.smoke_model(crop, imgsz=416, device=self.device, verbose=False)[0]
            probs = res.probs
            if probs is None:
                continue
            names = self.smoke_model.names
            smoke_idx = next((idx for idx, n in names.items() if str(n).lower() == "smoking"), 1)
            notsmoke_idx = next((idx for idx, n in names.items() if str(n).lower() == "notsmoking"), 0)
            smoke_conf = float(probs.data[smoke_idx])
            notsmoke_conf = float(probs.data[notsmoke_idx])
            if smoke_conf >= best_smoke_conf:
                best_smoke_conf = smoke_conf
                best_notsmoke_conf = notsmoke_conf
            if not suppress_alert and smoke_conf >= self.config.smoking_conf_threshold:
                smoking_hit = True
                cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    annotated,
                    f"HAZMAT SMOKING {smoke_conf:.0%}",
                    (rx1 + 4, max(22, ry1 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
        return smoking_hit, best_smoke_conf, best_notsmoke_conf

    def _run_objects(self, frame: np.ndarray, annotated: np.ndarray, detections: list[dict[str, Any]]) -> bool:
        """Detects mobile phone distraction and industrial workspace items."""
        if self.obj_model is None:
            return False
        phone_hit = False
        watch_classes = {"cell phone", "mobile", "phone", "laptop", "bottle", "cup", "backpack"}
        results = self.obj_model(frame, conf=self.config.det_conf_threshold, imgsz=416, device=self.device, verbose=False)
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = str(self.obj_model.names.get(cls_id, cls_id))
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
            if label.lower() not in watch_classes and "phone" not in label.lower():
                continue
            detections.append(
                {
                    "model": self.models_loaded.get("object_distraction", "yolo26n.pt"),
                    "label": label,
                    "conf": round(conf, 2),
                    "box": [x1, y1, x2, y2],
                }
            )
            is_phone = "phone" in label.lower() or "mobile" in label.lower()
            color = (255, 0, 255) if is_phone else (255, 200, 0)
            if is_phone:
                phone_hit = True
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            cv2.putText(
                annotated,
                f"{'DISTRACTION: ' if is_phone else ''}{label} {conf:.0%}",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )
        return phone_hit

    def _run_hand_hmi(self, frame: np.ndarray, annotated: np.ndarray) -> dict[str, Any]:
        """Runs HandLandmarker strictly for touchless robotics control (no AR lens filters)."""
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.hand_landmarker.detect(mp_image)
        hl = res.hand_landmarks or []

        fist_now = any(is_fist(hnd) for hnd in hl)
        if fist_now and not self.was_fist:
            self.counts["touchless_estops"] += 1
        self.was_fist = fist_now

        cobot_x, cobot_y, gripper_pct = 300.0, 250.0, 100.0
        if hl:
            lm0 = _landmarks(hl[0])
            cobot_x = round(float(lm0[9].x) * 600.0, 1)
            cobot_y = round((1.0 - float(lm0[9].y)) * 500.0, 1)
            pinch_dist = math.hypot(lm0[4].x - lm0[8].x, lm0[4].y - lm0[8].y)
            palm_ref = max(0.03, math.hypot(lm0[0].x - lm0[9].x, lm0[0].y - lm0[9].y))
            gripper_pct = round(max(0.0, min(100.0, (pinch_dist / (palm_ref * 1.15)) * 100.0)), 1)

            if self.config.draw_hand_mesh:
                for hnd in hl:
                    vision.drawing_utils.draw_landmarks(
                        annotated,
                        _landmarks(hnd),
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )
                    center, radius = get_hand_circle(hnd, w, h)
                    cv2.circle(annotated, center, radius, (0, 255, 255), 1, cv2.LINE_AA)

        return {
            "hands_detected": len(hl),
            "fist_estop": fist_now,
            "cobot_x_mm": cobot_x,
            "cobot_y_mm": cobot_y,
            "gripper_pct": gripper_pct,
        }

    def process_frame(self, frame: np.ndarray, source_name: str = "Camera") -> tuple[np.ndarray, TelemetrySnapshot]:
        """Runs enabled models on a BGR frame and returns annotated frame + telemetry."""
        now = time.time()
        fps = 1.0 / (now - self.prev_time) if self.prev_time > 0 else 0.0
        self.prev_time = now
        self.counts["frames"] += 1

        annotated = frame.copy()
        detections: list[dict[str, Any]] = []
        pose_person_boxes: list[tuple[int, int, int, int]] = []
        max_angle = 0.0
        raw_fall = False
        is_strain = False

        if self.config.enable_pose:
            pose_person_boxes, max_angle, raw_fall, is_strain = self._run_pose(frame, annotated)
            if raw_fall:
                if now >= self.fall_alert_until:
                    self.counts["falls"] += 1
                self.fall_alert_until = now + 2.0
                self._push_alert("fall", "CRITICAL", "detect_fall.py", f"Worker fall detected (spine {max_angle:.1f} deg). Cobot E-STOP engaged.")
            elif is_strain:
                self.counts["ergonomic_strains"] += 1
                self._push_alert("strain", "WARNING", "detect_fall.py", f"High torso tilt ({max_angle:.1f} deg) — ergonomic strain risk.", cooldown=5.0)

        fall_active = raw_fall or (now < self.fall_alert_until)

        cleanroom_violation = False
        food_count, drink_count = 0, 0
        food_person_boxes: list[tuple[int, int, int, int]] = []
        if self.config.enable_cleanroom:
            cleanroom_violation, food_count, drink_count, food_person_boxes = self._run_cleanroom(frame, annotated, detections)
            if cleanroom_violation:
                self.counts["cleanroom_violations"] += 1
                self._push_alert("cleanroom", "WARNING", "Eatingfood.pt", f"Cleanroom violation: {food_count} food, {drink_count} drink — batch held for QA.")

        # Fuse person ROIs from detect_fall.py pose and Eatingfood.pt person detections
        combined_person_boxes = pose_person_boxes if pose_person_boxes else food_person_boxes

        smoking_violation = False
        smoking_conf, notsmoking_conf = 0.0, 1.0
        if self.config.enable_smoking:
            smoking_violation, smoking_conf, notsmoking_conf = self._run_smoking(
                frame, combined_person_boxes, annotated, suppress_alert=fall_active
            )
            if smoking_violation:
                self.counts["smoking_alerts"] += 1
                self._push_alert("smoking", "CRITICAL", "smoking-nosmoking.pt", f"Smoking detected ({smoking_conf:.0%}) — safety interlock triggered.")

        phone_distraction = False
        if self.config.enable_object:
            phone_distraction = self._run_objects(frame, annotated, detections)
            if phone_distraction:
                self.counts["phone_distractions"] += 1
                self._push_alert("phone", "WARNING", "object.py", "Mobile phone usage detected near robotics cell.")

        hand_info = {"hands_detected": 0, "fist_estop": False, "cobot_x_mm": 300.0, "cobot_y_mm": 250.0, "gripper_pct": 100.0}
        if self.config.enable_hand_hmi:
            hand_info = self._run_hand_hmi(frame, annotated)
            if hand_info["fist_estop"]:
                self._push_alert("fist", "CRITICAL", "Robotics HMI", "Touchless FIST E-STOP gesture activated!", cooldown=2.0)

        # Industry 4.0 Supervisory State & KPIs
        estop = self.manual_estop or fall_active or smoking_violation or hand_info["fist_estop"]
        if estop:
            cobot_state = "SAFETY_E_STOP"
        elif hand_info["hands_detected"] > 0:
            cobot_state = "TELEOP_ACTIVE"
        else:
            cobot_state = "AUTONOMOUS_RUN"

        ergonomic_risk = "CRITICAL" if fall_active else ("MODERATE" if is_strain else "LOW")

        safety_score = 100.0
        if fall_active:
            safety_score -= 45.0
        elif is_strain:
            safety_score -= 15.0
        if smoking_violation:
            safety_score -= 40.0
        if phone_distraction:
            safety_score -= 15.0
        safety_score = max(0.0, safety_score)

        batch_quality = 100.0
        if cleanroom_violation:
            batch_quality -= 35.0
        if smoking_violation:
            batch_quality -= 25.0
        batch_quality = max(0.0, batch_quality)

        if estop:
            supply_gate = "QUARANTINE_STOP"
            oee_pct = 0.0
        elif cleanroom_violation or phone_distraction:
            supply_gate = "QA_HOLD"
            oee_pct = 74.0 if cleanroom_violation else 86.5
        else:
            supply_gate = "RELEASED"
            oee_pct = 98.5 if not is_strain else 93.0

        self._draw_hud(
            annotated,
            fps=fps,
            cobot_state=cobot_state,
            fall_active=fall_active,
            max_angle=max_angle,
            cleanroom=cleanroom_violation,
            smoking=smoking_violation,
            smoking_conf=smoking_conf,
            phone=phone_distraction,
        )

        people_count = max(len(pose_person_boxes), len(food_person_boxes))
        self.telemetry = TelemetrySnapshot(
            timestamp=time.strftime("%H:%M:%S"),
            fps=round(fps, 1),
            source_name=source_name,
            cobot_state=cobot_state,
            cobot_x_mm=hand_info["cobot_x_mm"],
            cobot_y_mm=hand_info["cobot_y_mm"],
            gripper_pct=hand_info["gripper_pct"],
            hands_detected=hand_info["hands_detected"],
            fist_estop=hand_info["fist_estop"],
            people_count=people_count,
            food_count=food_count,
            drink_count=drink_count,
            max_spine_angle=round(max_angle, 1),
            ergonomic_risk=ergonomic_risk,
            fall_detected=fall_active,
            cleanroom_violation=cleanroom_violation,
            smoking_violation=smoking_violation,
            smoking_confidence=round(smoking_conf, 3),
            notsmoking_confidence=round(notsmoking_conf, 3),
            phone_distraction=phone_distraction,
            oee_pct=oee_pct,
            safety_score=safety_score,
            batch_quality_pct=batch_quality,
            supply_chain_gate=supply_gate,
            counts=dict(self.counts),
            active_detections=detections,
            recent_alerts=[asdict(a) for a in self.alert_history],
            models_loaded=dict(self.models_loaded),
        )
        return annotated, self.telemetry

    def _draw_hud(
        self,
        img: np.ndarray,
        fps: float,
        cobot_state: str,
        fall_active: bool,
        max_angle: float,
        cleanroom: bool,
        smoking: bool,
        smoking_conf: float,
        phone: bool,
    ) -> None:
        h, w = img.shape[:2]
        banner_color = (24, 24, 34) if cobot_state != "SAFETY_E_STOP" else (25, 25, 130)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (w, 42), banner_color, -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)

        status_color = (0, 255, 140) if cobot_state == "AUTONOMOUS_RUN" else ((0, 215, 255) if cobot_state == "TELEOP_ACTIVE" else (80, 80, 255))
        cv2.putText(img, f"FACTORYGUARD 4.0 | COBOT: {cobot_state}", (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 1, cv2.LINE_AA)
        cv2.putText(
            img,
            f"FPS: {fps:.1f} | Spine: {max_angle:.1f} deg | SmokeScore: {smoking_conf:.0%}",
            (12, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (220, 225, 235),
            1,
            cv2.LINE_AA,
        )

        badges = []
        if fall_active:
            badges.append(("FALL E-STOP!", (0, 0, 255)))
        if smoking:
            badges.append(("SMOKING HAZARD!", (0, 60, 255)))
        if cleanroom:
            badges.append(("CLEANROOM FOOD/DRINK", (0, 165, 255)))
        if phone:
            badges.append(("MOBILE DISTRACTION", (255, 0, 255)))

        y_off = 64
        for text, col in badges:
            cv2.putText(img, text, (12, y_off), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            y_off += 22


def run_opencv_demo(source: str = "demo") -> None:
    """Runs FactoryGuardEngine in an OpenCV window on webcam, video, or demo Images/."""
    engine = FactoryGuardEngine()
    if source == "demo":
        paths = sorted(IMAGES_DIR.glob("*.png"))
        if not paths:
            print("No demo images found in Images/.")
            return
        idx = 0
        print("Running FactoryGuard 4.0 on Images/ sequence. Press 'q' to quit.")
        while True:
            frame = cv2.imread(str(paths[idx]))
            annotated, _ = engine.process_frame(frame, source_name=paths[idx].name)
            cv2.imshow("FactoryGuard 4.0 — Manufacturing Renaissance (q to quit)", annotated)
            key = cv2.waitKey(900) & 0xFF
            if key == ord("q"):
                break
            idx = (idx + 1) % len(paths)
    else:
        src = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"Unable to open source: {source}")
            return
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if isinstance(src, int):
                frame = cv2.flip(frame, 1)
            annotated, _ = engine.process_frame(frame, source_name=str(source))
            cv2.imshow("FactoryGuard 4.0 — Manufacturing Renaissance (q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
    cv2.destroyAllWindows()
    engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FactoryGuard 4.0 Unified Vision Engine")
    parser.add_argument("source", nargs="?", default="demo", help="'demo', camera index (e.g. 0), or video path")
    args = parser.parse_args()
    run_opencv_demo(args.source)
