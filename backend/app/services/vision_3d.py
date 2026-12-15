"""3D Computer Vision Analyzer: MediaPipe FaceMesh/Pose + OpenCV solvePnP 3D Gaze & Gesture Kinematics."""

import base64
from collections import deque
from dataclasses import dataclass
import math
import cv2
import numpy as np

from app.schemas import GazeZone


@dataclass
class VisionResult:
    gaze_zone: GazeZone
    head_yaw_deg: float
    head_pitch_deg: float
    head_roll_deg: float
    gesture_state: str
    gesture_energy: float
    alerts: list[str]


# Canonical 3D facial model points (nose tip, chin, left eye outer, right eye outer, left mouth, right mouth)
MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -330.0, -65.0),     # Chin (152)
        (-225.0, 170.0, -135.0),  # Left eye outer (33)
        (225.0, 170.0, -135.0),   # Right eye outer (263)
        (-150.0, -150.0, -125.0), # Left mouth corner (61)
        (150.0, -150.0, -125.0),  # Right mouth corner (291)
    ],
    dtype=np.float64,
)
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


class Vision3DAnalyzer:
    """Computes 6DoF 3D Head Pose via solvePnP, Gaze Zone, and Wrist Gesture Kinematics."""

    def __init__(self) -> None:
        self._face_mesh = None
        self._pose = None
        self._mp_available = False
        self._wrist_history: deque[tuple[float, float]] = deque(maxlen=12)
        self._init_mediapipe()

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions"):
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=0,
                    min_detection_confidence=0.5,
                )
                self._mp_available = True
        except Exception:
            self._mp_available = False

    def analyze_frame_b64(self, jpeg_b64: str) -> VisionResult:
        try:
            raw = jpeg_b64.split(",")[-1]
            img_bytes = base64.b64decode(raw)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return self._default_result()
            return self.analyze_frame(frame)
        except Exception:
            return self._default_result()

    def analyze_frame(self, frame_bgr: np.ndarray) -> VisionResult:
        h, w = frame_bgr.shape[:2]
        if not self._mp_available or self._face_mesh is None:
            return self._default_result()

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        face_res = self._face_mesh.process(rgb)
        if not face_res.multi_face_landmarks and w >= 320:
            right_rgb = cv2.resize(rgb[:, w // 2 :], (0, 0), fx=2.0, fy=2.0)
            alt_res = self._face_mesh.process(right_rgb)
            if alt_res.multi_face_landmarks:
                face_res = alt_res
                h, w = right_rgb.shape[:2]

        yaw_deg, pitch_deg, roll_deg = 0.0, 0.0, 0.0
        gaze_zone: GazeZone = "AUDIENCE_CENTER"
        alerts: list[str] = []

        if face_res.multi_face_landmarks:
            lm = face_res.multi_face_landmarks[0].landmark
            pts_2d = np.array([(lm[i].x * w, lm[i].y * h) for i in LANDMARK_IDS], dtype=np.float64)

            focal_length = float(w)
            cam_matrix = np.array(
                [[focal_length, 0, w / 2.0], [0, focal_length, h / 2.0], [0, 0, 1]],
                dtype=np.float64,
            )
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)
            ok, rvec, _tvec = cv2.solvePnP(
                MODEL_POINTS_3D, pts_2d, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )
            if ok:
                rmat, _ = cv2.Rodrigues(rvec)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                pitch_deg = float(angles[0])
                yaw_deg = float(angles[1])
                roll_deg = float(angles[2])
                if abs(pitch_deg) > 90.0:
                    pitch_deg = (180.0 - pitch_deg) if pitch_deg > 0.0 else (-180.0 - pitch_deg)

            iris_down = False
            if len(lm) > 473:
                l_ratio = (lm[468].y - lm[159].y) / max(1e-5, lm[145].y - lm[159].y)
                r_ratio = (lm[473].y - lm[386].y) / max(1e-5, lm[374].y - lm[386].y)
                if 0.68 < (l_ratio + r_ratio) * 0.5 < 1.35:
                    iris_down = True

            if pitch_deg < -12.0 or iris_down:
                gaze_zone = "LOOKING_DOWN_NOTES"
                alerts.append("GAZE_AVOIDANCE")
            elif abs(yaw_deg) <= 18.0 and -12.0 <= pitch_deg <= 15.0:
                gaze_zone = "AUDIENCE_CENTER"
            elif 18.0 < abs(yaw_deg) <= 35.0 and -12.0 <= pitch_deg <= 15.0:
                gaze_zone = "AUDIENCE_SIDES"
            else:
                gaze_zone = "LOOKING_AT_SLIDE_OR_AWAY"
                alerts.append("GAZE_AVOIDANCE")

        gesture_state = "OPEN_EXPRESSIVE"
        gesture_energy = 0.55

        if self._pose is not None:
            pose_res = self._pose.process(rgb)
            if pose_res.pose_landmarks:
                plm = pose_res.pose_landmarks.landmark
                shoulder_w = max(0.05, abs(plm[11].x - plm[12].x))
                wx = (plm[15].x + plm[16].x) / (2.0 * shoulder_w)
                wy = (plm[15].y + plm[16].y) / (2.0 * shoulder_w)
                self._wrist_history.append((wx, wy))

                if len(self._wrist_history) >= 4:
                    pts = np.array(self._wrist_history, dtype=np.float32)
                    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                    mean_vel = float(np.mean(diffs))
                    bbox_area = float((np.max(pts[:, 0]) - np.min(pts[:, 0])) * (np.max(pts[:, 1]) - np.min(pts[:, 1])))
                    gesture_energy = float(np.clip(mean_vel * 8.0 + bbox_area * 1.5, 0.0, 1.0))

                    if gesture_energy < 0.12:
                        gesture_state = "FROZEN_POSTURE"
                    elif mean_vel > 0.16 and bbox_area < 0.04:
                        gesture_state = "NERVOUS_FIDGETING"
                    else:
                        gesture_state = "OPEN_EXPRESSIVE"

        return VisionResult(
            gaze_zone=gaze_zone,
            head_yaw_deg=round(yaw_deg, 1),
            head_pitch_deg=round(pitch_deg, 1),
            head_roll_deg=round(roll_deg, 1),
            gesture_state=gesture_state,
            gesture_energy=round(gesture_energy, 3),
            alerts=alerts,
        )

    @staticmethod
    def _default_result() -> VisionResult:
        return VisionResult("AUDIENCE_CENTER", 0.0, 0.0, 0.0, "OPEN_EXPRESSIVE", 0.55, [])
