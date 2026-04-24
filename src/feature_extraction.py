import numpy as np
from math import hypot
from collections import deque
import logging
from typing import List, Dict, Optional, Tuple

# Configure logger
logger = logging.getLogger(__name__)
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    logger.addHandler(_h)
logger.setLevel(logging.INFO)

# -----------------------------
# Dynamic landmark index config
# -----------------------------
INDICES: Dict[str, object] = {
    'left_eye': [33, 160, 158, 133, 153, 144],
    'right_eye': [362, 385, 387, 263, 373, 380],
    'mouth': [78, 308, 13, 14, 87, 317, 82, 81],
    'left_iris': [474, 475, 476, 477],
    'right_iris': [469, 470, 471, 472],
    'cheeks': (234, 454),
    'anchors': {
        'left_eye_left': 33, 'left_eye_right': 133, 'left_eye_top': 159, 'left_eye_bottom': 145,
        'right_eye_left': 362, 'right_eye_right': 263, 'right_eye_top': 386, 'right_eye_bottom': 374,
    },
}


def _get_indices(name: str) -> List[int]:
    return list(INDICES.get(name, []))


def _has_iris(n_points: int) -> bool:
    return n_points >= 478  # refine_landmarks provides iris


# -----------------------------
# EAR / MAR utilities
# -----------------------------
def _dist(a, b) -> float:
    return float(round(hypot(a[0] - b[0], a[1] - b[1]), 4))


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """Compute EAR with ordering [L, upperL, upperR, R, lowerR, lowerL].
    Uses same-side vertical distances so EAR -> 0 as eyes close.
    """
    try:
        if eye is None or len(eye) < 6:
            return 0.0
        # vertical distances on the same side
        A = _dist(eye[1], eye[5])  # upperL - lowerL
        B = _dist(eye[2], eye[4])  # upperR - lowerR
        # horizontal eye width
        C = _dist(eye[0], eye[3])  # left - right
        ear = (A + B) / (2.0 * C) if C > 0 else 0.0
        return float(max(0.0, min(0.9, ear)))
    except Exception as ex:
        logger.debug(f"eye_aspect_ratio error: {ex}")
        return 0.0


def mouth_aspect_ratio(mouth: np.ndarray) -> float:
    """Compute MAR given 8 (x,y) points for inner mouth."""
    try:
        if mouth is None or len(mouth) < 8:
            return 0.0
        A = _dist(mouth[2], mouth[6])
        B = _dist(mouth[3], mouth[5])
        C = _dist(mouth[0], mouth[4])
        return float((A + B) / (2.0 * C)) if C > 0 else 0.0
    except Exception as ex:
        logger.debug(f"mouth_aspect_ratio error: {ex}")
        return 0.0


def _safe_take(points: np.ndarray, idxs: List[int]) -> Optional[np.ndarray]:
    try:
        valid = [i for i in idxs if 0 <= i < len(points)]
        if len(valid) < len(idxs):
            # partial occlusion or outdated indices
            if len(valid) < max(3, len(idxs) // 2):
                return None
        return np.array([points[i] for i in valid])
    except Exception:
        return None


def compute_ear_mar(landmarks: List[Tuple[float, float]]):
    """Compute EAR and MAR from MediaPipe landmarks (468+ points). Robust to occlusions."""
    try:
        if landmarks is None or len(landmarks) < 300:
            return None, None
        pts = np.asarray(landmarks)
        left = _safe_take(pts, _get_indices('left_eye'))
        right = _safe_take(pts, _get_indices('right_eye'))
        mouth = _safe_take(pts, _get_indices('mouth'))
        if left is None or right is None or mouth is None:
            return None, None
        ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
        mar = mouth_aspect_ratio(mouth)
        return ear, mar
    except Exception as ex:
        logger.error(f"compute_ear_mar failed: {ex}")
        return None, None


def compute_cheek_expansion(landmarks):
    """Distance between cheeks — useful for yawning detection."""
    try:
        if landmarks is None or len(landmarks) < 400:
            return None
        pts = np.asarray(landmarks)
        l_idx, r_idx = INDICES['cheeks']
        if l_idx >= len(pts) or r_idx >= len(pts):
            return None
        return float(np.linalg.norm(pts[l_idx] - pts[r_idx]))
    except Exception as ex:
        logger.debug(f"compute_cheek_expansion error: {ex}")
        return None


def detect_hand_movement(hand_landmarks) -> bool:
    """Backward-compatible helper used by older tests and code paths."""
    try:
        return bool(hand_landmarks and len(hand_landmarks) > 0)
    except Exception:
        return False


# -----------------------------
# Eye template calibration
# -----------------------------
def compute_eye_template(landmarks_list: List[List[Tuple[float, float]]], min_ear: float = 0.18):
    """Compute normalized eye template from multiple frames.
    Filters out frames with suspected closed eyes (EAR < min_ear).
    """
    try:
        if not landmarks_list:
            return None
        pts_keep = []
        for lm in landmarks_list:
            if lm is None or len(lm) < 400:
                continue
            ear, _ = compute_ear_mar(lm)
            if ear is None:
                continue
            if ear >= min_ear:
                pts_keep.append(np.asarray(lm))
        if not pts_keep:
            logger.info("compute_eye_template: no valid open-eye samples; using all frames as fallback")
            pts_keep = [np.asarray(lm) for lm in landmarks_list if lm is not None and len(lm) >= 400]
            if not pts_keep:
                return None
        stacked = np.stack(pts_keep, axis=0)  # (frames, pts, 2)
        mean_pts = np.mean(stacked, axis=0)
        xs, ys = mean_pts[:, 0], mean_pts[:, 1]
        minx, maxx = float(np.min(xs)), float(np.max(xs))
        miny, maxy = float(np.min(ys)), float(np.max(ys))
        w, h = (maxx - minx) or 1.0, (maxy - miny) or 1.0
        left = _safe_take(mean_pts, _get_indices('left_eye'))
        right = _safe_take(mean_pts, _get_indices('right_eye'))
        if left is None or right is None:
            return None
        left_norm = (left - [minx, miny]) / [w, h]
        right_norm = (right - [minx, miny]) / [w, h]
        tmpl = {'left': left_norm.astype(np.float32), 'right': right_norm.astype(np.float32)}
        logger.info(f"compute_eye_template: used {len(pts_keep)} frames")
        return tmpl
    except Exception as ex:
        logger.error(f"compute_eye_template failed: {ex}")
        return None


def compute_eye_mse(landmarks, template):
    """Compare current eyes to calibrated template (open eyes). Optimized for minimal allocations."""
    try:
        if template is None or landmarks is None:
            return None
        pts = np.asarray(landmarks)
        n = len(pts)
        if n < 400:
            return None
        xs, ys = pts[:, 0], pts[:, 1]
        minx, maxx = float(np.min(xs)), float(np.max(xs))
        miny, maxy = float(np.min(ys)), float(np.max(ys))
        w, h = (maxx - minx) or 1.0, (maxy - miny) or 1.0
        left = _safe_take(pts, _get_indices('left_eye'))
        right = _safe_take(pts, _get_indices('right_eye'))
        if left is None or right is None:
            return None
        left_norm = (left - [minx, miny]) / [w, h]
        right_norm = (right - [minx, miny]) / [w, h]
        lmse = float(np.mean((left_norm - template['left']) ** 2))
        rmse = float(np.mean((right_norm - template['right']) ** 2))
        return (lmse + rmse) / 2.0
    except Exception as ex:
        logger.debug(f"compute_eye_mse error: {ex}")
        return None


# -----------------------------
# Blink detection
# -----------------------------
def detect_blink_from_history(ear_history: deque, ear_threshold: float = 0.20, drop_thresh: float = 0.04, window: int = 8) -> bool:
    """Detect blink based on EAR drop in recent history (tuned)."""
    try:
        if not ear_history or len(ear_history) < 4:
            return False
        arr = list(ear_history)
        recent = arr[-1]
        prev = arr[-min(len(arr), window):-1]
        if not prev:
            return False
        prev_median = float(np.median(prev))
        return (prev_median - recent) > drop_thresh and recent < ear_threshold
    except Exception as ex:
        logger.debug(f"detect_blink_from_history error: {ex}")
        return False


# -----------------------------
# Iris-based gaze estimation (improved)
# -----------------------------
def compute_iris_gaze(landmarks) -> str:
    """Estimate gaze using iris landmarks with a center-referenced vector.
    Prioritize horizontal (left/right) with lenient thresholds to avoid missing away gazes.
    """
    try:
        if landmarks is None or len(landmarks) < 400:
            return 'unknown'
        pts = np.asarray(landmarks)
        n = len(pts)
        anchors = INDICES['anchors']

        def eye_vec(left_corner_idx, right_corner_idx, top_idx, bottom_idx, iris_idxs=None):
            L = pts[left_corner_idx]
            R = pts[right_corner_idx]
            T = pts[top_idx]
            B = pts[bottom_idx]
            eye_center = (L + R + T + B) / 4.0
            width = np.linalg.norm(R - L) + 1e-6
            if iris_idxs and all((i < n) for i in iris_idxs):
                iris_center = np.mean(pts[iris_idxs], axis=0)
            else:
                iris_center = eye_center
            v = (iris_center - eye_center) / width
            return v

        if _has_iris(n):
            vL = eye_vec(anchors['left_eye_left'], anchors['left_eye_right'], anchors['left_eye_top'], anchors['left_eye_bottom'], _get_indices('left_iris'))
            vR = eye_vec(anchors['right_eye_left'], anchors['right_eye_right'], anchors['right_eye_top'], anchors['right_eye_bottom'], _get_indices('right_iris'))
        else:
            vL = eye_vec(anchors['left_eye_left'], anchors['left_eye_right'], anchors['left_eye_top'], anchors['left_eye_bottom'])
            vR = eye_vec(anchors['right_eye_left'], anchors['right_eye_right'], anchors['right_eye_top'], anchors['right_eye_bottom'])

        v = (vL + vR) / 2.0
        x, y = float(v[0]), float(v[1])
        ax, ay = abs(x), abs(y)

        # Lenient horizontal threshold first, then vertical
        x_thr = 0.12
        y_thr = 0.20
        if ax > x_thr and ax >= ay * 0.9:
            return 'right' if x > 0 else 'left'
        if ay > y_thr and ay > ax * 1.1:
            return 'down' if y > 0 else 'up'
        return 'center'
    except Exception as ex:
        logger.debug(f"compute_iris_gaze error: {ex}")
        return 'unknown'


# -----------------------------
# Master function
# -----------------------------
def analyze_eye_movements(landmarks, prev_ear: Optional[float] = None, ear_history: Optional[deque] = None, ear_threshold: float = 0.20, template=None, fps: float = 20.0):
    """
    Returns:
      - ear: eye aspect ratio (smoothed)
      - blink: True if blink detected
      - closed: True if eyes currently closed
      - gaze: 'center','left','right','up','down','unknown'
      - closed_frames: consecutive closed frames
      - mse: error vs template
      - spectacles: True if template mismatch suggests spectacles
    """
    try:
        if landmarks is None or len(landmarks) < 300:
            return None, False, False, 'unknown', 0, None, False

        # initialize function-level MSE history for spectacles detection
        if not hasattr(analyze_eye_movements, '_mse_hist'):
            analyze_eye_movements._mse_hist = deque(maxlen=60)

        pts = np.asarray(landmarks)
        left = _safe_take(pts, _get_indices('left_eye'))
        right = _safe_take(pts, _get_indices('right_eye'))
        if left is None or right is None:
            return None, False, False, 'unknown', 0, None, False
        ear_raw_left = eye_aspect_ratio(left)
        ear_raw_right = eye_aspect_ratio(right)
        ear_raw = (ear_raw_left + ear_raw_right) / 2.0

        if ear_history is None:
            ear_history = deque()

        # EMA smoothing to reduce jitter but preserve valleys
        alpha = float(max(0.25, min(0.6, 10.0 / max(10.0, fps))))
        prev_smoothed = ear_history[-1] if len(ear_history) > 0 else None
        if prev_smoothed is None:
            ear_smoothed = ear_raw
        else:
            ear_smoothed = float(alpha * ear_raw + (1.0 - alpha) * prev_smoothed)

        # Adaptive open baseline from top 25% of last ~5s
        history_window = int(max(20, min(5.0, 5.0) * fps))  # 5 seconds
        window_vals = list(ear_history)[-history_window:]
        open_baseline = None
        if len(window_vals) >= max(10, int(0.5 * fps)):
            med_all = float(np.median(window_vals))
            filtered = [v for v in window_vals if v > med_all * 0.75]
            consider = filtered if len(filtered) >= 5 else window_vals
            consider_sorted = sorted(consider, reverse=True)
            top_chunk = consider_sorted[: max(3, len(consider_sorted) // 4)]
            if top_chunk:
                open_baseline = float(np.median(top_chunk))

        # Effective threshold
        effective_thr = ear_threshold
        if open_baseline is not None:
            adaptive_thr = min(open_baseline * 0.78, open_baseline - 0.01)
            effective_thr = max(0.10, min(max(adaptive_thr, ear_threshold * 0.9), 0.9))

        # Blink detection: drop, valley, baseline crossing
        blink_candidate = False
        prev1 = ear_history[-1] if len(ear_history) >= 1 else None
        prev2 = ear_history[-2] if len(ear_history) >= 2 else None
        if prev1 is not None and (prev1 - ear_smoothed) > max(0.045, 0.20 * (open_baseline or prev1)) and ear_smoothed < (effective_thr - 0.012):
            blink_candidate = True
        if not blink_candidate and prev2 is not None and prev1 is not None:
            if prev2 > prev1 and ear_smoothed > prev1 and prev1 < effective_thr and (prev2 - prev1) > 0.035 and (ear_smoothed - prev1) > 0.030:
                blink_candidate = True
        if not blink_candidate and open_baseline is not None and prev1 is not None:
            if prev1 > open_baseline * 0.85 and ear_smoothed < open_baseline * 0.65:
                blink_candidate = True

        # Edge-triggered blink event with hysteresis, keyed by history instance
        if not hasattr(analyze_eye_movements, '_blink_states'):
            analyze_eye_movements._blink_states = {}
        # detect whether caller supplied a persistent history
        history_supplied = ear_history is not None
        if not history_supplied:
            # ear_history was created above if None, but for state key use a shared default
            hist_key = 'default'
        else:
            hist_key = id(ear_history)
        state = analyze_eye_movements._blink_states.get(hist_key, {'in_blink': False})
        margin_down = 0.010  # enter blink when going below thr - margin
        margin_up = 0.020    # exit blink when going above thr + margin

        blink = False
        if not state.get('in_blink', False):
            if blink_candidate or ear_smoothed < (effective_thr - margin_down):
                blink = True  # fire once on entry
                state['in_blink'] = True
        else:
            # already in blink; wait to reopen sufficiently before allowing next blink
            if ear_smoothed > (effective_thr + margin_up):
                state['in_blink'] = False

        analyze_eye_movements._blink_states[hist_key] = state

        # Update history
        ear_history.append(float(ear_smoothed))
        max_len = int(5.0 * fps)
        while len(ear_history) > max_len:
            ear_history.popleft()

        # Closed eye evaluation using effective threshold
        closed = ear_smoothed < (effective_thr - 0.015)
        closed_frames = 0
        for v in reversed(ear_history):
            if v < (effective_thr - 0.015):
                closed_frames += 1
            else:
                break

        # Gaze
        gaze = compute_iris_gaze(landmarks)
        if gaze == 'unknown':
            gaze = 'center'

        # MSE vs template with spectacles detection (stable over frames)
        mse = compute_eye_mse(landmarks, template) if template is not None else None
        spectacles = False
        if mse is not None:
            analyze_eye_movements._mse_hist.append(mse)
            recent_mse = list(analyze_eye_movements._mse_hist)[-int(2.0 * fps):]  # last 2 seconds
            if recent_mse:
                mean_mse = float(np.mean(recent_mse))
                high_frac = float(np.mean([1.0 if m > 0.030 else 0.0 for m in recent_mse]))
                if mean_mse > 0.035 and high_frac > 0.6:
                    spectacles = True
                    effective_thr_adj = effective_thr + 0.04
                    closed = ear_smoothed < (effective_thr_adj - 0.005)

        return float(ear_smoothed), bool(blink), bool(closed), str(gaze), int(closed_frames), (None if mse is None else float(mse)), bool(spectacles)
    except Exception as ex:
        logger.error(f"analyze_eye_movements failed: {ex}")
        return None, False, False, 'unknown', 0, None, False


# -----------------------------
# Utility: choose primary face (largest bbox)
# -----------------------------
def select_primary_face(landmarks_list: List[List[Tuple[float, float]]]) -> Optional[List[Tuple[float, float]]]:
    try:
        if not landmarks_list:
            return None
        best = None
        best_area = -1
        for lm in landmarks_list:
            if lm is None or len(lm) < 100:
                continue
            pts = np.asarray(lm)
            xs, ys = pts[:, 0], pts[:, 1]
            w = float(np.max(xs) - np.min(xs))
            h = float(np.max(ys) - np.min(ys))
            area = w * h
            if area > best_area:
                best_area = area
                best = lm
        return best
    except Exception as ex:
        logger.debug(f"select_primary_face error: {ex}")
        return None
