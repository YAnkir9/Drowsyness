# Drowsiness Monitor – Code Reference

This document gives you **copy‑pasteable code samples** and **clear explanations** for the main pieces of the project.

Use this when you want to quickly understand or reuse parts of the app without digging through all the source files.

---

## 1. High‑Level Architecture

- `app.py` – Streamlit UI, webcam loop, calls MediaPipe, extracts features, detects events, calls rule engine, writes logs, and renders the Session Summary page.
- `src/landmark_detection.py` – wraps MediaPipe Face Mesh / Iris / Hands and (optionally) CLAHE preprocessing for low‑light robustness.
- `src/feature_extraction.py` – computes EAR (eyes), MAR (mouth), cheek expansion, gaze features, calibration template, spectacles flag, etc.
- `src/rules.py` – rule engine; turns primitive events (blink, yawn, gaze away, etc.) into alerts + overall level/condition, with adaptive thresholds.
- `src/recorder.py` – per‑frame CSV + video recording (`session_frames.csv` + video file).
- `src/logging_utils.py` – driver log (`driver_alert_log.csv`) + hand log (`hand_detection_log.csv`) writers.
- `docs/*.md` – architecture (`LOGIC.md`), data formats (`DATA_SCHEMAS.md`), applications (`APPLICATIONS.md`), and this code reference.

Typical flow per frame (Live page):

1. Grab a frame from OpenCV.
2. Detect face and hand landmarks (MediaPipe) using `init_detectors()`.
3. Convert landmarks to EAR/MAR, gaze, cheek expansion, etc. (`feature_extraction`).
4. Turn those into events (Blink, LongEyeClose, Yawn, GazeAway, HeadMove, HandMove, HandNearFace, NoFace).
5. Pass events + context (`bpm`, `closed_frames`, `gaze_dwell_s`, etc.) into `RuleEngine.evaluate`.
6. Show alerts and overall `level`/`condition` on the UI and write per‑frame + aggregated logs.

### 1.1 Module relations (who talks to whom)

- `app.py`
    - **Depends on**
        - `src/landmark_detection.py` for raw landmarks (face + hands).
        - `src/feature_extraction.py` for EAR, MAR, gaze, and calibration template.
        - `src/rules.py` for rule evaluation and driver state summarization.
        - `src/recorder.py` for per‑frame CSV + video.
        - `src/logging_utils.py` for driver log + hand log.
    - **Provides**
        - Real‑time events (`Blink`, `Yawn`, `Eye Close`, `Gaze Away`, `Head Move`, `Hand Move`, `Hand Near Face`, `No Face`).
        - Context (`bpm`, `closed_frames`, `gaze_dwell_s`, `driving_duration_s`, `lighting_factor`, `time_of_day_factor`).
        - Session‑scoped state in `st.session_state`.

- `src/landmark_detection.py`
    - **Inputs:** BGR frame from OpenCV.
    - **Outputs:**
        - 2D face landmarks array `[(x, y), ...]`.
        - Per‑hand landmarks + confidence.
    - **Used by:** `app.py` (for all face and hand geometry).

- `src/feature_extraction.py`
    - **Inputs:** landmark arrays from `landmark_detection`.
    - **Outputs:** EAR, MAR, cheek expansion, gaze label, blink boolean, closed eye state, closed frame count, template MSE, spectacles flag.
    - **Used by:** `app.py` to turn geometry → detections and calibration state.

- `src/rules.py`
    - **Inputs:** per‑frame events (from `app.py`) + context + accumulated state.
    - **Outputs:** mapped alerts (with `[WARN]/[CRIT]`), global `level`, and `condition`.
    - **Used by:** `app.py` to drive UI alerts and logging.

- `src/recorder.py`
    - **Inputs:** video frames + metrics + alerts from `app.py`.
    - **Outputs:** `session_frames.csv` + session video file.

- `src/logging_utils.py`
    - **Inputs:** metrics, alerts, and hand counts.
    - **Outputs:** `driver_alert_log.csv`, `hand_detection_log.csv`, plus optional `report.txt`.

At a high level:

- **Data path:** Camera → `landmark_detection` → `feature_extraction` → `app.py` events/context → `RuleEngine` → alerts → logs.
- **Control path:** Streamlit reruns `app.py` on every UI interaction, but the *state* (queues, calibration, histories) stays in `st.session_state`.

### 1.3 Data-flow diagram

The following diagram shows how data moves across modules:

```mermaid
flowchart LR
    subgraph Input
        C[Camera (OpenCV)]
    end

    subgraph Detection
        L[landmark_detection.py\nFace Mesh + Hands]
    end

    subgraph Features
        F[feature_extraction.py\nEAR, MAR, Gaze, Cheek, Template]
    end

    subgraph Orchestration
        A[app.py\nStreamlit loop + events + state]
    end

    subgraph Rules
        R[rules.py\nRuleEngine]
    end

    subgraph Logging
        Rec[recorder.py\nPer-frame CSV + Video]
        Log[logging_utils.py\nDriver + Hand Logs]
    end

    subgraph Output
        UI[Streamlit UI\nLive View + Summary]
        CSV[CSV Files\nsession_frames / aggregated / logs]
        VID[Recorded Video]
    end

    C --> L --> F --> A
    A --> R
    R --> A
    A --> Rec --> CSV
    A --> Log --> CSV
    A --> UI
    Rec --> VID
```

### 1.2 Conceptual state models

- **Driver state:**
    - Tracked as `summary['level']` and `summary['condition']` from `RuleEngine.evaluate`.
    - Condition ∈ {`Focused`, `Tired`, `Drowsy`, `Distracted`}.
    - Level ∈ {`Low`, `Medium`, `High`}.

- **Events:**
    - One‑shot tuples emitted per frame, e.g. `('Yawn', ts)`, `('Gaze Away LEFT', ts)`.
    - Stored in deques/lists in `st.session_state` (`blink_events`, `yawn_events`, `gaze_events`, `head_move_events`, `hand_move_events`, `no_face_events`, etc.).
    - Used directly by `RuleEngine` for frequency/rate rules.

- **Rule context (`ctx`):**
    - A dict passed into `RuleEngine.evaluate` every frame, for example:

        ```python
        ctx = {
                'now': time.time(),
                'bpm': blink_bpm,
                'closed_frames': int(closed_frames),
                'gaze_dwell_s': gaze_dwell_s,
                'driving_duration_s': driving_seconds,
                'lighting_factor': lighting_factor,
                'time_of_day_factor': tod_factor,
                'frame_w': frame_w,
                'frame_h': frame_h,
                'hand_face_dist_px': min_hand_face_dist,
        }
        ```

- **Logs and CSVs:**
    - `session_frames.csv` – per‑frame view (what the detector saw each frame).
    - `aggregated_session.csv` – rolling counts (how many blinks/yawns/etc). 
    - `driver_alert_log.csv` – human‑readable alert stream.
    - `hand_detection_log.csv` – hand detection history.
    - `session_video.*` – visual ground truth.

---

## 2. Landmark Detection (Face, Iris & Hands)

**File:** `src/landmark_detection.py`

MediaPipe is initialized once at startup, then reused every frame.

```python
# Pseudo‑snippet for detector init
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

_face = None
_hand = None


def init_detectors():
    global _face, _hand
    if _face is None:
        _face = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    if _hand is None:
        _hand = mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return _face, _hand
```

Low‑light hand detection with optional CLAHE (used for the grayscale/CLAHE view):

```python
import cv2


def detect_hand_landmarks(frame_bgr, use_clahe: bool = False):
    """Returns MediaPipe Hands results for the given BGR frame."""
    if use_clahe:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        img_rgb = cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2RGB)
    else:
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    results = _hand.process(img_rgb)
    return results  # use results.multi_hand_landmarks

```

Face landmark detection (conceptual pattern used by `app.py`):

```python
def detect_face_landmarks(frame_bgr):
    """Return 2D landmark array (N, 2) in pixel coordinates or None."""
    h, w = frame_bgr.shape[:2]
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = _face.process(img_rgb)
    if not results.multi_face_landmarks:
        return None

    face_landmarks = results.multi_face_landmarks[0]
    pts = []
    for lm in face_landmarks.landmark:
        x = int(lm.x * w)
        y = int(lm.y * h)
        pts.append((x, y))
    return np.array(pts, dtype=np.float32)
```

---

## 3. EAR & MAR Feature Extraction

**File:** `src/feature_extraction.py`

### 3.1. Eye Aspect Ratio (EAR)

```python
import numpy as np

# Example landmark index groups (MediaPipe Face Mesh)
INDICES = {
    'left_eye':  [33, 160, 158, 133, 153, 144],
    'right_eye': [362, 385, 387, 263, 373, 380],
    'mouth':     [78, 308, 13, 14, 17, 0],
}


def eye_aspect_ratio(eye_points):
    """Compute EAR for a single eye from 6 landmark points.

    eye_points: list/array of 6 (x, y) pairs.
    """
    p1, p2, p3, p4, p5, p6 = eye_points
    # vertical distances
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    # horizontal distance
    h  = np.linalg.norm(p1 - p4)
    ear = (v1 + v2) / (2.0 * h + 1e-6)
    return ear
```

### 3.2. Mouth Aspect Ratio (MAR) for Yawn

```python

def mouth_aspect_ratio(mouth_points):
    """Compute MAR from mouth landmarks.

    mouth_points: array of shape (N, 2) with (x, y) coordinates.
    """
    # Example: use outer corners and upper/lower lip midpoints
    left, right, top, bottom = mouth_points
    vertical = np.linalg.norm(top - bottom)
    horizontal = np.linalg.norm(left - right)
    mar = vertical / (horizontal + 1e-6)
    return mar
```

Combined EAR + MAR per frame:

```python

def compute_ear_mar(face_landmarks_2d):
    """Given 2D face landmarks (array of [x, y]),
    return (ear, mar) for this frame or (None, None) if missing."""
    if face_landmarks_2d is None:
        return None, None

    # Gather indices
    li = INDICES['left_eye']
    ri = INDICES['right_eye']
    mi = INDICES['mouth']

    left_eye_pts = face_landmarks_2d[li]
    right_eye_pts = face_landmarks_2d[ri]

    # Example: first four mouth indices: [left, right, top, bottom]
    mouth_pts = face_landmarks_2d[mi[:4]]

    ear_left = eye_aspect_ratio(left_eye_pts)
    ear_right = eye_aspect_ratio(right_eye_pts)
    ear = (ear_left + ear_right) / 2.0

    mar = mouth_aspect_ratio(mouth_pts)
    return ear, mar

```

Additional features commonly used by the app:

```python
def compute_cheek_expansion(face_landmarks_2d):
    """Estimate cheek puffing / expansion.

    Typically uses landmark pairs on both cheeks and measures
    distance relative to a neutral baseline to help distinguish
    yawns from speech or other expressions.
    """
    # pseudo‑code – see src/feature_extraction.py for real indices
    left_cheek  = face_landmarks_2d[LEFT_CHEEK_IDX]
    right_cheek = face_landmarks_2d[RIGHT_CHEEK_IDX]
    nose        = face_landmarks_2d[NOSE_IDX]

    left_dist = np.linalg.norm(left_cheek - nose)
    right_dist = np.linalg.norm(right_cheek - nose)
    expansion = (left_dist + right_dist) / 2.0
    return expansion
```

---

## 4. Yawn Detection (General Thresholds)

**File:** `app.py`

Yawn is detected purely from MAR crossing a **fixed general threshold** for a **minimum duration**, with a cooldown so one long yawn doesn’t create many duplicates.

Key constants:

```python
EAR_THRESHOLD = 0.25        # for eye‑close detection
MAR_THRESHOLD = 0.55        # general MAR threshold for yawn
YAWN_MIN_SECONDS = 0.7      # how long MAR must stay above threshold
YAWN_COOLDOWN = 4.0         # seconds between yawn alerts
```

Session‑state variables (simplified):

```python
# in app.py, after Streamlit session_state setup
if 'yawn_events' not in st.session_state:
    st.session_state['yawn_events'] = deque()
if 'last_yawn_time' not in st.session_state:
    st.session_state['last_yawn_time'] = 0.0
if 'yawn_active' not in st.session_state:
    st.session_state['yawn_active'] = False
if 'yawn_start_time' not in st.session_state:
    st.session_state['yawn_start_time'] = 0.0
```

Per‑frame yawn logic (simplified):

```python
now_t = time.time()
frame_events = []

# mar comes from compute_ear_mar(...)
if mar is not None:
    yawn_thr = MAR_THRESHOLD
    yawn_min_s = YAWN_MIN_SECONDS

    # show overlay for debugging
    cv2.putText(
        img_rgb,
        f"MAR: {mar:.3f} Thr: {yawn_thr:.3f}",
        (10, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # duration‑based yawn episode
    if mar >= yawn_thr:
        if not st.session_state['yawn_active']:
            st.session_state['yawn_active'] = True
            st.session_state['yawn_start_time'] = now_t
        else:
            dur = now_t - st.session_state['yawn_start_time']
            # only count yawn once per episode + cooldown
            if (
                dur >= yawn_min_s
                and now_t - st.session_state['last_yawn_time'] >= YAWN_COOLDOWN
            ):
                st.session_state['yawn_events'].append(now_t)
                st.session_state['last_yawn_time'] = now_t
                frame_events.append(('Yawn', now_t))
                cv2.putText(
                    img_rgb,
                    'Yawn',
                    (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                beep_alert()
    else:
        # reset when mouth closes
        st.session_state['yawn_active'] = False
        st.session_state['yawn_start_time'] = 0.0
```

**How to tune it for your face/camera:**

1. Run the app and look at the overlay `MAR: 0.xxx Thr: 0.55`.
2. Check MAR when your mouth is relaxed vs when you do a big yawn.
3. If your yawn MAR is, say, 0.70 and relaxed MAR is 0.48, a threshold in the 0.55–0.60 range will work.
4. If yawns are missed, **lower** `MAR_THRESHOLD` slightly or **shorten** `YAWN_MIN_SECONDS` (e.g. 0.5).

Cheek expansion (`compute_cheek_expansion`) can also be monitored from `feature_extraction.py` to
further disambiguate yawns (sharp vertical opening + modest cheek expansion) from other expressions.

---

## 5. Blink & Eye‑Close Detection

**File:** `src/feature_extraction.py` and `app.py`

A high‑level example of how EAR and blink/eye‑close state is used:

```python
# feature_extraction.py (conceptual)

def analyze_eye_movements(
    landmarks_2d,
    prev_ear: float,
    ear_history: deque,
    ear_threshold: float,
    template,
    fps: float = 20.0,
):
    ear, _ = compute_ear_mar(landmarks_2d)
    if ear is None:
        return None, False, False, None, 0, None, False

    ear_history.append(ear)

    is_closed = ear < ear_threshold
    just_blinked = False

    if prev_ear is not None and prev_ear >= ear_threshold and is_closed:
        just_blinked = True

    # closed_frames is derived at app level by counting consecutive closed frames
    return ear, just_blinked, is_closed, None, 0, None, False
```

In `app.py` the EAR is used like this:

```python
closed_frames = 0

if ear is not None:
    if ear < EAR_THRESHOLD:
        closed_frames += 1
    else:
        if closed_frames >= SLOW_CLOSE_FRAMES:
            frame_events.append(('LongEyeClose', now_t))
        closed_frames = 0
```

`RuleEngine` later turns `blink_events` and `LongEyeClose` into **tired** / **drowsy** alerts.

Blink events are stored as timestamped entries in `st.session_state['blink_events']` and used
both for **blink per minute (BPM)** computation and for the rule engine’s fatigue scoring.

```python
# in app.py (conceptual blink storage)

if just_blinked:
    st.session_state['blink_events'].append(now_t)


def compute_blink_bpm(window_s: float = 60.0) -> float:
    """Compute blinks per minute over the last window_s seconds."""
    now = time.time()
    events = st.session_state.get('blink_events', [])
    recent = [t for t in events if now - t <= window_s]
    if not recent:
        return 0.0
    return len(recent) * (60.0 / window_s)
```

---

## 6. Rule Engine Usage

**File:** `src/rules.py`

The rule engine takes **events** + **context** and returns a simplified summary:

```python
from src.rules import RuleEngine

engine = RuleEngine()

# Every frame in app.py
ctx_rules = {
    'now': now_t,
    'bpm': blink_bpm,               # from blink_timestamps over last 60s
    'closed_frames': int(closed_frames),
    'gaze_dwell_s': gaze_dwell_s,   # seconds looking away
    # optional:
    # 'driving_duration_s': driving_seconds,
    # 'lighting_factor': lighting_factor,
    # 'time_of_day_factor': tod_factor,
}

summary = engine.evaluate(frame_events, gray_alerts_frame, ctx_rules, st.session_state)

# summary example:
# {
#   'alerts': ["Look Forward Now!", "Frequent Yawning"],
#   'level': 'Medium',
#   'condition': 'Tired',
# }

st.session_state['alert_level'] = summary['level']
st.session_state['driver_condition'] = summary['condition']
```

Yawn‑specific part inside the rule engine (conceptual):

```python
# rule_engine.transform() pseudo‑code

# 1) Coalesce yawn timestamps so one long yawn becomes one event
coalesced = []
last_ts = -1e12
for ts in sorted(state.get('yawn_events', [])):
    if ts - last_ts >= self.yawn_refractory_s:
        coalesced.append(ts)
        last_ts = ts

# 2) Compute yawn rates in different windows
recent_30s = [t for t in coalesced if now - t <= 30.0]
recent_120s = [t for t in coalesced if now - t <= 120.0]

# 3) Turn into messages with warn/crit thresholds
if len(recent_120s) >= self.yawn_rate_crit_count:
    alerts.append('[CRIT] Excessive Yawning')
elif len(recent_30s) >= self.yawn_burst_count:
    alerts.append('[CRIT] Repeated Yawns')
elif len(recent_120s) >= self.yawn_rate_warn_count:
    alerts.append('[WARN] Elevated Yawning Rate')

```

Head movement and gaze‑away integration (conceptual):

```python
# Events from app.py
# ('HeadMove', t) when head displacement exceeds HEAD_MOVE_THRESHOLD * face_width
# ('GazeAway', t, direction) when iris/gaze dwell exceeds AWAY_REQUIRED_SECONDS

recent_head_moves = [t for (name, t) in normal_events if name == 'HeadMove']
recent_gaze = [e for e in normal_events if e[0] == 'GazeAway']

if recent_head_moves:
    alerts.append('[WARN] Frequent Head Movements')

if recent_gaze:
    # prioritize critical gaze dwell first
    if ctx.get('gaze_dwell_s', 0.0) >= self.gaze_crit_s:
        alerts.append('[CRIT] Eyes Off Road Too Long')
    elif ctx.get('gaze_dwell_s', 0.0) >= self.gaze_warn_s:
        alerts.append('[WARN] Look Forward Now!')

```
```

---

## 7. Logging & Recorder

**File:** `src/recorder.py`, `src/logging_utils.py`

Per‑frame CSV + video recording (simplified pattern):

```python
from src.recorder import Recorder

# When session starts
session_dir = Path('logs') / 'session_20250101_120000'
recorder = Recorder(session_dir, fps=20)

# On each processed frame
recorder.write_frame(
    frame_bgr,
    ear=ear,
    mar=mar,
    hands_normal=hands_normal,
    hands_gray=hands_gray,
    ear_gray=ear_gray,
    mar_gray=mar_gray,
    alerts=frame_events,
    alerts_gray=gray_alerts_frame,
)

# On shutdown
recorder.stop()
```

Driver log (high‑level):

```python
from src.logging_utils import DriverLog

log = DriverLog(session_dir)
log.write(
    timestamp=time.time(),
    ear=ear,
    mar=mar,
    alert=summary['alerts'][0] if summary['alerts'] else '',
    fps=current_fps,
)
log.close()
```

Hand log initialization from `app.py`:

```python
from src.logging_utils import initialize_hand_log, log_hand_metrics

if not st.session_state['hand_log_initialized']:
    initialize_hand_log(session_dir)
    st.session_state['hand_log_initialized'] = True

# later per frame
log_hand_metrics(
    session_dir,
    mode='normal',
    hands_detected=hands_normal,
    confidence=hand_confidence,
)

Hand metrics are often combined with a **cooldown** in `app.py` so that transient
detections do not spam the hand presence counters or the rule engine.

```python
# app.py (conceptual, for normal RGB hands)

hands_present = hands_normal > 0
if hands_present and not st.session_state['prev_hands_present']:
    now_t = time.time()
    if now_t - st.session_state['last_hand_presence_time'] >= HAND_DETECT_COOLDOWN:
        st.session_state['hand_presence_events'].append(now_t)
        st.session_state['hands_normal_cumulative'] += 1
        st.session_state['last_hand_presence_time'] = now_t

st.session_state['prev_hands_present'] = hands_present
```
```

---

## 8. How to Reuse Pieces in Another Project

- **Only want EAR/MAR + yawn logic:**
  - Copy `INDICES`, `eye_aspect_ratio`, `mouth_aspect_ratio`, and `compute_ear_mar` from `src/feature_extraction.py`.
  - Copy the yawn block from `app.py` and adapt it to your own main loop.
- **Only want rule‑based alerts:**
  - Instantiate `RuleEngine` and send it your own events (`('Yawn', t)`, `('LongEyeClose', t)`, `('GazeAway', t)`, etc.).
- **Only want hand detection:**
  - Copy `init_detectors` and `detect_hand_landmarks` from `src/landmark_detection.py` and use the CLAHE path for low‑light robustness.

For even more background on thresholds, psychology, and CSV formats, also see:

- `docs/LOGIC.md` – narrative description of rules, adaptive factors, and driver condition scoring.
- `docs/DATA_SCHEMAS.md` – exact CSV columns and examples for every file the app writes.

This reference should give you a single place to look up **how** something is implemented and a ready‑to‑use **code sample** for each major part of the system.