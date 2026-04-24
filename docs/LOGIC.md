# System Logic and Architecture

This document summarizes how detections, rules, and logging work across the codebase.

- Capture and UI (app.py)
  - Streamlit orchestrates the Live pipeline, creates session directories and CSVs, and renders dual video streams (RGB + grayscale).
  - Per‑frame it:
    - Reads a frame via OpenCV and runs MediaPipe FaceMesh (iris enabled) and Hands.
    - Computes EAR/MAR and gaze using `src/feature_extraction.py`.
    - Detects one‑shot events: Blink, Eye Close (prolonged), Yawn, Gaze Away, Head Move, Hand Move, Hand Near Face, No Face.
    - Mirrors key alerts to a grayscale/CLAHE channel for robustness and logging.
    - Updates cumulative hand presence (normal) with cooldown and writes CSV rows via `Recorder`.
    - Builds a context for the rule engine (blink rate, gaze dwell, closed frames, timestamps) and calls `RuleEngine.evaluate`.
    - Displays simplified alerts, overall alert level, and driver condition in the sidebar; overlays active alerts on the video.

- Feature Extraction (src/feature_extraction.py)
  - EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio) from MediaPipe indices; robust to occlusion with safe indexing.
  - Adaptive EAR threshold from recent history; blink detection via drop/valley + hysteresis.
  - Iris‑assisted gaze estimation prioritizes horizontal “left/right” with lenient thresholds.
  - Calibration utilities build an eye template and MSE‑based spectacles detection; adjusts closed‑eye logic when spectacles detected.

- Landmark Detection (src/landmark_detection.py)
  - MediaPipe Face Mesh and Hands initialization helpers.
  - Hand detection pipeline includes optional CLAHE preprocessing for low light.
  - Returns hand landmarks and a confidence proxy from handedness classification.

- Rule Engine (src/rules.py)
  - Psychological defaults (NHTSA/AASM/SAE):
    - Microsleep: eye_close_crit_frames=60 (~3s @20fps)
    - Blink BPM: low=5, high=35
    - Gaze away: warn=1.5s, crit=3.0s; repeated gaze/head/hand‑near warnings in windows.
    - Yawn: bursts in 30s, frequency (30s), rate (120s); refined coalescing via yawn_refractory_s.
  - Adaptive sensitivity:
    - driving_duration_s: lowers drowsy cooldown after 2h; extra drowsy weight for yawns.
    - lighting_factor: relaxes gaze thresholds by 1.1x in low light.
    - time_of_day_factor: scales drowsy score at night.
  - Alert prioritization: recent High alerts suppress Medium within a short window.
  - Evaluate() returns simplified alerts, overall alert level, and a non‑Unknown driver condition (Focused/Tired/Drowsy/Distracted).

- Recorder and Logs (src/recorder.py, src/logging_utils.py)
  - Video + per‑frame CSV (EAR/MAR + grayscale mirrors + hand counts + alerts text) with safe flushing.
  - Driver log CSV rows (Timestamp, EAR, MAR, Alert, FPS) and simple summary report.
  - Hand detection CSV for each frame with mode, count, and confidence.

- Visualization (src/visualization.py)
  - Overlays numeric diagnostics and text alerts.
  - Optional hand landmark dots and counters.

- Tests (tests/*, testing/*)
  - Unit tests cover alert system, feature extraction, and landmark detection, enabling regression checks.

---

## Rules and Logic: Code Examples

This section provides concrete code snippets illustrating the rule engine, inputs, and key computations.

### RuleEngine thresholds and adaptive knobs
```python
class RuleEngine:
    def __init__(
        # Core psychophysical thresholds
        eye_close_crit_frames: int = 60,    # ~3s @20fps
        low_blink_bpm: float = 5.0,
        high_blink_bpm: float = 35.0,
        gaze_warn_s: float = 1.5,
        gaze_crit_s: float = 3.0,
        yawn_burst_count: int = 2,
        yawn_burst_window_s: float = 30.0,
        # Adaptive & UX controls
        driving_duration_s: float = 0.0,
        lighting_factor: float = 1.0,
        time_of_day_factor: float = 1.0,
        high_suppresses_medium_s: float = 10.0,
        hand_face_near_px: float = 70.0,
        # Yawn robustness
        yawn_refractory_s: float = 2.0,
    ):
        ...
```

- lighting_factor > 1 relaxes gaze thresholds to reduce low‑light false positives.
- Long drives (>2h) lower drowsy cooldown and increase weight of yawns.
- time_of_day_factor (>1 at night) amplifies drowsy score.
- High alerts temporarily suppress Medium to avoid spam.

### Evaluation context and usage
```python
ctx = {
    'now': time.time(),                   # seconds
    'bpm': blink_per_min_over_60s(),      # float
    'closed_frames': int(closed_frames),  # running counter
    'gaze_dwell_s': dwell_seconds_lr(),   # time looking away
    'driving_duration_s': elapsed_s,      # optional
    'lighting_factor': lighting_factor,   # optional
    'time_of_day_factor': tod_factor,     # optional
    'frame_w': frame_w, 'frame_h': frame_h,
    'hand_face_dist_px': min_dist or None,
}
summary = engine.evaluate(normal_events, gray_events, ctx, state)
# summary: { 'alerts': [...], 'level': 'Low'|'Medium'|'High',
#            'condition': 'Focused'|'Tired'|'Drowsy'|'Distracted' }
```

### Drowsy and focus scoring (high‑level)
```python
# Drowsy score combines: microsleeps, prolonged closure, low BPM, yawns, gaze
score = 0
if closed_frames >= eye_close_crit_frames:
    score += 5
if bpm and bpm < low_blink_bpm:
    score += 3
score += yawn_weight(coalesced_yawns, driving_duration_s)
score += gaze_weight(gaze_dwell_s)
score *= time_of_day_factor

# Focus score rewards: normal BPM range, low gaze dwell, few distractions
focus = 0
if 10 <= (bpm or 0) <= 25:
    focus += 2
if gaze_dwell_s < gaze_warn_s:
    focus += 1
if recent_distractions_in_30s == 0:
    focus += 1
```

### Yawn coalescing and prioritized messaging
```python
coalesced = []
last_ts = -1e12
for ts in sorted(state.get('yawn_events', [])):
    if ts - last_ts >= yawn_refractory_s:
        coalesced.append(ts)
        last_ts = ts
# Windows: short (30s) for frequency, long (120s) for rate
# Emit single highest‑priority message per frame with cooldowns
if long_rate >= crit_cnt:
    alerts.append('[CRIT] Excessive Yawning')
elif burst_in_30s >= yawn_burst_count:
    alerts.append('[CRIT] Repeated Yawns')
elif long_rate >= warn_cnt:
    alerts.append('[WARN] Elevated Yawning Rate')
elif short_freq >= freq_warn_cnt:
    alerts.append('[WARN] Frequent Yawning')
```

### Feature extraction highlights
```python
# EAR/MAR and blink detection with hysteresis
ear, mar = compute_ear_mar(face_landmarks)
ear_s, blink, closed, gaze, closed_frames, mse, specs = analyze_eye_movements(
    face_landmarks, prev_ear, ear_hist, ear_thr, template, fps)

# Iris‑assisted gaze emphasizes horizontal cues with lenient thresholds
left_right = compute_iris_gaze(face_landmarks)
```

### Low‑light hand detection (CLAHE)
```python
if use_clahe:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    rgb = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2RGB)
else:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
results = hands.process(rgb)
```

The driver condition is guaranteed to be non‑Unknown by applying a fallback decision based on focus score, distraction count, and BPM when explicit alerts are absent.
