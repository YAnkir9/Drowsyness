# Data Schemas and File Formats

Schema-Version: 1.0.0

This document specifies the CSV schemas and artifacts produced by the driver alertness prototype.

Artifacts per session
- Video: session video file (e.g., MP4) recorded optionally by `Recorder`.
- Per-frame CSV: `session_frames.csv` — raw frame-by-frame metrics and events.
- Aggregated session CSV: `aggregated_session.csv` — rolling counts/aggregates.
- Driver log CSV: `driver_alert_log.csv` — human-readable alert stream.
- Hand log CSV: `hand_detection_log.csv` — per-frame hand detection result.

General notes
- Time base: unless noted, `timestamp` is UNIX epoch seconds (float) with milliseconds.
- Delimiters: CSV is comma-separated. Multi-valued text fields (e.g., alerts) use semicolon `;` as inner delimiter.
- Missing values: empty string for text, `NaN` or empty cell for numbers if not available.
- FPS assumptions: some thresholds assume ~20 FPS; the app measures FPS and rules use seconds-based windows.

---

## 1) Per-frame CSV — `session_frames.csv`
Purpose: single-row per video frame with raw measures and the alerts emitted in that frame.

Columns
1. timestamp: float — UNIX epoch seconds.
2. frame_index: int — monotonically increasing frame counter for the session.
3. ear: float — Eye Aspect Ratio (normal/RGB path).
4. mar: float — Mouth Aspect Ratio (normal/RGB path).
5. ear_gray: float — EAR computed or mirrored for grayscale/CLAHE path.
6. mar_gray: float — MAR computed or mirrored for grayscale/CLAHE path.
7. hands_normal: int — number of hands detected in RGB path.
8. hands_gray: int — number of hands detected in grayscale/CLAHE path.
9. alerts: string — semicolon-separated list of alerts emitted this frame (normal channel).
10. alerts_gray: string — semicolon-separated list of alerts mirrored/emitted on gray channel.

Notes
- If true grayscale EAR/MAR is not computed, `ear_gray`/`mar_gray` mirror the normal values.
- `alerts` tokens come from the event detector and RuleEngine and reflect the highest priority emitted in this frame.

Example
```
1737077513.412,1245,0.215,0.61,0.215,0.61,1,1,"Blink;Gaze Away","Gaze Away"
```

Alert tokens (examples)
- Blink, Eye Close, Microsleep, Yawn, Gaze Away, Head Move, Hand Move, Hand Near Face, No Face.

---

## 2) Aggregated session CSV — `aggregated_session.csv`
Purpose: time-stamped rolling counts/aggregates for analysis and trend visualization.

Columns
1. timestamp: float — UNIX epoch seconds at aggregation time.
2. blink_count: int — cumulative or windowed count of blinks.
3. yawn_count: int — cumulative or windowed count of coalesced yawns.
4. eye_close_count: int — cumulative prolonged eye-closure events (includes microsleeps).
5. head_move_count: int — head movement events.
6. gaze_count: int — gaze-away events (dwell exceeded warn threshold).
7. hands_normal_cumulative: int — cumulative presence count from RGB path.
8. no_face_count: int — frames or events with no detectable face.
9. alert_level: string — optional overall level at aggregation time (Low|Medium|High).
10. driver_condition: string — optional condition (Focused|Tired|Drowsy|Distracted).

Notes
- Some columns may be absent if aggregation options are disabled. Values can be windowed or cumulative per app settings.

Example
```
1737077515.002,23,3,4,5,8,112,2,Medium,Tired
```

---

## 3) Driver log CSV — `driver_alert_log.csv`
Purpose: concise, human-readable stream of alerts for quick auditing.

Columns
1. Timestamp: ISO 8601 string (e.g., 2025-09-16T12:31:55.102Z) or locale date-time.
2. EAR: float — current EAR.
3. MAR: float — current MAR.
4. Alert: string — last emitted alert message.
5. FPS: float — instantaneous or smoothed FPS.

Example
```
2025-09-16T12:31:55.102Z,0.205,0.75,"[CRIT] Eyes Closed Too Long",19.7
```

---

## 4) Hand detection CSV — `hand_detection_log.csv`
Purpose: frame-wise hand detection summary with confidence proxy.

Columns
1. Timestamp: float — UNIX epoch seconds.
2. Mode: string — detection path ("normal" | "gray"/"clahe").
3. Hands_Detected: int — count of detected hands.
4. Confidence: float — optional proxy from handedness classification (0–1).

Example
```
1737077513.432,normal,1,0.92
1737077513.432,clahe,1,0.88
```

---

## 5) Enumerations and message sets

Alert levels
- Low | Medium | High

Driver conditions
- Focused | Tired | Drowsy | Distracted

Event names (detector-level)
- Blink, Eye Close, Microsleep, Yawn, Gaze Away, Head Move, Hand Move, Hand Near Face, No Face

RuleEngine summary (for reference)
```json
{
  "alerts": ["Look Forward Now!", "Very Sleepy - Stop Driving!"],
  "level": "High",
  "condition": "Drowsy"
}
```

---

## 6) File naming and directories

- Sessions are organized under a session directory (e.g., `sessions/2025-09-16_12-30-00/`).
- All CSVs and video for a given run are placed inside its session folder.

---

## 7) Compatibility and versioning

- Increment `Schema-Version` on breaking changes to columns or semantics.
- Prefer adding optional columns at the end to maintain backward compatibility.
- Document changes in this file with a short changelog.
