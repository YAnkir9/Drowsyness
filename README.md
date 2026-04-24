# Drowsiness and Driver Alertness Monitor

Real-time driver vigilance surveillance stack for ocular fatigue detection, distraction inference, and session-level behavioral telemetry. The system fuses facial landmark extraction, iris-driven gaze estimation, mouth-aspect analytics, temporal event aggregation, and rule-based alert orchestration to classify driver attentional degradation from a live camera stream.

Extended documentation, design rationale, and supporting details are consolidated in the project PDF: [Technical PDF Dossier](docs/drowisess.pdf)

## System Overview

- Real-time video ingestion with `OpenCV`
- Live dashboard and operator-facing telemetry via `Streamlit`
- Landmark localization with `MediaPipe`, with optional `dlib` compatibility path
- Ocular and oral kinematic feature extraction using `EAR` and `MAR`
- Temporal heuristics for blink bursts, prolonged eye closure, yawns, gaze aversion, hand-near-face activity, and no-face states
- Rule-engine based severity escalation for warning and critical alert synthesis
- Persistent session artifacts including CSV logs, frame history, and reportable runtime summaries

## Technical Stack

- `Python`
- `OpenCV`
- `Streamlit`
- `MediaPipe`
- `NumPy`
- `Pillow`
- `pygame`

## Operational Stats

The current implementation exposes the following runtime control surface and inferential thresholds:

| Metric | Value | Purpose |
| --- | --- | --- |
| Video resolution | `640 x 480` | Primary acquisition pipeline |
| EAR threshold | `0.20` | Eye-closure and drowsiness gating |
| MAR threshold | `0.60` | Yawn-state activation |
| Drowsy consecutive frames | `20` | Temporal persistence for low-EAR alerting |
| Yawn consecutive frames | `15` | Temporal persistence for high-MAR alerting |
| Microsleep critical threshold | `60 frames` | Approx. `3s @ 20 FPS` prolonged eye closure |
| Gaze-away warning dwell | `1.5s` | Early distraction escalation |
| Gaze-away critical dwell | `3.0s` | Critical inattentive-state escalation |
| Low blink-rate threshold | `< 5 BPM` | Fatigue proxy |
| Focus blink band | `10 to 25 BPM` | Nominal attentional envelope |
| High blink-rate threshold | `> 35 BPM` | Stress / instability proxy |
| Head-move warning count | `6 / 30s` | Repetitive motion anomaly flag |
| Hand-near-face warning count | `3 / 20s` | Driver interference heuristic |
| No-face escalation count | `2 / 10s` | Face tracking dropout severity |

## Sample Output

### Live Inference Views

![Live gaze deviation detection](docs/images/live-ui-right-gaze.png)

![Live hand-near-face and gaze monitoring](docs/images/live-ui-hand-gaze.png)

![Live blink and alert overlay](docs/images/live-ui-blink.png)

### Session Analytics Views

![Session summary table](docs/images/session-summary-table.png)

![Session trend chart](docs/images/session-trend-chart.png)

![Alert event log](docs/images/session-alert-log.png)

## Repository Skeleton

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── app.py
├── config/
│   └── config.yaml
├── docs/
│   ├── drowisess.pdf
│   └── images/
├── requirements.txt
├── src/
│   ├── alert_system.py
│   ├── feature_extraction.py
│   ├── landmark_detection.py
│   ├── logging_utils.py
│   ├── main.py
│   ├── recorder.py
│   ├── rules.py
│   ├── video_capture.py
│   └── visualization.py
├── testing/
└── tests/
```

## Quick Execution

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

CLI execution path:

```bash
python src/main.py --camera
```
