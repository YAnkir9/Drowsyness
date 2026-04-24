# Driver Alertness Monitoring System — Applications

This project implements a professional, real‑time Driver Alertness Monitoring System using Python, OpenCV, MediaPipe, and Streamlit. It provides the following end‑user applications:

- Real‑time Driver Monitoring (Webcam)
  - Detects blinks, prolonged eye closure, microsleeps, yawns, gaze‑away, frequent head movement, and hand movement/hand‑near‑face.
  - Dual visualization: RGB and grayscale (CLAHE‑aided) side‑by‑side for robustness in low light.
  - Live status: simplified alerts, overall alert level (Low/Medium/High), and driver condition (Focused/Tired/Drowsy/Distracted).
  - Beep feedback for critical events (microsleep, no face, excessive yawning, etc.).

- Session Logging and Review
  - Per‑frame CSV with EAR, MAR, grayscale mirrors (ear_gray/mar_gray), hand counts (normal/CLAHE), and alerts (normal/gray).
  - Aggregated session CSV tracking event counts and cumulative hand‑presence.
  - Driver log CSV of frame‑level alerts with FPS for quick post‑hoc analysis.
  - Hand detection log CSV recording hands detected and confidence in Normal vs CLAHE paths.
  - Session Summary page to explore aggregated CSV, per‑frame CSV, and recorded session video.

- Calibration and Adaptation
  - Open‑eyes calibration builds an eye template and dynamic EAR threshold for personalized blink/closure detection.
  - Dynamic MAR baseline for robust yawn detection without manual tuning.
  - Rule engine adapts sensitivity based on driving duration, lighting factor, and time‑of‑day factor.

- Research/Demo Utilities
  - Modular functions for detection, logging, and visualization to support experiments.
  - Unit tests for core components (feature extraction, landmark detection, alert system).
