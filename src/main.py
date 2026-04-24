import yaml
import time
import cv2
import argparse
from src.video_capture import initialize_video, get_frame, calculate_fps
from src.landmark_detection import init_detectors, detect_landmarks, detect_from_camera
from src.feature_extraction import compute_ear_mar
from src.alert_system import trigger_alerts
from src.visualization import draw_visuals
from src.logging_utils import initialize_log, log_metrics, generate_report
from src.recorder import Recorder


def main_loop(cap, config, recorder=None):
    prev_time = time.time()
    counters = {"drowsy": 0, "yawn": 0}

    while True:
        frame = get_frame(cap)
        if frame is None:
            print("Failed to grab frame")
            break

        fps, prev_time = calculate_fps(prev_time)
        landmarks = detect_landmarks(frame)
        ear, mar = compute_ear_mar(landmarks)

        if ear is None or mar is None:
            counters["drowsy"] = 0
            counters["yawn"] = 0
            alerts = []
        else:
            if ear < config["thresholds"]["ear_threshold"]:
                counters["drowsy"] += 1
            else:
                counters["drowsy"] = 0
            if mar > config["thresholds"]["mar_threshold"]:
                counters["yawn"] += 1
            else:
                counters["yawn"] = 0
            alerts = trigger_alerts(ear, mar, counters, config)

        frame_vis = draw_visuals(frame.copy(), ear, mar, alerts, counters, fps)
        log_metrics(ear, mar, alerts, fps)
        if recorder:
            recorder.record_frame(frame_vis, ear=ear, mar=mar, alerts=alerts)

        cv2.imshow("Driver Alertness Monitor", frame_vis)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if recorder:
        recorder.stop()
    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", action="store_true", help="Use laptop camera live feed")
    parser.add_argument("--force-mp", action="store_true", help="Force MediaPipe fallback")
    parser.add_argument("--record", action="store_true", help="Record video and labels to logs/")
    args = parser.parse_args()

    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    initialize_log()

    if args.camera:
        try:
            init_detectors(force_mediapipe=args.force_mp)
            if args.record:
                rec = Recorder(out_video='logs/session.avi', out_csv='logs/session_labels.csv', fps=20, frame_size=(config["video"]["width"], config["video"]["height"]))
                detect_from_camera(src=0, width=config["video"]["width"], height=config["video"]["height"])  # detect_from_camera currently displays only
                return
            else:
                detect_from_camera(src=0, width=config["video"]["width"], height=config["video"]["height"])
                return
        except Exception as e:
            print("Camera live detection failed:", e)
            print("Falling back to main loop")

    init_detectors()
    cap = initialize_video(config["video"]["width"], config["video"]["height"]) 
    recorder = None
    if args.record:
        recorder = Recorder(out_video='logs/session.avi', out_csv='logs/session_labels.csv', fps=20, frame_size=(config["video"]["width"], config["video"]["height"]))
    main_loop(cap, config, recorder)
    report_path = generate_report()
    if report_path:
        print("Report generated:", report_path)

if __name__ == "__main__":
    main()
