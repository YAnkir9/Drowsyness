import warnings
warnings.filterwarnings('ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = os.environ.get('TF_CPP_MIN_LOG_LEVEL', '3')
import time
import csv
import numpy as np
import streamlit as st
from pathlib import Path
from collections import deque
import cv2
import mediapipe as mp
import atexit
# Add logging utilities and calibration template import
from src.logging_utils import DriverLog
from src.feature_extraction import compute_eye_template
# Project imports (assume these exist)
from src.feature_extraction import eye_aspect_ratio, mouth_aspect_ratio, analyze_eye_movements, compute_ear_mar
from src.recorder import Recorder
# New: landmark-based hand detection and hand logging helpers
from src.landmark_detection import init_detectors as ld_init_detectors, detect_hand_landmarks as ld_detect_hand_landmarks
from src.logging_utils import initialize_hand_log, log_hand_metrics
from src.rules import RuleEngine

st.set_page_config(layout='wide')
st.title('Driver Alertness & Expression Monitor (MediaPipe Only)')

# --- Minimal sidebar UI ---
page = st.sidebar.selectbox('App Page', ['Live', 'Session Summary'])
st.sidebar.markdown('---')
# Live controls: Start/Stop only
if page == 'Live':
    st.sidebar.header('Controls')
    if 'start_requested' not in st.session_state:
        st.session_state['start_requested'] = False
    if 'stop_requested' not in st.session_state:
        st.session_state['stop_requested'] = False
    if st.sidebar.button('Start Video'):
        st.session_state['start_requested'] = True
        st.session_state['stop_requested'] = False
    if st.sidebar.button('Stop Video'):
        st.session_state['stop_requested'] = True
        st.session_state['start_requested'] = False
    # Calibration button
    if st.sidebar.button('Calibrate Open Eyes'):
        st.session_state['calibrate_request'] = True
    st.sidebar.markdown('---')
    st.sidebar.header('Live Graphs')
    graph_placeholder = st.sidebar.empty()
else:
    # Session Summary page will be handled below
    pass

# --- Session state defaults ---
if 'cap' not in st.session_state:
    st.session_state['cap'] = None
if 'recorder' not in st.session_state:
    st.session_state['recorder'] = None
if 'session_dir' not in st.session_state:
    st.session_state['session_dir'] = None
if 'session_started' not in st.session_state:
    st.session_state['session_started'] = False
if 'agg_history' not in st.session_state:
    st.session_state['agg_history'] = []
if 'driver_log' not in st.session_state:
    st.session_state['driver_log'] = None
if 'eye_template' not in st.session_state:
    st.session_state['eye_template'] = None
if 'calibrating' not in st.session_state:
    st.session_state['calibrating'] = False
if 'calibration_samples' not in st.session_state:
    st.session_state['calibration_samples'] = []
if 'calibration_start_time' not in st.session_state:
    st.session_state['calibration_start_time'] = 0.0

# Event buffers and state for detection
if 'prev_ear' not in st.session_state:
    st.session_state['prev_ear'] = None
if 'ear_history' not in st.session_state:
    st.session_state['ear_history'] = deque(maxlen=120)
if 'mar_history' not in st.session_state:
    st.session_state['mar_history'] = deque(maxlen=120)
if 'blink_events' not in st.session_state:
    st.session_state['blink_events'] = deque()
# Ensure blink_timestamps exists for BPM and spacing logic
if 'blink_timestamps' not in st.session_state:
    st.session_state['blink_timestamps'] = deque()
if 'yawn_events' not in st.session_state:
    st.session_state['yawn_events'] = deque()
if 'eye_close_events' not in st.session_state:
    st.session_state['eye_close_events'] = deque()
if 'head_move_events' not in st.session_state:
    st.session_state['head_move_events'] = deque()
# Initialize gaze_events to store gaze-away detections
if 'gaze_events' not in st.session_state:
    st.session_state['gaze_events'] = deque()
# Initialize no_face_events to avoid KeyError on first append
if 'no_face_events' not in st.session_state:
    st.session_state['no_face_events'] = deque()
# Track consecutive no-face frames and cooldown timestamp
if 'no_face_frames' not in st.session_state:
    st.session_state['no_face_frames'] = 0
if 'last_no_face_time' not in st.session_state:
    st.session_state['last_no_face_time'] = 0.0
# Initialize gaze-away state trackers
if 'gaze_away_direction' not in st.session_state:
    st.session_state['gaze_away_direction'] = None
if 'gaze_away_started_at' not in st.session_state:
    st.session_state['gaze_away_started_at'] = 0.0
if 'gaze_away_reported' not in st.session_state:
    st.session_state['gaze_away_reported'] = False
if 'gaze_away_last_seen_at' not in st.session_state:
    st.session_state['gaze_away_last_seen_at'] = 0.0
# alerts to display on-screen
if 'active_alerts' not in st.session_state:
    st.session_state['active_alerts'] = []
# New: per-frame hand counts for sidebar
if 'hands_count_normal' not in st.session_state:
    st.session_state['hands_count_normal'] = 0
if 'hands_count_grayscale' not in st.session_state:
    st.session_state['hands_count_grayscale'] = 0
# New: cumulative hands (normal) counter for aggregated logging
if 'hands_normal_cumulative' not in st.session_state:
    st.session_state['hands_normal_cumulative'] = 0
# New: event-style tracking for hand presence (like other values)
if 'hand_presence_events' not in st.session_state:
    st.session_state['hand_presence_events'] = deque()
if 'prev_hands_present' not in st.session_state:
    st.session_state['prev_hands_present'] = False
if 'last_hand_presence_time' not in st.session_state:
    st.session_state['last_hand_presence_time'] = 0.0
if 'hand_log_initialized' not in st.session_state:
    st.session_state['hand_log_initialized'] = False
if 'last_hand_near_face_time' not in st.session_state:
    st.session_state['last_hand_near_face_time'] = 0.0

# Rule engine cooldown state
if 'last_low_blink_warn' not in st.session_state:
    st.session_state['last_low_blink_warn'] = 0.0
if 'last_high_blink_warn' not in st.session_state:
    st.session_state['last_high_blink_warn'] = 0.0
if 'last_yawn_burst_time' not in st.session_state:
    st.session_state['last_yawn_burst_time'] = 0.0
# Instantiate rule engine once
if 'rule_engine' not in st.session_state:
    st.session_state['rule_engine'] = RuleEngine()
# Store UI-facing state
if 'alert_level' not in st.session_state:
    st.session_state['alert_level'] = 'Low'
if 'driver_condition' not in st.session_state:
    st.session_state['driver_condition'] = 'Unknown'

# thresholds for simple detection (use general, non-adaptive values)
EAR_THRESHOLD = 0.25  # adjusted for new EAR scale (~0.15-0.4 typical)
MAR_THRESHOLD = 0.55  # general MAR threshold for yawn (works for most faces)
SLOW_CLOSE_FRAMES = 20  # 1 second at 20 FPS
HEAD_MOVE_THRESHOLD = 0.12  # fraction of face width
HAND_DETECT_COOLDOWN = 1.0  # seconds between hand move events
YAWN_COOLDOWN = 4.0
YAWN_MIN_SECONDS = 0.7  # ~0.7s of mouth-wide-open for yawn
EYE_ALERT_COOLDOWN = 5.0
GAZE_COOLDOWN = 1.0
ALERT_DISPLAY_SECONDS = 4.0
AWAY_REQUIRED_SECONDS = 1.0  # look away (left/right) duration to count (reduced from 2.0)
NO_FACE_ALERT_FRAMES = 30  # frames (~1.5s at 20fps) with no face before alert
NO_FACE_COOLDOWN = 2.0

# --- simple beep alert (tries pygame then falls back to system bell) ---
_beeper_ready = False
try:
    import pygame
    try:
        pygame.mixer.init()
        _beeper_ready = True
    except Exception:
        _beeper_ready = False
except Exception:
    _beeper_ready = False

def beep_alert():
    try:
        if _beeper_ready:
            try:
                # try to play a short built-in beep if pygame has one (best-effort)
                # If no sound loaded, fall back to system bell
                print('\a', end='')
            except Exception:
                print('\a', end='')
        else:
            # system bell fallback
            print('\a', end='')
    except Exception:
        pass

# debug logger helper
def _debug_log(msg):
    try:
        base = Path.cwd() / 'logs'
        base.mkdir(parents=True, exist_ok=True)
        dbg = base / 'debug.log'
        with open(dbg, 'a') as df:
            df.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass

# finalize session safely: stop recorder, flush/close agg csv and wait briefly
def finalize_current_session():
    try:
        # stop recorder first
        rec = st.session_state.get('recorder')
        if rec is not None:
            try:
                rec.stop()
            except Exception:
                pass
            st.session_state['recorder'] = None
    except Exception:
        pass
    # close driver log
    try:
        dlog = st.session_state.get('driver_log')
        if dlog is not None:
            dlog.close()
        st.session_state['driver_log'] = None
    except Exception:
        pass
    try:
        # write a final aggregated row summarizing counts
        writer = st.session_state.get('agg_csv_writer')
        f = st.session_state.get('agg_csv_f')
        if writer is not None and f is not None:
            # snapshot current counts
            b = len(st.session_state.get('blink_events', []))
            y = len(st.session_state.get('yawn_events', []))
            e = len(st.session_state.get('eye_close_events', []))
            h = len(st.session_state.get('head_move_events', []))
            g = len(st.session_state.get('gaze_events', []))
            # use cumulative hands (normal) instead of hand move count
            hands_norm_cum = int(st.session_state.get('hands_normal_cumulative', 0))
            nf = len(st.session_state.get('no_face_events', []))
            try:
                writer.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), b, y, e, h, g, hands_norm_cum, nf])
                try:
                    f.flush()
                except Exception:
                    pass
            except Exception:
                pass
    except Exception:
        pass
    # small sleep to allow OS to flush file handles
    try:
        time.sleep(0.15)
    except Exception:
        pass
    # clear session flags but leave session_dir as-is so Session Summary can read it
    try:
        st.session_state['agg_csv_f'] = None
        st.session_state['agg_csv_writer'] = None
        st.session_state['session_started'] = False
    except Exception:
        pass
    try:
        _debug_log('Finalized session; session_dir='+str(st.session_state.get('session_dir')))
    except Exception:
        pass

# --- Helpers: open/release camera and session logs ---
def get_working_camera_index(max_index=6):
    for i in range(max_index):
        try:
            c = cv2.VideoCapture(i)
            ok = c is not None and c.isOpened()
            try:
                c.release()
            except Exception:
                pass
            if ok:
                return i
        except Exception:
            pass
    return None

def open_camera_session(index=0, width=640, height=480, retries=3):
    # release any existing
    try:
        existing = st.session_state.get('cap')
        if existing is not None and getattr(existing, 'isOpened', lambda: False)():
            try:
                existing.release()
            except Exception:
                pass
    except Exception:
        pass

    for _ in range(retries):
        try:
            cap = cv2.VideoCapture(index)
            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                except Exception:
                    pass
                st.session_state['cap'] = cap
                return cap
            else:
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass
                time.sleep(0.2)
        except Exception:
            time.sleep(0.2)
    st.session_state['cap'] = None
    return None

def create_session_logs():
    try:
        if st.session_state.get('session_dir') is None:
            ts = time.strftime('%Y%m%d_%H%M%S')
            base = Path.cwd() / 'logs'
            base.mkdir(parents=True, exist_ok=True)
            session_dir = base / f'session_{ts}'
            session_dir.mkdir(exist_ok=True)
            st.session_state['session_dir'] = str(session_dir)
            # aggregated CSV
            agg_path = session_dir / 'aggregated_session.csv'
            # open file defensively
            try:
                f = open(agg_path, 'a', newline='')
            except Exception as e:
                # surface to sidebar so user can see file creation issues
                try:
                    st.sidebar.error(f'Failed to open aggregated CSV: {e}')
                except Exception:
                    pass
                raise
            writer = csv.writer(f)
            try:
                # aggregated csv header
                writer.writerow(['timestamp','blink_count','yawn_count','eye_close_count','head_move_count','gaze_count','hands_normal_cumulative','no_face_count'])
            except Exception:
                pass
            st.session_state['agg_csv_f'] = f
            st.session_state['agg_csv_writer'] = writer
            st.session_state['session_started'] = True
            try:
                # reset per-session counters
                st.session_state['hands_normal_cumulative'] = 0
                st.session_state['hand_presence_events'] = deque()
                st.session_state['prev_hands_present'] = False
                st.session_state['last_hand_presence_time'] = 0.0
                # reset rule engine timing
                st.session_state['last_low_blink_warn'] = 0.0
                st.session_state['last_high_blink_warn'] = 0.0
                st.session_state['last_yawn_burst_time'] = 0.0
                # initialize MAR/yawn state
                if 'mar_baseline' not in st.session_state:
                    st.session_state['mar_baseline'] = None
                if 'yawn_threshold' not in st.session_state:
                    st.session_state['yawn_threshold'] = MAR_THRESHOLD
                if 'yawn_active' not in st.session_state:
                    st.session_state['yawn_active'] = False
                if 'yawn_start_time' not in st.session_state:
                    st.session_state['yawn_start_time'] = 0.0
            except Exception:
                pass
        
    except Exception as e:
        # record debug info and surface to the user
        try:
            st.sidebar.error(f'create_session_logs error: {e}')
        except Exception:
            pass
        # try to persist a debug file under logs
        try:
            base = Path.cwd() / 'logs'
            base.mkdir(parents=True, exist_ok=True)
            dbg = base / 'debug.log'
            with open(dbg, 'a') as df:
                df.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] create_session_logs exception: {repr(e)}\n")
        except Exception:
            pass
        raise

def finalize_session_logs():
    try:
        if st.session_state.get('agg_csv_f') is not None:
            try:
                st.session_state['agg_csv_f'].flush()
            except Exception:
                pass
            try:
                st.session_state['agg_csv_f'].close()
            except Exception:
                pass
    except Exception:
        pass
    st.session_state['agg_csv_f'] = None
    st.session_state['agg_csv_writer'] = None
    st.session_state['session_dir'] = None
    st.session_state['session_started'] = False

def release_resources_session():
    try:
        rec = st.session_state.get('recorder')
        if rec is not None:
            try:
                rec.stop()
            except Exception:
                pass
            st.session_state['recorder'] = None
    except Exception:
        pass
    try:
        cap = st.session_state.get('cap')
        if cap is not None and getattr(cap, 'isOpened', lambda: False)():
            try:
                cap.release()
            except Exception:
                pass
        st.session_state['cap'] = None
    except Exception:
        pass

# cleanup on exit
def _cleanup():
    release_resources_session()
    finalize_session_logs()

atexit.register(_cleanup)

# --- Lazy MediaPipe init ---
_mp_face_mesh = None
_mp_drawing = None
_mp_styles = None
FACE_CONNECTIONS = None
_mp_hands = None

def init_mediapipe():
    global _mp_face_mesh, _mp_drawing, _mp_styles, FACE_CONNECTIONS, _mp_hands
    if _mp_face_mesh is None:
        try:
            _mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,  # enable iris landmarks (indices 468+)
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            _mp_drawing = mp.solutions.drawing_utils
            _mp_styles = mp.solutions.drawing_styles
            FACE_CONNECTIONS = mp.solutions.face_mesh.FACEMESH_TESSELATION
            try:
                _mp_hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.20, min_tracking_confidence=0.20)
            except Exception:
                _mp_hands = None
        except Exception:
            _mp_face_mesh = None

# --- Session Summary page ---
if page == 'Session Summary':
    base = Path.cwd() / 'logs'
    sessions = []
    if base.exists():
        sessions = sorted([p.name for p in base.iterdir() if p.is_dir()], reverse=True)
    if not sessions:
        st.info('No sessions yet. Run Live to create logs.')
        st.stop()
    sel = st.sidebar.selectbox('Choose session', sessions, index=0)
    session_dir = base / sel
    st.header(f'Session Summary — {sel}')
    agg = session_dir / 'aggregated_session.csv'
    if agg.exists():
        try:
            import pandas as pd
            df = pd.read_csv(agg)
            st.dataframe(df)
            numeric = df.select_dtypes(include=['number']).columns.tolist()
            if numeric:
                st.line_chart(df[numeric])
        except Exception:
            st.write('Could not display aggregated CSV')
    frames = session_dir / 'session_frames.csv'
    if frames.exists():
        st.write('Per-frame preview (first 200 rows)')
        try:
            import pandas as pd
            df2 = pd.read_csv(frames)
            st.dataframe(df2.head(200))
        except Exception:
            st.write('Failed to load frames CSV')
    vid = session_dir / 'session_video.avi'
    if vid.exists():
        st.video(str(vid))
    st.stop()

# --- Main Live view and loop ---
# placeholders
# Replace single placeholder with two side-by-side columns
col1, col2 = st.columns(2)
video_left = col1.empty()
video_right = col2.empty()
status_placeholder = st.sidebar.empty()

# handle start/stop requests
if st.session_state.get('start_requested'):
    try:
        # ensure any previous session resources are closed before starting a new one
        try:
            release_resources_session()
        except Exception:
            pass
        try:
            finalize_session_logs()
        except Exception:
            pass
        # close previous driver log
        try:
            if st.session_state.get('driver_log') is not None:
                st.session_state['driver_log'].close()
        except Exception:
            pass
        st.session_state['driver_log'] = None
        # clear any lingering session_dir so create_session_logs will make a fresh folder
        st.session_state['session_dir'] = None
    except Exception:
        pass
    # create session folder immediately so logs exist even if camera open fails
    try:
        create_session_logs()
        try:
            status_placeholder.info(f"Session dir created: {st.session_state.get('session_dir')}")
        except Exception:
            pass
    except Exception as e:
        try:
            status_placeholder.error(f'Failed to create session logs before camera: {e}')
        except Exception:
            pass
        st.session_state['start_requested'] = False
    try:
        status_placeholder.info('Attempting to open camera...')
    except Exception:
        pass
    cam_idx = get_working_camera_index()
    if cam_idx is None:
        try:
            status_placeholder.warning('No camera index detected; trying default 0')
        except Exception:
            pass
    cap = open_camera_session(index=cam_idx if cam_idx is not None else 0)
    if cap is not None and getattr(cap, 'isOpened', lambda: False)():
        try:
            status_placeholder.success(f'Camera opened (index {cam_idx if cam_idx is not None else 0})')
        except Exception:
            pass
    else:
        try:
            status_placeholder.error('Failed to open camera. Make sure no other app is using it and you granted permission.')
        except Exception:
            pass
    st.session_state['start_requested'] = False

if st.session_state.get('stop_requested'):
    try:
        finalize_current_session()
    except Exception:
        pass
    try:
        release_resources_session()
    except Exception:
        pass
    st.session_state['stop_requested'] = False

# Main loop: run until user stops
init_mediapipe()
# Ensure mediapipe detectors (including hands) in helper module are initialized and hand log exists
try:
    ld_init_detectors(enable_hands=True)
except Exception:
    pass
if not st.session_state.get('hand_log_initialized'):
    try:
        initialize_hand_log()
        st.session_state['hand_log_initialized'] = True
    except Exception:
        pass
# Handle calibration request outside loop start
try:
    if st.session_state.get('calibrate_request') and not st.session_state.get('calibrating'):
        st.session_state['calibrating'] = True
        st.session_state['calibration_samples'] = []
        st.session_state['calibration_start_time'] = time.time()
        st.session_state['calibrate_request'] = False
        _debug_log('Calibration started')
except Exception:
    pass

while True:
    # allow external stop request to break the loop and let Streamlit rerun and process UI
    try:
        if st.session_state.get('stop_requested'):
            try:
                finalize_current_session()
            except Exception:
                pass
            try:
                release_resources_session()
            except Exception:
                pass
            st.session_state['stop_requested'] = False
            break
    except Exception:
        pass

    # one-shot events for this frame (used by DriverLog)
    frame_events = []
    # Collect grayscale/CLAHE-attributed alerts as well (mirror key events for dual logging)
    gray_alerts_frame = []

    cap = st.session_state.get('cap')
    if cap is None or not getattr(cap, 'isOpened', lambda: False)():
        status_placeholder.info('Camera not open. Click Start Video.')
        time.sleep(0.5)
        continue
    ret, frame = cap.read()
    if not ret or frame is None:
        status_placeholder.warning('Failed to read frame')
        time.sleep(0.1)
        continue

    # process
    try:
        h, w = frame.shape[:2]
    except Exception:
        h, w = 480, 640
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Keep a clean copy for hand detection (avoid overlays interfering)
    hands_input_rgb = img_rgb.copy()
    results = None
    face_detected = False
    if _mp_face_mesh is not None:
        try:
            results = _mp_face_mesh.process(img_rgb)
            face_detected = bool(results and getattr(results, 'multi_face_landmarks', None))
        except Exception:
            results = None
            face_detected = False
    # No-face handling
    try:
        if not face_detected:
            st.session_state['no_face_frames'] += 1
            if st.session_state['no_face_frames'] >= NO_FACE_ALERT_FRAMES:
                now_nf = time.time()
                if now_nf - st.session_state.get('last_no_face_time', 0) > NO_FACE_COOLDOWN:
                    st.session_state['no_face_events'].append(now_nf)
                    st.session_state['last_no_face_time'] = now_nf
                    # log one-shot event now
                    try:
                        frame_events.append(('No Face', now_nf))
                        # Mirror to grayscale alerts as requested
                        gray_alerts_frame.append(('No Face', now_nf))
                    except Exception:
                        pass
                    try:
                        cv2.putText(img_rgb, 'NO FACE', (10,300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,0,0), 2)
                    except Exception:
                        pass
                    try:
                        st.session_state['active_alerts'].append(('No Face', now_nf))
                    except Exception:
                        pass
            # Skip rest of landmark-dependent logic this frame
        else:
            st.session_state['no_face_frames'] = 0
    except Exception:
        pass
    # draw landmarks (optional)
    if face_detected and results is not None and getattr(results, 'multi_face_landmarks', None) and _mp_drawing is not None and FACE_CONNECTIONS is not None:
        try:
            for lm in results.multi_face_landmarks:
                _mp_drawing.draw_landmarks(image=img_rgb, landmark_list=lm, connections=FACE_CONNECTIONS, landmark_drawing_spec=None, connection_drawing_spec=_mp_styles.get_default_face_mesh_tesselation_style())
        except Exception:
            pass

    ear = None
    mar = None
    try:
        if results is not None and getattr(results, 'multi_face_landmarks', None):
            lm = results.multi_face_landmarks[0]
            pts = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]
            # compute face bounding width to normalize head movement
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            face_w = max(xs) - min(xs) if xs else w
            face_h = max(ys) - min(ys) if ys else h
            face_cx = int(np.mean(xs)) if xs else w//2
            face_cy = int(np.mean(ys)) if ys else h//2
            # also store face bbox for later exclusion in fallback motion detection
            try:
                face_xmin = int(min(xs)) if xs else 0
                face_xmax = int(max(xs)) if xs else w
                face_ymin = int(min(ys)) if ys else 0
                face_ymax = int(max(ys)) if ys else h
            except Exception:
                face_xmin, face_xmax, face_ymin, face_ymax = 0, w, 0, h
            # use compute_ear_mar / analyze_eye_movements utilities
            try:
                # if calibration active, collect raw landmark pts BEFORE any modification
                if st.session_state.get('calibrating'):
                    try:
                        st.session_state['calibration_samples'].append(pts)
                    except Exception:
                        pass
                # compute ear, mar using compute_ear_mar which accepts media-pipe like landmarks
                ear_val, mar_val = None, None
                try:
                    ear_val, mar_val = compute_ear_mar(pts)
                except Exception:
                    ear_val, mar_val = None, None
                # more robust eye movement analysis (updated signature returns mse and spectacles)
                try:
                    dyn_thr = st.session_state.get('ear_dynamic_threshold', EAR_THRESHOLD)
                    eye_res = analyze_eye_movements(pts, st.session_state.get('prev_ear'), st.session_state.get('ear_history'), dyn_thr, st.session_state.get('eye_template', None))
                    # unpack safely
                    if eye_res is not None and len(eye_res) >= 7:
                        ear_res, blink, closed, gaze, closed_frames, mse, spectacles = eye_res
                    else:
                        ear_res, blink, closed, gaze, closed_frames, mse, spectacles = (None, False, False, 'unknown', 0, None, False)
                    # store latest mse and spectacles flag for debugging
                    try:
                        st.session_state['last_mse'] = mse
                        st.session_state['spectacles'] = spectacles
                    except Exception:
                        pass
                    # adapt behavior when spectacles detected (relax thresholds)
                    if spectacles:
                        # recompute closed using a relaxed threshold
                        try:
                            closed = (ear_res is not None and ear_res < (EAR_THRESHOLD + 0.06))
                        except Exception:
                            pass
                    ear = ear_res if ear_res is not None else ear_val
                except Exception:
                    blink = False
                    closed = False
                    closed_frames = 0
                    gaze = 'unknown'
                    ear = ear_val
                mar = mar_val if mar_val is not None else None
                # Dynamic MAR threshold update (rolling baseline) when eyes open & mouth relatively closed
                try:
                    if mar is not None:
                        st.session_state['mar_history'].append(mar)
                        if len(st.session_state['mar_history']) > 240:
                            st.session_state['mar_history'].popleft()
                        if len(st.session_state['mar_history']) >= 20 and not st.session_state.get('calibrating'):
                            # compute mouth baseline from lower quartile (closed mouth states)
                            mh = sorted(list(st.session_state['mar_history']))
                            lower = mh[: max(5, len(mh)//4)]
                            if lower:
                                mb = float(np.median(lower))
                                st.session_state['mouth_baseline'] = mb
                                dyn_m = mb + max(0.15, mb * 0.60)
                                # clamp
                                dyn_m = min(max(dyn_m, 0.45), 0.95)
                                st.session_state['mar_dynamic_threshold'] = dyn_m
                except Exception:
                    pass
                # store prev ear
                st.session_state['prev_ear'] = ear
            except Exception:
                ear = None
                mar = None
                blink = False
                closed = False
                closed_frames = 0
                gaze = 'unknown'
    except Exception:
        ear = None
        mar = None
        blink = False
        closed = False
        closed_frames = 0
        gaze = 'unknown'

    # New: Hand detection via helper (normal + CLAHE), logging, and near-face alert
    try:
        # gray_alerts_frame is initialized at loop start
        # Run normal mode
        hands_norm, conf_norm = ld_detect_hand_landmarks(frame, use_clahe=False)
        norm_count = len(hands_norm) if hands_norm else 0
        st.session_state['hands_count_normal'] = norm_count
        # increment cumulative hands (normal) using event-style edge detection with cooldown
        try:
            hands_present = norm_count > 0
            now_hp = time.time()
            if hands_present and (not st.session_state.get('prev_hands_present', False) or (now_hp - float(st.session_state.get('last_hand_presence_time', 0.0))) > HAND_DETECT_COOLDOWN):
                st.session_state['hand_presence_events'].append(now_hp)
                st.session_state['hands_normal_cumulative'] = int(st.session_state.get('hands_normal_cumulative', 0)) + 1
                st.session_state['last_hand_presence_time'] = now_hp
            st.session_state['prev_hands_present'] = hands_present
        except Exception:
            pass
        try:
            log_hand_metrics('Normal', norm_count, conf_norm)
        except Exception:
            pass
        # Run CLAHE mode
        hands_clahe, conf_clahe = ld_detect_hand_landmarks(frame, use_clahe=True)
        gray_count = len(hands_clahe) if hands_clahe else 0
        st.session_state['hands_count_grayscale'] = gray_count
        try:
            log_hand_metrics('Grayscale', gray_count, conf_clahe)
        except Exception:
            pass
        # If CLAHE detected hands, check proximity to nose and raise alert
        if hands_clahe and (results is not None and getattr(results, 'multi_face_landmarks', None)):
            # nose reference: use landmark index 1 if available; otherwise face center
            try:
                nose_x, nose_y = (pts[1] if len(pts) > 1 else (face_cx, face_cy))
            except Exception:
                nose_x, nose_y = (face_cx, face_cy)
            min_dist = None
            for hand in hands_clahe:
                for (hx, hy) in hand:
                    d = float(((hx - nose_x) ** 2 + (hy - nose_y) ** 2) ** 0.5)
                    if (min_dist is None) or (d < min_dist):
                        min_dist = d
            if min_dist is not None and min_dist < 100.0:
                now_hnf = time.time()
                if now_hnf - st.session_state.get('last_hand_near_face_time', 0) > HAND_DETECT_COOLDOWN:
                    st.session_state['last_hand_near_face_time'] = now_hnf
                    try:
                        frame_events.append(('Hand Near Face', now_hnf))
                        gray_alerts_frame.append(('Hand Near Face', now_hnf))
                    except Exception:
                        pass
                    try:
                        st.session_state['active_alerts'].append(('Hand Near Face', now_hnf))
                    except Exception:
                        pass
    except Exception:
        pass

    # head movement detection (compare face center with previous)
    try:
        prev = st.session_state.get('prev_face_center')
        if prev is not None:
            dx = abs(face_cx - prev[0])
            if face_w > 0 and (dx / float(face_w)) > HEAD_MOVE_THRESHOLD:
                st.session_state['head_move_events'].append(time.time())
                try:
                    cv2.putText(img_rgb, 'Head Move', (10,210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,128,255), 2)
                except Exception:
                    pass
                try:
                    st.session_state['active_alerts'].append(('Head Move', time.time()))
                except Exception:
                    pass
        st.session_state['prev_face_center'] = (face_cx, face_cy)
    except Exception:
        pass
    except Exception:
        ear = None
        mar = None
        blink = False
        closed = False
        closed_frames = 0
        gaze = 'unknown'

    # detect hands (hand movement) using MediaPipe Hands if available
    try:
        hands_present = False
        # Ensure Hands is initialized (best-effort) without impacting other systems
        if '_mp_hands' in globals() and _mp_hands is None:
            try:
                _mp_hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.20, min_tracking_confidence=0.20)
            except Exception:
                _mp_hands = None
        if '_mp_hands' in globals() and _mp_hands is not None:
            try:
                # Process on clean image to avoid face overlays affecting detection
                detected = False
                hands_results = None
                try:
                    hands_input_rgb.flags.writeable = False
                except Exception:
                    pass
                # Pass 1: original size
                hands_results = _mp_hands.process(hands_input_rgb)
                if hands_results is not None and getattr(hands_results, 'multi_hand_landmarks', None):
                    detected = True
                # Pass 2: upscaled for small hands
                if not detected:
                    try:
                        h_h, w_h = hands_input_rgb.shape[:2]
                        scale = 1.5 if max(h_h, w_h) < 720 else 1.2
                        up = cv2.resize(hands_input_rgb, None, fx=scale, fy=scale)
                        hands_results_up = _mp_hands.process(up)
                        if hands_results_up is not None and getattr(hands_results_up, 'multi_hand_landmarks', None):
                            detected = True
                            hands_results = hands_results_up
                    except Exception:
                        pass
                # Pass 3: lower ROI (steering wheel area)
                if not detected:
                    try:
                        h_h, w_h = hands_input_rgb.shape[:2]
                        y0 = int(h_h * 0.35)
                        roi = hands_input_rgb[y0:h_h, :]
                        if roi is not None and roi.size > 0:
                            hands_results_roi = _mp_hands.process(roi)
                            if hands_results_roi is not None and getattr(hands_results_roi, 'multi_hand_landmarks', None):
                                detected = True
                                hands_results = hands_results_roi
                    except Exception:
                        pass
                try:
                    hands_input_rgb.flags.writeable = True
                except Exception:
                    pass
                if detected and hands_results is not None and getattr(hands_results, 'multi_hand_landmarks', None):
                    hands_present = True
                    try:
                        st.session_state['last_hands_count'] = len(hands_results.multi_hand_landmarks)
                    except Exception:
                        pass
                    # Draw hands for visual confirmation (does not affect logic)
                    try:
                        for hlm in hands_results.multi_hand_landmarks:
                            _mp_drawing.draw_landmarks(img_rgb, hlm, mp.solutions.hands.HAND_CONNECTIONS)
                    except Exception:
                        pass
                else:
                    try:
                        st.session_state['last_hands_count'] = 0
                    except Exception:
                        pass
            except Exception:
                hands_present = False
        # Fallback: simple motion detection on lower frame region if no hands detected
        if not hands_present:
            try:
                bg = st.session_state.get('hand_bg_subtractor')
                if bg is not None and time.time() >= st.session_state.get('hand_fallback_ready_time', 0):
                    # Use grayscale for stability
                    gray = cv2.cvtColor(hands_input_rgb, cv2.COLOR_RGB2GRAY)
                    fgmask = bg.apply(gray)
                    # focus on lower 60% of frame
                    hgt, wd = fgmask.shape[:2]
                    y0 = int(hgt * 0.4)
                    roi_mask = np.zeros_like(fgmask)
                    roi_mask[y0:hgt, :] = 255
                    # exclude face bbox region if available
                    try:
                        roi_mask[max(0, face_ymin-10):min(hgt, face_ymax+10), max(0, face_xmin-10):min(wd, face_xmax+10)] = 0
                    except Exception:
                        pass
                    fgmask = cv2.bitwise_and(fgmask, roi_mask)
                    # denoise
                    fgmask = cv2.medianBlur(fgmask, 5)
                    _, th = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)
                    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
                    # compute moving area
                    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    move_area = sum(cv2.contourArea(c) for c in cnts if cv2.contourArea(c) > 300)
                    area_thr = 0.01 * hgt * wd  # 1% of frame area
                    if move_area > area_thr:
                        now_t = time.time()
                        if now_t - st.session_state.get('last_hand_time', 0) > HAND_DETECT_COOLDOWN:
                            st.session_state['hand_move_events'].append(now_t)
                            st.session_state['last_hand_time'] = now_t
                            try:
                                frame_events.append(('Hand Move', now_t))
                                gray_alerts_frame.append(('Hand Move', now_t))
                            except Exception:
                                pass
                            try:
                                cv2.putText(img_rgb, 'Hand Move (FB)', (10,240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,200,0), 2)
                            except Exception:
                                pass
                            try:
                                st.session_state['active_alerts'].append(('Hand Move', now_t))
                            except Exception:
                                pass
            except Exception:
                pass
        elif hands_present:
            now_t = time.time()
            if now_t - st.session_state.get('last_hand_time', 0) > HAND_DETECT_COOLDOWN:
                st.session_state['hand_move_events'].append(now_t)
                st.session_state['last_hand_time'] = now_t
                # one-shot frame event for logging
                try:
                    frame_events.append(('Hand Move', now_t))
                    # Mirror to grayscale alerts as well
                    gray_alerts_frame.append(('Hand Move', now_t))
                except Exception:
                    pass
    except Exception:
        pass

    # Handle events: blink, yawn, eye_close
    try:
        now_t = time.time()
        # frame_events already exists for this frame
        if 'blink' in locals() and blink:
            now_t = time.time()
            if now_t - st.session_state.get('last_blink_time', 0) > 0.20:  # shorter min spacing
                st.session_state['blink_events'].append(now_t)
                st.session_state['blink_timestamps'].append(now_t)
                # keep only last 120s for rate
                while st.session_state['blink_timestamps'] and now_t - st.session_state['blink_timestamps'][0] > 120:
                    st.session_state['blink_timestamps'].popleft()
                st.session_state['last_blink_time'] = now_t
                frame_events.append(('Blink', now_t))
                # Mirror blink to grayscale alerts
                try:
                    gray_alerts_frame.append(('Blink', now_t))
                except Exception:
                    pass

        # --- Yawn detection (MAR-based, time-normalized) ---
        # Yawn detection using general MAR threshold and duration
        try:
            yawn_thr = MAR_THRESHOLD
            yawn_min_s = YAWN_MIN_SECONDS

            # Debug overlay: show MAR and threshold in the top-left
            try:
                if mar is not None:
                    cv2.putText(img_rgb, f"MAR: {mar:.3f} Thr: {yawn_thr:.3f}", (10, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            except Exception:
                pass

            if mar is not None and mar >= yawn_thr:
                if not st.session_state.get('yawn_active', False):
                    st.session_state['yawn_active'] = True
                    st.session_state['yawn_start_time'] = now_t
                else:
                    dur = now_t - st.session_state.get('yawn_start_time', now_t)
                    if dur >= yawn_min_s:
                        last_y = st.session_state.get('last_yawn_time', 0)
                        if now_t - last_y > YAWN_COOLDOWN:
                            st.session_state['yawn_events'].append(now_t)
                            st.session_state['last_yawn_time'] = now_t
                            frame_events.append(('Yawn', now_t))
                            try:
                                gray_alerts_frame.append(('Yawn', now_t))
                            except Exception:
                                pass
                            try:
                                # Small label near top-left
                                cv2.putText(img_rgb, 'Yawn', (10,150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
                                # Large central overlay so it is clearly visible
                                h_frame, w_frame = img_rgb.shape[:2]
                                cv2.putText(
                                    img_rgb,
                                    'YAWNING!',
                                    (int(w_frame * 0.18), int(h_frame * 0.55)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    2.0,
                                    (0, 0, 255),
                                    4,
                                    cv2.LINE_AA,
                                )
                            except Exception:
                                pass
                            try:
                                beep_alert()
                            except Exception:
                                pass
                            try:
                                st.session_state['active_alerts'].append(('Yawn', now_t))
                            except Exception:
                                pass
            else:
                # reset when MAR falls below threshold
                st.session_state['yawn_active'] = False
        except Exception:
            pass
        if closed and closed_frames >= SLOW_CLOSE_FRAMES:
            last_e = st.session_state.get('last_eye_alert_time', 0)
            if now_t - last_e > EYE_ALERT_COOLDOWN:
                st.session_state['eye_close_events'].append((now_t, int(closed_frames)))
                st.session_state['last_eye_alert_time'] = now_t
                frame_events.append(('Eye Close', now_t))
                # Mirror eye-close to grayscale alerts
                try:
                    gray_alerts_frame.append(('Eye Close', now_t))
                except Exception:
                    pass
                try:
                    beep_alert()
                except Exception:
                    pass
                try:
                    st.session_state['active_alerts'].append(('Eye Close', now_t))
                except Exception:
                    pass
    except Exception:
        pass

    # overlay gaze if provided by analyze_eye_movements
    try:
        if 'gaze' in locals() and gaze is not None:
            gx = gaze.upper() if isinstance(gaze, str) else str(gaze)
            try:
                cv2.putText(img_rgb, f'Gaze: {gx}', (10,270), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,50), 2)
            except Exception:
                pass
            # 1s gaze-away (left/right) detection with flicker tolerance and logging
            try:
                now_g = time.time()
                flicker_grace = 0.30  # seconds we allow brief non-left/right without reset
                if isinstance(gaze, str) and gaze.lower() in ('left','right'):
                    dir_now = gaze.lower()
                    if st.session_state.get('gaze_away_direction') != dir_now:
                        st.session_state['gaze_away_direction'] = dir_now
                        st.session_state['gaze_away_started_at'] = now_g
                        st.session_state['gaze_away_reported'] = False
                    # update last seen time and check dwell
                    st.session_state['gaze_away_last_seen_at'] = now_g
                    started = st.session_state.get('gaze_away_started_at', now_g)
                    if not st.session_state.get('gaze_away_reported') and (now_g - started) >= AWAY_REQUIRED_SECONDS:
                        st.session_state['gaze_events'].append(now_g)
                        st.session_state['gaze_away_reported'] = True
                        # log one-shot event for this frame
                        try:
                            if 'frame_events' in locals():
                                frame_events.append((f'Gaze Away {gx}', now_g))
                                # Mirror gaze event to grayscale alerts as well
                                gray_alerts_frame.append((f'Gaze Away {gx}', now_g))
                        except Exception:
                            pass
                        try:
                            st.session_state['active_alerts'].append((f'Gaze Away {gx}', now_g))
                        except Exception:
                            pass
                else:
                    # if we recently saw left/right within flicker_grace, keep timing; otherwise reset
                    last_seen = st.session_state.get('gaze_away_last_seen_at', 0.0)
                    if last_seen and (now_g - last_seen) <= flicker_grace:
                        # keep current direction/start; do nothing
                        pass
                    else:
                        st.session_state['gaze_away_direction'] = None
                        st.session_state['gaze_away_started_at'] = 0.0
                        st.session_state['gaze_away_reported'] = False
                        st.session_state['gaze_away_last_seen_at'] = 0.0
            except Exception:
                pass
    except Exception:
        pass

    # draw active alerts on frame and purge old ones
    try:
        nowa = time.time()
        alerts = st.session_state.get('active_alerts', [])
        # keep only recent
        alerts = [(m, t) for (m, t) in alerts if nowa - t <= ALERT_DISPLAY_SECONDS]

        # Prefer more important messages first (simple heuristic by prefix)
        def _priority(label: str) -> int:
            text = str(label).lower()
            if 'yawn' in text:
                return 0
            if 'microsleep' in text or 'eyes closed' in text or 'eye close' in text:
                return 1
            if 'no face' in text or 'driver missing' in text:
                return 2
            if 'gaze away' in text or 'look forward' in text:
                return 3
            if 'hand near face' in text or 'frequent head' in text:
                return 4
            return 5

        # remove duplicates while keeping latest timestamp and sort by priority then recency
        latest_by_msg = {}
        for msg, ts in alerts:
            latest_by_msg[msg] = max(latest_by_msg.get(msg, ts), ts)
        deduped = [(m, t) for m, t in latest_by_msg.items()]
        deduped.sort(key=lambda mt: (_priority(mt[0]), -mt[1]))

        # draw stacked messages at the top-left
        y0 = 30
        for idx, (msg, ts) in enumerate(deduped):
            try:
                cv2.putText(
                    img_rgb,
                    str(msg),
                    (10, y0 + idx * 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                )
            except Exception:
                pass
        st.session_state['active_alerts'] = alerts
    except Exception:
        pass

    # update simple aggregated counts from event buffers
    blink_count = len(st.session_state.get('blink_events', []))
    yawn_count = len(st.session_state.get('yawn_events', []))
    eye_close_count = len(st.session_state.get('eye_close_events', []))
    head_move_count = len(st.session_state.get('head_move_events', []))
    gaze_count = len(st.session_state.get('gaze_events', []))
    hand_move_count = len(st.session_state.get('hand_move_events', []))
    no_face_count = len(st.session_state.get('no_face_events', []))
    # Also fetch cumulative hands (normal)
    hands_norm_cum = int(st.session_state.get('hands_normal_cumulative', 0))

    # append to history
    hist = st.session_state.get('agg_history', [])
    hist.append((now_t, blink_count, yawn_count, eye_close_count, head_move_count, gaze_count, hands_norm_cum, no_face_count))
    if len(hist) > 120:
        hist.pop(0)
    st.session_state['agg_history'] = hist

    # write aggregated row to CSV if session active
    try:
        writer = st.session_state.get('agg_csv_writer')
        f = st.session_state.get('agg_csv_f')
        if writer is not None and f is not None:
            writer.writerow([time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now_t)), blink_count, yawn_count, eye_close_count, head_move_count, gaze_count, hands_norm_cum, no_face_count])
            try:
                f.flush()
            except Exception:
                pass
        else:
            try:
                _debug_log('No agg writer available when attempting to write aggregated row')
            except Exception:
                pass
    except Exception:
        pass

    # initialize recorder & driver log lazily
    try:
        if st.session_state.get('recorder') is None and st.session_state.get('session_started'):
            session_dir = st.session_state.get('session_dir')
            if session_dir:
                out_vid = os.path.join(session_dir, 'session_video.avi')
                out_csv = os.path.join(session_dir, 'session_frames.csv')
                h, w = frame.shape[:2]
                rec = Recorder(out_video=out_vid, out_csv=out_csv, fps=20, frame_size=(w, h))
                st.session_state['recorder'] = rec
                # create driver log file
                try:
                    if st.session_state.get('driver_log') is None:
                        st.session_state['driver_log'] = DriverLog(log_path=os.path.join(session_dir, 'session_log.csv'), overwrite=True)
                except Exception:
                    pass
                try:
                    # surface issues with VideoWriter/CSV immediately
                    if getattr(rec, 'writer', None) is None:
                        status_placeholder.warning('VideoWriter not available; video will not be saved for this session.')
                    if getattr(rec, 'csv_f', None) is None:
                        status_placeholder.warning('Per-frame CSV could not be opened; frames will not be logged.')
                except Exception:
                    pass
    except Exception:
        pass

    # write frame to recorder if active
    try:
        rec = st.session_state.get('recorder')
        if rec is not None:
            try:
                # Build context for rule evaluation
                try:
                    bt = st.session_state.get('blink_timestamps', deque())
                    bpm_rules = 0.0
                    if bt:
                        win = [t for t in bt if (bt[-1] - t) <= 60]
                        bpm_rules = float(len(win))
                except Exception:
                    bpm_rules = 0.0
                try:
                    gaze_dwell_s = 0.0
                    if st.session_state.get('gaze_away_direction') in ('left','right'):
                        started = float(st.session_state.get('gaze_away_started_at', 0.0) or 0.0)
                        if started > 0.0:
                            gaze_dwell_s = max(0.0, time.time() - started)
                except Exception:
                    gaze_dwell_s = 0.0
                ctx_rules = {
                    'now': time.time(),
                    'bpm': bpm_rules,
                    'closed_frames': int(closed_frames if 'closed_frames' in locals() else 0),
                    'gaze_dwell_s': float(gaze_dwell_s),
                }
                engine = st.session_state.get('rule_engine')
                # Use evaluate() for simplified alerts, overall level and condition
                eval_out = None
                try:
                    if engine is not None:
                        eval_out = engine.evaluate(
                            normal_events=frame_events,
                            gray_events=gray_alerts_frame,
                            ctx=ctx_rules,
                            state=st.session_state
                        )
                except Exception:
                    eval_out = None
                # Update UI/session state
                if isinstance(eval_out, dict):
                    st.session_state['alert_level'] = eval_out.get('level', st.session_state.get('alert_level', 'Low'))
                    st.session_state['driver_condition'] = eval_out.get('condition', st.session_state.get('driver_condition', 'Unknown'))
                    # also replace active_alerts with simplified alerts for on-screen stack (non-blocking)
                    try:
                        simp_alerts = eval_out.get('alerts') or []
                        now_ts = time.time()
                        st.session_state['active_alerts'].extend([(a, now_ts) for a in simp_alerts])
                    except Exception:
                        pass
                # Prefer one-shot events for precise logging; fall back to active alerts
                alerts_for_csv = frame_events if (isinstance(frame_events, list) and len(frame_events) > 0) else st.session_state.get('active_alerts', [])
                # Gray/CLAHE alerts collected separately
                alerts_for_csv_gray = gray_alerts_frame if (isinstance(gray_alerts_frame, list) and len(gray_alerts_frame) > 0) else []
                # We compute EAR/MAR on RGB; for grayscale logging, mirror the numeric values for now
                ear_gray = ear
                mar_gray = mar
                rec.write(
                    frame,
                    ear=ear,
                    mar=mar,
                    alerts=alerts_for_csv,
                    ear_gray=ear_gray,
                    mar_gray=mar_gray,
                    alerts_gray=alerts_for_csv_gray,
                    hands_normal=st.session_state.get('hands_count_normal', 0),
                    hands_gray=st.session_state.get('hands_count_grayscale', 0),
                )
            except Exception:
                pass
    except Exception:
        pass

    # Per-frame driver log entry
    try:
        dlog = st.session_state.get('driver_log')
        if dlog is not None:
            dlog.log(ear, mar, frame_events, fps=20)
    except Exception:
        pass

    # Calibration progress / completion
    try:
        if st.session_state.get('calibrating'):
            # show overlay text
            try:
                cv2.putText(img_rgb, 'CALIBRATING OPEN EYES...', (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            except Exception:
                pass
            samples = st.session_state.get('calibration_samples', [])
            start_t = st.session_state.get('calibration_start_time', 0)
            # complete if enough samples or time exceeded
            if (len(samples) >= 50) or (time.time() - start_t > 4.0):
                tmpl = None
                try:
                    tmpl = compute_eye_template(samples)
                except Exception:
                    tmpl = None
                baseline_ear = None
                try:
                    # compute median EAR & MAR over collected samples
                    ears = []
                    mars = []
                    for smp in samples:
                        try:
                            e_tmp, m_tmp = compute_ear_mar(smp)
                            if e_tmp:
                                ears.append(e_tmp)
                            if m_tmp:
                                mars.append(m_tmp)
                        except Exception:
                            pass
                    if ears:
                        baseline_ear = float(np.median(ears))
                        st.session_state['ear_baseline'] = baseline_ear
                        dyn_thr = max(0.12, min(baseline_ear - 0.02, baseline_ear * 0.72))
                        st.session_state['ear_dynamic_threshold'] = dyn_thr
                        _debug_log(f'Calibration EAR baseline={baseline_ear:.3f} dyn_thr={dyn_thr:.3f}')
                    if mars:
                        baseline_mar = float(np.median(sorted(mars)[: max(5, len(mars)//3)]))
                        st.session_state['mouth_baseline'] = baseline_mar
                        dyn_mar = baseline_mar + max(0.15, baseline_mar * 0.60)
                        dyn_mar = min(max(dyn_mar, 0.45), 0.95)
                        st.session_state['mar_dynamic_threshold'] = dyn_mar
                        _debug_log(f'Calibration MAR baseline={baseline_mar:.3f} dyn_mar={dyn_mar:.3f}')
                except Exception:
                    pass
                if tmpl is not None:
                    st.session_state['eye_template'] = tmpl
                    _debug_log('Calibration template created')
                else:
                    _debug_log('Calibration failed to create template')
                st.session_state['calibrating'] = False
                st.session_state['calibration_samples'] = []
    except Exception:
        pass

    # debug overlay: show numeric diagnostics to help tune thresholds
    try:
        dbg_vals = []
        try:
            dbg_vals.append(f'EAR:{ear:.2f}')
        except Exception:
            dbg_vals.append('EAR:N/A')
        try:
            dbg_vals.append(f'MAR:{mar:.2f}')
        except Exception:
            dbg_vals.append('MAR:N/A')
        try:
            dbg_vals.append(f"THR:{st.session_state.get('ear_dynamic_threshold', EAR_THRESHOLD):.2f}")
        except Exception:
            dbg_vals.append('THR:N/A')
        try:
            dbg_vals.append(f"MTHR:{st.session_state.get('mar_dynamic_threshold', MAR_THRESHOLD):.2f}")
        except Exception:
            dbg_vals.append('MTHR:N/A')
        try:
            dbg_vals.append(f"NF:{no_face_count}")
        except Exception:
            dbg_vals.append('NF:N/A')
        try:
            closed_f = closed_frames if closed else 0
            dbg_vals.append(f'CF:{closed_f}')
        except Exception:
            dbg_vals.append('CF:N/A')
        try:
            gaze_dir = gaze if gaze is not None else 'unknown'
            dbg_vals.append(f'GZE:{gaze_dir}')
        except Exception:
            dbg_vals.append('GZE:N/A')
        try:
            alerts = st.session_state.get('active_alerts', [])
            dbg_vals.append(f'ALRTS:{len(alerts)}')
        except Exception:
            dbg_vals.append('ALRTS:N/A')
        # Show last hands count for troubleshooting
        try:
            dbg_vals.append(f"HND:{int(st.session_state.get('last_hands_count', 0))}")
        except Exception:
            dbg_vals.append('HND:N/A')
        try:
            # compute blinks per minute (rolling 120s window scaled)
            bt = st.session_state.get('blink_timestamps', deque())
            bpm = 0.0
            if bt:
                window = [t for t in bt if (bt[-1] - t) <= 60]
                bpm = len(window)
            dbg_vals.append(f'BPM:{bpm}')
        except Exception:
            dbg_vals.append('BPM:N/A')
        try:
            cv2.putText(img_rgb, '  '.join(dbg_vals), (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        except Exception:
            pass
    except Exception:
        pass

    # show processed video in main area (update deprecated param usage)
    # Replace single image with side-by-side normal + grayscale views
    try:
        gray_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    except Exception:
        gray_img = None
    try:
        video_left.image(img_rgb, channels='RGB', use_container_width=True)
        if gray_img is not None:
            video_right.image(gray_img, clamp=True, use_container_width=True)
        else:
            video_right.image(img_rgb, channels='RGB', use_container_width=True)
    except Exception:
        # Fallback to old single placeholder if columns fail for any reason
        try:
            st.image(img_rgb, channels='RGB', use_container_width=True)
        except Exception:
            pass

    # brief status update in sidebar
    try:
        nowa = time.time()
        elapsed = nowa - st.session_state.get('session_start_time', nowa)
        elapsed_str = f"{int(elapsed//60)}:{int(elapsed%60):02d}"
        hands_norm_cum = int(st.session_state.get('hands_normal_cumulative', 0))
        # Show new Alert Level and Driver Condition
        level = st.session_state.get('alert_level', 'Low')
        cond = st.session_state.get('driver_condition', 'Unknown')
        status_placeholder.markdown(
            f"### Status\n"
            f"- Elapsed: {elapsed_str}  \n"
            f"- Alert Level: {level}  \n"
            f"- Driver Condition: {cond}  \n"
            f"- Blinks: {blink_count}  \n"
            f"- Yawns: {yawn_count}  \n"
            f"- Eye Close: {eye_close_count}  \n"
            f"- Head Moves: {head_move_count}  \n"
            f"- Gazes: {gaze_count}  \n"
            f"- Hands (Normal Cum): {hands_norm_cum}  \n"
            f"- Hands (Normal): {int(st.session_state.get('hands_count_normal', 0))}  \n"
            f"- Hands (Grayscale): {int(st.session_state.get('hands_count_grayscale', 0))}  \n"
            f"- No Face: {no_face_count}")
    except Exception:
        pass

    # throttle loop to match camera frame rate
    time.sleep(1.0/20.0)
