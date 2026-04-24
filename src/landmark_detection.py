import cv2
import numpy as np
import time

# Import MediaPipe safely
try:
    import mediapipe as mp
    _mp_available = True
except Exception:
    mp = None
    _mp_available = False

_face_mesh = None
_hand = None
_drawing_utils = None
_drawing_styles = None


def init_detectors(enable_hands: bool = False, force_mediapipe: bool = False, *args, **kwargs):
    """Initialize MediaPipe face mesh and hands.
    Additional args accepted for backward compatibility (ignored).
    """
    global _face_mesh, _hand, _drawing_utils, _drawing_styles

    if not _mp_available:
        raise RuntimeError("Mediapipe not available")

    # Face mesh
    if _face_mesh is None:
        _face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,  # enables iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    # Hands
    if enable_hands and _hand is None:
        _hand = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    _drawing_utils = mp.solutions.drawing_utils
    _drawing_styles = mp.solutions.drawing_styles


def detect_landmarks(frame):
    """Return face landmarks as numpy array [(x,y), ...]."""
    global _face_mesh
    if _face_mesh is None:
        return None

    h, w = frame.shape[:2]
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = _face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None

    lm = results.multi_face_landmarks[0]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm.landmark]
    return np.array(pts)


def detect_hand_landmarks(frame, use_clahe: bool = False):
    """Return tuple (list_of_hand_landmarks, confidence).
    - list_of_hand_landmarks: list where each item is [(x,y), ...] for a hand.
    - confidence: average handedness score if available, else None.
    If use_clahe=True, preprocess frame with CLAHE on luminance to enhance contrast.
    """
    global _hand
    if _hand is None:
        return None, None

    h, w = frame.shape[:2]

    # Preprocess: optional CLAHE on grayscale, then back to 3-channel RGB
    if use_clahe:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_eq = clahe.apply(gray)
            img_rgb = cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2RGB)
        except Exception:
            # Fallback to standard conversion
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = _hand.process(img_rgb)
    if not results or not results.multi_hand_landmarks:
        return None, None

    hands_pts = []
    for hand_landmarks in results.multi_hand_landmarks:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
        hands_pts.append(pts)

    # Compute a simple confidence proxy from handedness scores if present
    conf = None
    try:
        if results.multi_handedness:
            scores = []
            for h_cls in results.multi_handedness:
                if hasattr(h_cls, 'classification') and h_cls.classification:
                    scores.append(h_cls.classification[0].score)
            if scores:
                conf = float(np.mean(scores))
    except Exception:
        conf = None

    return hands_pts, conf


def detect_from_camera(src=0, width=640, height=480, enable_hands=True):
    """Run live detection with overlay."""
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    init_detectors(enable_hands=enable_hands)

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Face landmarks
            landmarks = detect_landmarks(frame)
            if landmarks is not None:
                # Draw using MediaPipe drawing utils
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = _face_mesh.process(img_rgb)
                for lm in results.multi_face_landmarks:
                    _drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=lm,
                        connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=_drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                # Highlight iris points
                for idx in [474, 475, 476, 477, 469, 470, 471, 472]:
                    (x, y) = landmarks[idx]
                    cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)
            else:
                cv2.putText(frame, "No Face Detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Hand landmarks (normal)
            hand_landmarks, conf = detect_hand_landmarks(frame, use_clahe=False)
            if hand_landmarks:
                for hand in hand_landmarks:
                    for (x, y) in hand:
                        cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)
                if conf is not None:
                    cv2.putText(frame, f"Hands:{len(hand_landmarks)} Conf:{conf:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
            else:
                # Hand landmarks (CLAHE)
                hand_landmarks_c, conf_c = detect_hand_landmarks(frame, use_clahe=True)
                if hand_landmarks_c:
                    for hand in hand_landmarks_c:
                        for (x, y) in hand:
                            cv2.circle(frame, (x, y), 2, (0, 0, 255), -1)
                    if conf_c is not None:
                        cv2.putText(frame, f"CLAHE Hands:{len(hand_landmarks_c)} Conf:{conf_c:.2f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

            # FPS counter
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time)
            prev_time = curr_time
            cv2.putText(frame, f"FPS: {int(fps)}", (10, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow('Driver Monitoring - Press Q to quit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
