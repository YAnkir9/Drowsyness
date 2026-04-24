import cv2
import time


def initialize_video(width=640, height=480, src=0):
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {src}")
    return cap


def get_frame(cap):
    if cap is None:
        return None
    ret, frame = cap.read()
    if not ret:
        return None
    return frame


def calculate_fps(prev_time):
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time) if prev_time > 0 and curr_time != prev_time else 0.0
    return fps, curr_time
