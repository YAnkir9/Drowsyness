import cv2


def draw_visuals(frame, ear, mar, alerts, counters, fps, hand_landmarks=None, hand_move_count: int = None):
    if ear is not None:
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"MAR: {mar:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS: {int(fps)}", (frame.shape[1] - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(frame, f"Drowsy Counter: {counters['drowsy']}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    cv2.putText(frame, f"Yawn Counter: {counters['yawn']}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)

    # Draw alerts
    for i, (alert_text, color) in enumerate(alerts):
        cv2.putText(frame, alert_text, (10, 140 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Draw hand landmarks (red dots)
    try:
        if hand_landmarks:
            for hand in hand_landmarks:
                for (x, y) in hand:
                    cv2.circle(frame, (int(x), int(y)), 2, (0, 0, 255), -1)
    except Exception:
        pass

    # Show hand move counter if provided
    if hand_move_count is not None:
        cv2.putText(frame, f"Hand Moves: {int(hand_move_count)}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    return frame
