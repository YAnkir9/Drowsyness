import os
import csv
import time
import logging
import cv2

class Recorder:
    def __init__(self, out_video='logs/session.avi', out_csv='logs/session_labels.csv', fps=20, frame_size=(640,480), fourcc='XVID'):
        os.makedirs(os.path.dirname(out_video) or '.', exist_ok=True)
        os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
        self.out_video = out_video
        self.out_csv = out_csv
        self.fps = fps
        self.frame_size = frame_size
        codec = cv2.VideoWriter_fourcc(*fourcc)
        writer = None
        try:
            writer = cv2.VideoWriter(out_video, codec, float(fps), (frame_size[0], frame_size[1]))
            # VideoWriter may be created but not opened; check and drop it if unusable
            if writer is None or (hasattr(writer, 'isOpened') and not writer.isOpened()):
                logging.warning(f"VideoWriter failed to open for {out_video}; video will not be saved.")
                try:
                    # safe release if possible
                    if writer is not None and hasattr(writer, 'release'):
                        writer.release()
                except Exception:
                    pass
                writer = None
        except Exception:
            writer = None
        self.writer = writer
        try:
            self.csv_f = open(out_csv, 'w', newline='')
            self.csv_writer = csv.writer(self.csv_f)
            # Extended header to include grayscale metrics and hand counts
            self.csv_writer.writerow(['timestamp', 'frame_index', 'ear', 'mar', 'ear_gray', 'mar_gray', 'hands_normal', 'hands_gray', 'alerts', 'alerts_gray'])
            try:
                # flush header immediately
                self.csv_f.flush()
            except Exception:
                pass
        except Exception:
            self.csv_f = None
            self.csv_writer = None
        self.frame_index = 0

    def record_frame(self, frame, ear=None, mar=None, alerts=None, timestamp=None, ear_gray=None, mar_gray=None, alerts_gray=None, hands_normal=None, hands_gray=None):
        # ensure frame size
        if frame is None:
            return
        ts = timestamp or time.time()
        # resize if shape doesn't match
        h, w = frame.shape[:2]
        target_w, target_h = self.frame_size
        if (w, h) != (target_w, target_h):
            try:
                frame_out = cv2.resize(frame, (target_w, target_h))
            except Exception:
                frame_out = frame
        else:
            frame_out = frame
        # write frame if writer available
        try:
            if hasattr(self, 'writer') and self.writer is not None:
                # protect against writer being invalidated
                try:
                    self.writer.write(frame_out)
                except Exception:
                    logging.exception('Failed to write frame to VideoWriter; disabling writer.')
                    try:
                        if hasattr(self.writer, 'release'):
                            self.writer.release()
                    except Exception:
                        pass
                    self.writer = None
        except Exception:
            pass
        try:
            # build alert text safely
            alert_text = 'None'
            if alerts:
                try:
                    alert_text = ';'.join([str(a[0]) for a in alerts if a])
                except Exception:
                    try:
                        alert_text = str(alerts)
                    except Exception:
                        alert_text = 'Unknown'
            alert_text_gray = 'None'
            if alerts_gray:
                try:
                    alert_text_gray = ';'.join([str(a[0]) for a in alerts_gray if a])
                except Exception:
                    try:
                        alert_text_gray = str(alerts_gray)
                    except Exception:
                        alert_text_gray = 'Unknown'
            ear_str = f"{ear:.2f}" if ear is not None else 'N/A'
            mar_str = f"{mar:.2f}" if mar is not None else 'N/A'
            ear_gray_str = f"{ear_gray:.2f}" if ear_gray is not None else 'N/A'
            mar_gray_str = f"{mar_gray:.2f}" if mar_gray is not None else 'N/A'
            hands_norm_str = int(hands_normal) if hands_normal is not None else 0
            hands_gray_str = int(hands_gray) if hands_gray is not None else 0
            if getattr(self, 'csv_writer', None) is not None:
                try:
                    self.csv_writer.writerow([
                        time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts)),
                        self.frame_index,
                        ear_str,
                        mar_str,
                        ear_gray_str,
                        mar_gray_str,
                        hands_norm_str,
                        hands_gray_str,
                        alert_text,
                        alert_text_gray,
                    ])
                    # try to flush to ensure data is persisted
                    if getattr(self, 'csv_f', None) is not None:
                        try:
                            self.csv_f.flush()
                        except Exception:
                            pass
                except Exception:
                    logging.exception('Failed to write to CSV in Recorder')
        except Exception:
            pass
        self.frame_index += 1

    def write(self, frame, ear=None, mar=None, alerts=None, timestamp=None, ear_gray=None, mar_gray=None, alerts_gray=None, hands_normal=None, hands_gray=None):
        """Compatibility alias: app.py calls rec.write(...). Delegate to record_frame."""
        try:
            self.record_frame(frame, ear=ear, mar=mar, alerts=alerts, timestamp=timestamp, ear_gray=ear_gray, mar_gray=mar_gray, alerts_gray=alerts_gray, hands_normal=hands_normal, hands_gray=hands_gray)
        except Exception:
            pass

    def stop(self):
        try:
            if hasattr(self, 'writer') and self.writer is not None:
                try:
                    if hasattr(self.writer, 'release'):
                        self.writer.release()
                except Exception:
                    pass
                self.writer = None
        except Exception:
            pass
        try:
            if hasattr(self, 'csv_f') and self.csv_f is not None:
                try:
                    try:
                        # flush before closing
                        self.csv_f.flush()
                    except Exception:
                        pass
                    self.csv_f.close()
                except Exception:
                    pass
                self.csv_f = None
        except Exception:
            pass

    # alias close for stop
    def close(self):
        """Alias for stop() to support different code paths."""
        try:
            self.stop()
        except Exception:
            pass
