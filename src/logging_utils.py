import csv
import time
import os
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple, Union

LOG_PATH = "logs/driver_alert_log.csv"
LOG_FIELDS = ["Timestamp", "EAR", "MAR", "Alert", "FPS"]

# New: Hand detection log path and fields
HAND_LOG_PATH = "logs/hand_detection_log.csv"
HAND_LOG_FIELDS = ["Timestamp", "Mode", "Hands_Detected", "Confidence"]


def initialize_log(log_path: str = LOG_PATH, overwrite: bool = True) -> str:
    """Create / reset the flat log CSV.
    overwrite=False will append only if file absent.
    Returns the resolved path.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    mode = 'w' if (overwrite or not os.path.exists(log_path)) else 'a'
    with open(log_path, mode, newline='') as f:
        if mode == 'w':
            writer = csv.writer(f)
            writer.writerow(LOG_FIELDS)
    return log_path


def initialize_hand_log(log_path: str = HAND_LOG_PATH, overwrite: bool = False) -> str:
    """Initialize or append to the hand detection CSV log."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    need_header = overwrite or not os.path.exists(log_path)
    with open(log_path, 'w' if overwrite else 'a', newline='') as f:
        if need_header:
            writer = csv.writer(f)
            writer.writerow(HAND_LOG_FIELDS)
    return log_path


def _format_float(val: Optional[float], fmt: str = "{:.2f}") -> str:
    try:
        if val is None:
            return "N/A"
        return fmt.format(float(val))
    except Exception:
        return "N/A"


def log_metrics(ear: Optional[float], mar: Optional[float], alerts: Optional[Sequence[Tuple[str, float]]], fps: Union[float,int], log_path: str = LOG_PATH, timestamp: Optional[float] = None) -> None:
    """Append a single row of metrics.
    alerts: sequence of (label, time) or any tuple where first element is label.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    ts_struct = time.localtime(timestamp or time.time())
    ts_str = time.strftime("%Y-%m-%d %H:%M:%S", ts_struct)
    try:
        alert_labels: List[str] = []
        if alerts:
            for a in alerts:
                try:
                    label = a[0] if isinstance(a, (list, tuple)) else str(a)
                    if label:
                        alert_labels.append(str(label))
                except Exception:
                    continue
        alert_type = ";".join(alert_labels) if alert_labels else "None"
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                ts_str,
                _format_float(ear),
                _format_float(mar),
                alert_type,
                _format_float(float(fps) if fps is not None else None, fmt="{:.1f}"),
            ])
    except Exception:
        # best-effort; avoid crashing the main loop
        pass


def log_hand_metrics(mode: str, hands_detected: int, confidence: Optional[float], log_path: str = HAND_LOG_PATH, timestamp: Optional[float] = None) -> None:
    """Append a hand detection row.
    mode: 'Normal' or 'Grayscale'
    hands_detected: count of hands
    confidence: average confidence (may be None)
    """
    try:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        ts_struct = time.localtime(timestamp or time.time())
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S", ts_struct)
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                ts_str,
                mode,
                int(hands_detected),
                _format_float(confidence) if confidence is not None else "N/A",
            ])
    except Exception:
        pass


def generate_report(out_path: str = 'logs/report.txt', log_path: str = LOG_PATH) -> Optional[str]:
    """Generate a simple frequency report. Returns output path or None."""
    if not os.path.exists(log_path):
        return None
    counts: Counter = Counter()
    total = 0
    with open(log_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            alert_field = row.get('Alert')
            if alert_field and alert_field != 'None':
                for a in alert_field.split(';'):
                    label = a.strip()
                    if label:
                        counts[label] += 1
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        f.write(f'Total rows: {total}\n')
        if total:
            for k, v in counts.most_common():
                pct = (v / total) * 100.0
                f.write(f'{k}: {v} ({pct:.1f}%)\n')
        else:
            f.write('No data.\n')
    return out_path


class DriverLog:
    """Reusable logger keeping the file handle open (better performance).
    Use: log = DriverLog(); log.log(...); log.close()
    """
    def __init__(self, log_path: str = LOG_PATH, overwrite: bool = False):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        need_header = overwrite or not os.path.exists(log_path)
        self.f = open(log_path, 'w' if overwrite else 'a', newline='') if need_header else open(log_path, 'a', newline='')
        self.writer = csv.writer(self.f)
        if need_header:
            self.writer.writerow(LOG_FIELDS)
            self.f.flush()

    def log(self, ear: Optional[float], mar: Optional[float], alerts: Optional[Sequence[Tuple[str, float]]], fps: Union[float,int], timestamp: Optional[float] = None):
        ts_struct = time.localtime(timestamp or time.time())
        ts_str = time.strftime("%Y-%m-%d %H:%M:%S", ts_struct)
        alert_labels: List[str] = []
        if alerts:
            for a in alerts:
                try:
                    label = a[0] if isinstance(a, (list, tuple)) else str(a)
                    if label:
                        alert_labels.append(str(label))
                except Exception:
                    continue
        alert_type = ";".join(alert_labels) if alert_labels else "None"
        try:
            self.writer.writerow([
                ts_str,
                _format_float(ear),
                _format_float(mar),
                alert_type,
                _format_float(float(fps) if fps is not None else None, fmt="{:.1f}"),
            ])
            self.f.flush()
        except Exception:
            pass

    def summary(self) -> dict:
        self.f.flush()
        if not os.path.exists(self.log_path):
            return {}
        counts: Counter = Counter()
        total = 0
        with open(self.log_path, 'r') as f_in:
            reader = csv.DictReader(f_in)
            for row in reader:
                total += 1
                alert_field = row.get('Alert')
                if alert_field and alert_field != 'None':
                    for a in alert_field.split(';'):
                        label = a.strip()
                        if label:
                            counts[label] += 1
        return {
            'total_rows': total,
            'alerts': dict(counts),
            'alert_rates_pct': {k: (v / total * 100.0) if total else 0.0 for k, v in counts.items()}
        }

    def close(self):
        try:
            if not self.f.closed:
                self.f.flush()
                self.f.close()
        except Exception:
            pass

# Backwards compatibility aliases
create_log = initialize_log
append_log = log_metrics

__all__ = [
    'LOG_PATH', 'LOG_FIELDS', 'initialize_log', 'log_metrics', 'generate_report', 'DriverLog',
    'HAND_LOG_PATH', 'HAND_LOG_FIELDS', 'initialize_hand_log', 'log_hand_metrics'
]
