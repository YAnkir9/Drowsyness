import numpy as np
import logging

# Lazy beep initialization (optional dependency)
beep = None
_beep_pygame = None


def _init_beep(frequency=440, duration_ms=300, volume=0.5):
    """Initialize a pygame-based beep sound. Fail silently if pygame not available."""
    global beep, _beep_pygame
    if beep is not None:
        return
    try:
        import pygame
        pygame.mixer.init(frequency=22050, size=-16, channels=1)
        samples = int(22050 * (duration_ms / 1000.0))
        t = np.linspace(0, duration_ms / 1000.0, samples, False)
        wave = np.sin(2 * np.pi * frequency * t) * (2**15 - 1)
        audio = wave.astype(np.int16)
        sound = pygame.sndarray.make_sound(audio)
        sound.set_volume(volume)
        beep = sound
        _beep_pygame = pygame
    except Exception as e:
        logging.debug(f"Beep init failed (pygame missing?): {e}")
        beep = None
        _beep_pygame = None


def _play_beep(long=False):
    """Play a beep (short = warning, long = critical) if initialized and available."""
    try:
        _init_beep()
        if beep is not None and _beep_pygame is not None:
            if not _beep_pygame.mixer.get_busy():
                if long:
                    beep.play(maxtime=600)  # longer tone for critical
                else:
                    beep.play(maxtime=250)
        else:
            print("\a", end="")  # system bell fallback
    except Exception as e:
        logging.debug(f"Beep play failed: {e}")


def _get(cfg, key, default):
    """Helper: fetch value from config with support for nested 'thresholds' dict."""
    if isinstance(cfg, dict):
        if key in cfg:
            return cfg.get(key, default)
        if "thresholds" in cfg and key in cfg["thresholds"]:
            return cfg["thresholds"].get(key, default)
    return default


def _check_alert(name, frames, consec, critical, color_warning, color_critical):
    """Generate warning/critical alerts with optional beep."""
    alerts = []
    if frames >= consec:
        alerts.append((f"{name} (Warning)", color_warning))
    if frames >= critical:
        alerts.append((f"{name} (Critical)", color_critical))
        _play_beep(long=True)
    return alerts


def trigger_alerts(ear, mar, *args, **kwargs):
    """Trigger alerts based on EAR, MAR, hand/gaze/head counters.

    Supported signatures:
      trigger_alerts(ear, mar, counters, config)
      trigger_alerts(ear, mar, cheek, counters, config)

    counters: dict with keys 'drowsy','yawn','hand','noface','blinkrate','gaze','combined'
    config: dict with threshold/frequency settings OR a mapping with nested 'thresholds' key

    Returns:
        list of tuples (text, color)
    """
    # Parse args
    cheek = None
    counters = {}
    config = {}
    if len(args) == 2:
        counters, config = args
    elif len(args) == 3:
        cheek, counters, config = args
    else:
        counters = kwargs.get("counters", {})
        config = kwargs.get("config", {})

    if ear is None or mar is None:
        return []

    # Frame counters
    ear_frames = counters.get("drowsy", 0)
    yawn_frames = counters.get("yawn", 0)
    hand_frames = counters.get("hand", 0)
    noface_frames = counters.get("noface", 0)
    blinkrate = counters.get("blinkrate", 0)  # blinks per minute or per window
    gaze_away = counters.get("gaze", 0)       # gaze away count
    combined = counters.get("combined", 0)    # critical multi-factor flag

    # Warning thresholds
    ear_consec = _get(config, "ear_consec_frames", 20)
    mar_consec = _get(config, "mar_consec_frames", 15)
    hand_consec = _get(config, "hand_consec_frames", 5)
    noface_consec = _get(config, "noface_consec_frames", 30)  # ~1.5 sec at 20 fps
    blinkrate_thresh = _get(config, "blinkrate_thresh", 25)   # blinks/min threshold
    gaze_consec = _get(config, "gaze_consec_frames", 15)

    # Critical thresholds (configurable, fallback = 2x)
    ear_critical = _get(config, "ear_critical_frames", ear_consec * 2)
    mar_critical = _get(config, "mar_critical_frames", mar_consec * 2)
    hand_critical = _get(config, "hand_critical_frames", hand_consec * 2)
    noface_critical = _get(config, "noface_critical_frames", noface_consec * 2)
    gaze_critical = _get(config, "gaze_critical_frames", gaze_consec * 2)

    alerts = []
    # Existing alerts
    alerts.extend(_check_alert("Drowsy Alert", ear_frames, ear_consec, ear_critical, (0, 0, 200), (0, 0, 150)))
    alerts.extend(_check_alert("Yawning Alert", yawn_frames, mar_consec, mar_critical, (0, 0, 200), (0, 0, 150)))
    alerts.extend(_check_alert("Hand Movement", hand_frames, hand_consec, hand_critical, (0, 0, 200), (0, 0, 150)))

    # New alerts
    if noface_frames >= noface_consec:
        alerts.append(("No Face Detected (Warning)", (200, 100, 0)))
    if noface_frames >= noface_critical:
        alerts.append(("No Face Detected (Critical)", (200, 50, 0)))
        _play_beep(long=True)

    if blinkrate >= blinkrate_thresh:
        alerts.append(("High Blink Rate (Drowsy)", (150, 0, 200)))
        _play_beep()

    if gaze_away >= gaze_consec:
        alerts.append(("Looking Away (Warning)", (100, 100, 255)))
    if gaze_away >= gaze_critical:
        alerts.append(("Looking Away (Critical)", (50, 50, 200)))
        _play_beep(long=True)

    if combined > 0:
        alerts.append(("⚠ Critical Inattention – Stop Vehicle ⚠", (0, 0, 0)))
        _play_beep(long=True)

    return alerts
