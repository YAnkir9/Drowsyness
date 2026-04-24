from typing import List, Tuple, Dict, Any
import time


def _prune_recent(ts_list, now_t: float, window_s: float):
    try:
        items = list(ts_list) if ts_list is not None else []
    except Exception:
        items = []
    cutoff = now_t - float(window_s)
    return [t for t in items if (t or now_t) >= cutoff]


class RuleEngine:
    def __init__(self,
                 # Psychological standards: NHTSA/AASM/SAE aligned
                 eye_close_crit_frames: int = 60,        # ~3s @20 FPS, microsleep threshold
                 low_blink_bpm: float = 5.0,             # fatigue <~6 BPM
                 high_blink_bpm: float = 35.0,           # stress >~35 BPM
                 yawn_burst_count: int = 2,              # repeated yawns in short window
                 yawn_burst_window_s: float = 30.0,
                 low_blink_cooldown_s: float = 30.0,
                 high_blink_cooldown_s: float = 30.0,
                 gaze_warn_s: float = 1.5,               # SAE J2944: >1.5s warn
                 gaze_crit_s: float = 3.0,               # SAE/NHTSA: >2.5s critical
                 # Composite/advanced thresholds and cooldowns
                 window_short_s: float = 20.0,
                 window_head_s: float = 30.0,
                 window_no_face_s: float = 10.0,
                 focus_ok_cooldown_s: float = 15.0,
                 distracted_cooldown_s: float = 20.0,
                 drowsy_cooldown_s: float = 20.0,
                 head_move_warn_count: int = 6,      # in 30s
                 hand_near_warn_count: int = 3,      # in 20s (psych studies)
                 gaze_away_warn_count: int = 3,      # in 20s
                 no_face_escalate_count: int = 2,    # in 10s
                 focus_bpm_min: float = 10.0,
                 focus_bpm_max: float = 25.0,
                 drowsy_warn_score: int = 3,
                 drowsy_crit_score: int = 5,
                 # Yawn-specific tuning
                 yawn_freq_warn_count: int = 2,
                 yawn_freq_warn_window_s: float = 30.0,
                 yawn_freq_cooldown_s: float = 30.0,
                 yawn_rate_window_s: float = 120.0,
                 yawn_rate_warn_count: int = 3,
                 yawn_rate_crit_count: int = 6,
                 yawn_rate_cooldown_s: float = 60.0,
                 yawn_refractory_s: float = 2.0,        # coalesce yawns within this window
                 # Adaptive sensitivity (professional robustness)
                 driving_duration_s: float = 3600.0,     # 1 hour default
                 lighting_factor: float = 1.0,           # >1.0 => low light
                 time_of_day_factor: float = 1.0,        # 1.3 at night (22:00-06:00)
                 high_suppresses_medium_s: float = 10.0, # High alerts suppress Medium for this window
                 hand_face_near_px: float = 70.0):       # proximity threshold
        self.eye_close_crit_frames = eye_close_crit_frames
        self.low_blink_bpm = low_blink_bpm
        self.high_blink_bpm = high_blink_bpm
        self.yawn_burst_count = yawn_burst_count
        self.yawn_burst_window_s = yawn_burst_window_s
        self.low_blink_cooldown_s = low_blink_cooldown_s
        self.high_blink_cooldown_s = high_blink_cooldown_s
        self.gaze_warn_s = gaze_warn_s
        self.gaze_crit_s = gaze_crit_s
        # advanced
        self.window_short_s = window_short_s
        self.window_head_s = window_head_s
        self.window_no_face_s = window_no_face_s
        self.focus_ok_cooldown_s = focus_ok_cooldown_s
        self.distracted_cooldown_s = distracted_cooldown_s
        self.drowsy_cooldown_s = drowsy_cooldown_s
        self.head_move_warn_count = head_move_warn_count
        self.hand_near_warn_count = hand_near_warn_count
        self.gaze_away_warn_count = gaze_away_warn_count
        self.no_face_escalate_count = no_face_escalate_count
        self.focus_bpm_min = focus_bpm_min
        self.focus_bpm_max = focus_bpm_max
        self.drowsy_warn_score = drowsy_warn_score
        self.drowsy_crit_score = drowsy_crit_score
        # Yawn-specific
        self.yawn_freq_warn_count = yawn_freq_warn_count
        self.yawn_freq_warn_window_s = yawn_freq_warn_window_s
        self.yawn_freq_cooldown_s = yawn_freq_cooldown_s
        self.yawn_rate_window_s = yawn_rate_window_s
        self.yawn_rate_warn_count = yawn_rate_warn_count
        self.yawn_rate_crit_count = yawn_rate_crit_count
        self.yawn_rate_cooldown_s = yawn_rate_cooldown_s
        self.yawn_refractory_s = yawn_refractory_s
        # Adaptive
        self.driving_duration_s = driving_duration_s
        self.lighting_factor = lighting_factor
        self.time_of_day_factor = time_of_day_factor
        self.high_suppresses_medium_s = high_suppresses_medium_s
        self.hand_face_near_px = hand_face_near_px

    def _norm(self, s: str) -> str:
        try:
            return str(s or '').strip().lower()
        except Exception:
            return ''

    def _ensure_histories(self, state: Dict[str, Any]):
        state.setdefault('hand_near_face_events', [])
        state.setdefault('mapped_gaze_events', [])
        state.setdefault('mapped_head_moves', [])
        state.setdefault('mapped_no_face', [])
        state.setdefault('last_focused_msg', 0.0)
        state.setdefault('last_distracted_msg', 0.0)
        state.setdefault('last_drowsy_msg', 0.0)
        state.setdefault('last_low_blink_warn', 0.0)
        state.setdefault('last_high_blink_warn', 0.0)
        state.setdefault('last_yawn_burst_time', 0.0)
        # Yawn-specific cooldowns
        state.setdefault('last_yawn_freq_msg', 0.0)
        state.setdefault('last_yawn_rate_msg', 0.0)
        # Alert prioritization and camera state
        state.setdefault('last_high_alert_time', 0.0)
        state.setdefault('last_resolution', None)

    def _update_histories_from_frame(self, normal_events, gray_events, now_t, state, ctx: Dict[str, Any] = None):
        # Use raw event names (before severity mapping)
        # Optional hand-face distance gating via ctx
        dist_px = None
        try:
            if ctx:
                dist_px = ctx.get('hand_face_dist_px') or ctx.get('hand_face_min_dist_px')
        except Exception:
            dist_px = None
        for (m, t) in (normal_events or []):
            nm = self._norm(m)
            ts = t or now_t
            if nm.startswith('hand near face'):
                # Only count if distance threshold is satisfied when provided
                if dist_px is None or float(dist_px) <= float(self.hand_face_near_px):
                    state['hand_near_face_events'].append(ts)
            if nm.startswith('gaze away'):
                state['mapped_gaze_events'].append(ts)
            if nm.startswith('head move'):
                state['mapped_head_moves'].append(ts)
            if nm.startswith('no face'):
                state['mapped_no_face'].append(ts)
        # prune windows
        state['hand_near_face_events'] = _prune_recent(state['hand_near_face_events'], now_t, self.window_short_s)
        state['mapped_gaze_events'] = _prune_recent(state['mapped_gaze_events'], now_t, self.window_short_s)
        state['mapped_head_moves'] = _prune_recent(state['mapped_head_moves'], now_t, self.window_head_s)
        state['mapped_no_face'] = _prune_recent(state['mapped_no_face'], now_t, self.window_no_face_s)

    def _map_event(self, msg: str, ctx: Dict[str, Any]) -> str:
        m = self._norm(msg)
        # Adaptive gaze thresholds based on lighting
        lf = 1.0
        try:
            lf = float((ctx or {}).get('lighting_factor', self.lighting_factor) or 1.0)
        except Exception:
            lf = 1.0
        eff_warn = float(self.gaze_warn_s)
        eff_crit = float(self.gaze_crit_s)
        if lf > 1.0:
            # Low light → slightly longer tolerance to avoid false positives
            eff_warn *= 1.1
            eff_crit *= 1.1
        if m.startswith('blink'):
            return '[INFO] Blink'
        if m.startswith('yawn'):
            return '[WARN] Yawn'
        if m.startswith('eye close'):
            cf = int((ctx or {}).get('closed_frames', 0))
            if cf >= self.eye_close_crit_frames:
                return '[CRIT] Microsleep'
            return '[WARN] Prolonged Eye Close'
        if m.startswith('gaze away'):
            dur = float((ctx or {}).get('gaze_dwell_s', 0.0))
            if dur >= eff_crit:
                return f"[CRIT] {msg}"
            if dur >= eff_warn:
                return f"[WARN] {msg}"
            return f"[INFO] {msg}"
        if m.startswith('no face'):
            return '[CRIT] No Face'
        if m.startswith('hand near face'):
            return '[WARN] Hand Near Face'
        if m.startswith('hand move'):
            return '[INFO] Hand Move'
        if m.startswith('head move'):
            return '[INFO] Head Move'
        return msg

    def _compute_drowsy_score(self, ctx: Dict[str, Any], state: Dict[str, Any], now_t: float) -> int:
        score = 0
        # Microsleeps from eye_close_events: list of (ts, frames) or deque
        try:
            eye_closes = list(state.get('eye_close_events', []))
        except Exception:
            eye_closes = []
        recent_msleep = 0
        for item in eye_closes:
            try:
                ts, fr = item
                if (now_t - float(ts)) <= 60.0 and int(fr) >= self.eye_close_crit_frames:
                    recent_msleep += 1
            except Exception:
                continue
        score += recent_msleep * 3
        # Low blink rate
        bpm = float(ctx.get('bpm', 0.0))
        if bpm > 0.0 and bpm < self.low_blink_bpm:
            score += 1
        # Yawns in 60s (coalesced to avoid double counting)
        try:
            yawns_raw = sorted([float(yt) for yt in (state.get('yawn_events', []) or [])])
        except Exception:
            yawns_raw = []
        coalesced: List[float] = []
        last_ts = -1e12
        for ts in yawns_raw:
            if ts - last_ts >= float(self.yawn_refractory_s):
                coalesced.append(ts)
                last_ts = ts
        y_recent = sum(1 for ts in coalesced if (now_t - float(ts)) <= 60.0)
        score += min(y_recent, 5)
        # Extra weight for yawns after long driving duration (>2h)
        try:
            dd = float(ctx.get('driving_duration_s', self.driving_duration_s) or self.driving_duration_s)
        except Exception:
            dd = self.driving_duration_s
        if dd > 7200.0 and y_recent > 0:
            score += 3
        # Current prolonged closure
        if int(ctx.get('closed_frames', 0)) >= (self.eye_close_crit_frames // 2):
            score += 2
        # Current gaze away
        if float(ctx.get('gaze_dwell_s', 0.0)) >= float(self.gaze_warn_s):
            score += 1
        # Circadian (time-of-day) factor amplifies drowsiness
        try:
            tod = float(ctx.get('time_of_day_factor', self.time_of_day_factor) or 1.0)
        except Exception:
            tod = 1.0
        if tod > 1.0:
            score = int(round(score * tod))
        return score

    def _compute_focus_score(self, ctx: Dict[str, Any], state: Dict[str, Any], now_t: float) -> int:
        score = 0
        bpm = float(ctx.get('bpm', 0.0))
        if self.focus_bpm_min <= bpm <= self.focus_bpm_max:
            score += 2
        if float(ctx.get('gaze_dwell_s', 0.0)) < 0.5:
            score += 2
        # few recent distractions
        if len(state.get('mapped_gaze_events', [])) == 0:
            score += 1
        if len(state.get('hand_near_face_events', [])) == 0:
            score += 1
        if len(_prune_recent(state.get('mapped_head_moves', []), now_t, 10.0)) <= 1:
            score += 1
        # no recent yawns (30s)
        try:
            yawns = list(state.get('yawn_events', []))
        except Exception:
            yawns = []
        if not any(((now_t - float(ts)) <= 30.0) for ts in yawns):
            score += 1
        # Hand stability: no hand-near events in 30s
        if len(_prune_recent(state.get('hand_near_face_events', []), now_t, 30.0)) == 0:
            score += 1
        return score

    def transform(self,
                  normal_events: List[Tuple[str, float]],
                  gray_events: List[Tuple[str, float]],
                  ctx: Dict[str, Any],
                  state: Dict[str, Any]) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
        now_t = float(ctx.get('now', time.time()))
        out_norm: List[Tuple[str, float]] = []
        out_gray: List[Tuple[str, float]] = []

        # Ensure state keys and update short-term histories from raw events
        self._ensure_histories(state)
        self._update_histories_from_frame(normal_events, gray_events, now_t, state, ctx)

        # 1) Map current frame events to standardized messages with severity
        for (m, t) in (normal_events or []):
            out_norm.append((self._map_event(str(m), ctx), t or now_t))
        for (m, t) in (gray_events or []):
            out_gray.append((self._map_event(str(m), ctx), t or now_t))

        # 2) Blink rate advisories (cooldowns)
        bpm = float(ctx.get('bpm', 0.0))
        last_low = float(state.get('last_low_blink_warn', 0.0) or 0.0)
        last_high = float(state.get('last_high_blink_warn', 0.0) or 0.0)
        if bpm > 0.0 and bpm < self.low_blink_bpm and (now_t - last_low) >= self.low_blink_cooldown_s:
            msg = '[WARN] Low Blink Rate (possible drowsiness)'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_low_blink_warn'] = now_t
        if bpm > self.high_blink_bpm and (now_t - last_high) >= self.high_blink_cooldown_s:
            msg = '[INFO] High Blink Rate (dry eyes?)'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_high_blink_warn'] = now_t

        # 3) YAWN LOGIC (refined): coalesced counts, adaptive thresholds, prioritized emission
        try:
            # Coalesce yawns to avoid double counting due to multi-frame detection
            yawns_raw = sorted([float(yt) for yt in (state.get('yawn_events', []) or [])])
        except Exception:
            yawns_raw = []
        coalesced: List[float] = []
        last_ts = -1e12
        for ts in yawns_raw:
            if ts - last_ts >= float(self.yawn_refractory_s):
                coalesced.append(ts)
                last_ts = ts
        # Adaptive yawn rate thresholds (more sensitive after long drives or at night)
        try:
            dd = float(ctx.get('driving_duration_s', self.driving_duration_s) or self.driving_duration_s)
        except Exception:
            dd = self.driving_duration_s
        try:
            tod = float(ctx.get('time_of_day_factor', self.time_of_day_factor) or 1.0)
        except Exception:
            tod = 1.0
        eff_warn_cnt = int(self.yawn_rate_warn_count)
        eff_crit_cnt = int(self.yawn_rate_crit_count)
        if dd > 7200.0 or tod > 1.15:
            eff_warn_cnt = max(1, eff_warn_cnt - 1)
            eff_crit_cnt = max(2, eff_crit_cnt - 1)

        # Windows
        recent_burst = [t for t in coalesced if (now_t - t) <= float(self.yawn_burst_window_s)]
        short_win = [t for t in coalesced if (now_t - t) <= float(self.yawn_freq_warn_window_s)]
        long_win = [t for t in coalesced if (now_t - t) <= float(self.yawn_rate_window_s)]

        # Cooldowns
        last_burst = float(state.get('last_yawn_burst_time', 0.0) or 0.0)
        last_freq = float(state.get('last_yawn_freq_msg', 0.0) or 0.0)
        last_rate = float(state.get('last_yawn_rate_msg', 0.0) or 0.0)

        # Emit only the highest-priority yawn message available
        emitted = False
        # 3c-crit) Excessive Yawning (rate critical)
        if not emitted and (now_t - last_rate) >= self.yawn_rate_cooldown_s and len(long_win) >= eff_crit_cnt:
            msg = '[CRIT] Excessive Yawning'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_yawn_rate_msg'] = now_t
            emitted = True
        # 3) Repeated Yawns (burst)
        if not emitted and (now_t - last_burst) >= 20.0 and len(recent_burst) >= int(self.yawn_burst_count):
            msg = '[CRIT] Repeated Yawns'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_yawn_burst_time'] = now_t
            emitted = True
        # 3c-warn) Elevated Yawning Rate (rate warn)
        if not emitted and (now_t - last_rate) >= self.yawn_rate_cooldown_s and len(long_win) >= eff_warn_cnt:
            msg = '[WARN] Elevated Yawning Rate'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_yawn_rate_msg'] = now_t
            emitted = True
        # 3b) Frequent Yawning (short window freq)
        if not emitted and (now_t - last_freq) >= self.yawn_freq_cooldown_s and len(short_win) >= int(self.yawn_freq_warn_count):
            msg = '[WARN] Frequent Yawning'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_yawn_freq_msg'] = now_t
            emitted = True

        # 4) Frequency-based distraction warnings
        gaze_recent = len(state.get('mapped_gaze_events', []))
        if gaze_recent >= self.gaze_away_warn_count and (now_t - float(state.get('last_distracted_msg', 0.0))) >= self.distracted_cooldown_s:
            msg = '[WARN] Frequent Gaze Away'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_distracted_msg'] = now_t
            state['mapped_gaze_events'].clear()

        head_moves = _prune_recent(state.get('mapped_head_moves', []), now_t, self.window_head_s)
        state['mapped_head_moves'] = head_moves
        if len(head_moves) >= self.head_move_warn_count and (now_t - float(state.get('last_distracted_msg', 0.0))) >= self.distracted_cooldown_s:
            msg = '[WARN] Frequent Head Movement'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_distracted_msg'] = now_t
            state['mapped_head_moves'].clear()

        hand_near = state.get('hand_near_face_events', [])
        if len(hand_near) >= self.hand_near_warn_count and (now_t - float(state.get('last_distracted_msg', 0.0))) >= self.distracted_cooldown_s:
            msg = '[WARN] Repeated Hand Near Face (Distraction)'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_distracted_msg'] = now_t
            state['hand_near_face_events'].clear()

        # 5) No-face escalation if recurring
        nf_recent = len(state.get('mapped_no_face', []))
        if nf_recent >= self.no_face_escalate_count:
            msg = '[CRIT] Driver Missing (No Face)'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['mapped_no_face'].clear()

        # 6) Composite drowsiness score → Tired / High Drowsiness Risk (adaptive cooldown)
        score = self._compute_drowsy_score(ctx, state, now_t)
        # Reduce drowsy cooldown by 20% after 2 hours driving
        try:
            dd = float(ctx.get('driving_duration_s', self.driving_duration_s) or self.driving_duration_s)
        except Exception:
            dd = self.driving_duration_s
        eff_drowsy_cd = float(self.drowsy_cooldown_s * (0.8 if dd > 7200.0 else 1.0))
        if (now_t - float(state.get('last_drowsy_msg', 0.0))) >= eff_drowsy_cd:
            if score >= self.drowsy_crit_score:
                out_norm.append(('[CRIT] High Drowsiness Risk', now_t))
                out_gray.append(('[CRIT] High Drowsiness Risk', now_t))
                state['last_drowsy_msg'] = now_t
            elif score >= self.drowsy_warn_score:
                out_norm.append(('[WARN] Tired (Drowsiness Risk)', now_t))
                out_gray.append(('[WARN] Tired (Drowsiness Risk)', now_t))
                state['last_drowsy_msg'] = now_t

        # 7) Positive feedback: Focused
        focus_score = self._compute_focus_score(ctx, state, now_t)
        if focus_score >= 6 and (now_t - float(state.get('last_focused_msg', 0.0))) >= self.focus_ok_cooldown_s:
            msg = '[OK] Focused'
            out_norm.append((msg, now_t))
            out_gray.append((msg, now_t))
            state['last_focused_msg'] = now_t

        return out_norm, out_gray

    def evaluate(self,
                 normal_events: List[Tuple[str, float]],
                 gray_events: List[Tuple[str, float]],
                 ctx: Dict[str, Any],
                 state: Dict[str, Any]) -> Dict[str, Any]:
        """Return simplified alerts with an overall alert level and driver condition.
        Output format:
          {
            'alerts': List[str],          # simplified, user-friendly messages
            'level': 'Low'|'Medium'|'High',
            'condition': 'Focused'|'Tired'|'Drowsy'|'Distracted'|'Unknown'
          }
        """
        # Input validation and defaults
        if ctx is None or not isinstance(ctx, dict):
            raise ValueError('ctx must be a non-empty dictionary')
        now_t = float(ctx.get('now', time.time()))
        self._ensure_histories(state)
        # Edge case: camera reset (frame resolution changed) → reset no-face accumulation
        try:
            fw, fh = ctx.get('frame_w'), ctx.get('frame_h')
            if fw and fh:
                res = (int(fw), int(fh))
                if state.get('last_resolution') and state['last_resolution'] != res:
                    state['mapped_no_face'] = []
                state['last_resolution'] = res
        except Exception:
            pass

        # First, reuse transform to get mapped messages with severities
        norm, gray = self.transform(normal_events, gray_events, ctx, state)
        merged = []
        for pair in (norm or []):
            if pair:
                merged.append(pair)
        for pair in (gray or []):
            if pair:
                merged.append(pair)

        def severity_of(msg: str) -> str:
            m = (msg or '').strip()
            if m.startswith('[CRIT]'):
                return 'High'
            if m.startswith('[WARN]'):
                return 'Medium'
            return 'Low'  # [INFO] or [OK] or plain

        def simplify(msg: str) -> str:
            m = (msg or '').replace('[CRIT]', '').replace('[WARN]', '').replace('[INFO]', '').replace('[OK]', '').strip()
            ml = m.lower()
            # Eyes / drowsiness
            if 'high drowsiness risk' in ml or 'microsleep' in ml:
                return 'Very Sleepy - Stop Driving!'
            if 'prolonged eye close' in ml or ('eye close' in ml and 'microsleep' not in ml):
                return 'Eyes Closed - Wake Up!'
            if 'tired' in ml or 'drowsiness risk' in ml:
                return 'Feeling Tired - Stay Alert'
            if 'excessive yawning' in ml:
                return 'Excessive Yawning - Take a Break'
            if 'repeated yawns' in ml or (ml.startswith('yawn') and 'yawn' in ml):
                return 'Yawning - Consider a Break'
            if 'elevated yawning rate' in ml or 'frequent yawning' in ml:
                return 'Frequent Yawns - Consider Rest'
            # Gaze / focus
            if 'gaze away' in ml or 'frequent gaze away' in ml:
                return 'Look Forward Now!'
            # Hands / head
            if 'hand near face' in ml:
                return 'Hands Off Face - Focus'
            if 'frequent head movement' in ml or ml.startswith('head move'):
                return 'Frequent Head Movement - Focus Ahead'
            if ml.startswith('hand move'):
                return 'Hand Movement Detected'
            # Presence
            if 'driver missing' in ml or 'no face' in ml:
                return 'Driver Not Detected'
            # Blink rate
            if 'low blink rate' in ml:
                return 'Low Blink Rate - Dry Eyes?'
            if 'high blink rate' in ml:
                return 'High Blink Rate - Blink Naturally'
            # Positive
            if 'focused' in ml:
                return 'Good Focus'
            # Default: keep cleaned text
            return m or 'Alert'

        # High-level suppression: if a High alert is recent, suppress Medium for a short window
        any_high = any(severity_of(m) == 'High' for (m, _t) in merged)
        if any_high:
            state['last_high_alert_time'] = now_t
        suppress_medium = False
        last_high = float(state.get('last_high_alert_time', 0.0) or 0.0)
        if (now_t - last_high) < float(self.high_suppresses_medium_s):
            suppress_medium = True

        # Build simplified alert list and compute overall level
        simple_alerts: List[str] = []
        highest = 'Low'
        for (m, _t) in merged:
            sv = severity_of(m)
            if sv == 'High':
                highest = 'High'
            elif sv == 'Medium' and highest != 'High':
                highest = 'Medium'
            # Suppress Medium alerts if a recent High alert occurred
            if sv == 'Medium' and suppress_medium:
                continue
            simp = simplify(m)
            if simp and simp not in simple_alerts:
                simple_alerts.append(simp)

        # Determine condition by priority
        condition = 'Unknown'
        texts = ' | '.join(simple_alerts).lower()
        if any(key in texts for key in ['very sleepy', 'eyes closed', 'drowsy', 'excessive yawning']):
            condition = 'Drowsy'
        elif any(key in texts for key in ['tired', 'frequent yawns', 'low blink rate']):
            condition = 'Tired'
        elif any(key in texts for key in ['look forward now', 'hands off face', 'frequent head movement', 'hand movement detected']):
            condition = 'Distracted'
        elif any(key in texts for key in ['good focus']):
            condition = 'Focused'

        # Fallback: never return Unknown; infer from focus/distraction if needed
        if condition == 'Unknown':
            try:
                focus_score = self._compute_focus_score(ctx, state, now_t)
            except Exception:
                focus_score = 0
            # If user appears steady and attentive
            if focus_score >= 5:
                condition = 'Focused'
            else:
                # Check recent distraction signals
                has_distractions = False
                try:
                    if len(state.get('mapped_gaze_events', []) or []) > 0:
                        has_distractions = True
                    if len(state.get('hand_near_face_events', []) or []) > 0:
                        has_distractions = True
                    if len(_prune_recent(state.get('mapped_head_moves', []) or [], now_t, 10.0)) > 1:
                        has_distractions = True
                except Exception:
                    has_distractions = False
                if has_distractions:
                    condition = 'Distracted'
                else:
                    # Light fatigue hint by blink rate
                    try:
                        bpm = float(ctx.get('bpm', 0.0) or 0.0)
                    except Exception:
                        bpm = 0.0
                    if bpm > 0.0 and bpm < self.low_blink_bpm:
                        condition = 'Tired'
                    else:
                        condition = 'Focused'

        return {
            'alerts': simple_alerts,
            'level': highest,
            'condition': condition
        }
