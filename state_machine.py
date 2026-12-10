"""
Layer-2 State Machine for Nursing Home Hallways & Gardens.
Filters false alarms (bending/squatting) and detects both:
  1. Dynamic Falls (Slip / Trip / Pushed / Wheelchair) -> FALL_ALERT / FALL_RECOVERED
  2. Slow Slump / Fainting on Ground (Low motion + Lying) -> SLOW_SLUMP_ALERT
"""
from __future__ import annotations

from dataclasses import dataclass

from config import (
    ASPECT_RATIO_LYING,
    FALL_CONFIRM_FRAMES,
    FALL_PROB_THRESH,
    HORIZONTAL_ANGLE_THRESH,
    POST_FALL_WAIT_SEC,
    SLOW_SLUMP_SEC,
    STILL_MOTION_THRESH,
    UPRIGHT_ANGLE_THRESH,
)


@dataclass
class PersonState:
    status: str = "NORMAL"  # NORMAL | POTENTIAL_FALL | FALL_ALERT | FALL_RECOVERED | SLOW_SLUMP_ALERT
    high_prob_streak: int = 0
    post_fall_sec: float = 0.0
    ground_still_sec: float = 0.0
    recovered_cooldown_sec: float = 0.0
    last_prob: float = 0.0


class FallStateMachine:
    """Tracks per-person state across frames using track_id."""

    def __init__(
        self,
        fps: float = 30.0,
        prob_thresh: float = FALL_PROB_THRESH,
        confirm_frames: int = FALL_CONFIRM_FRAMES,
        post_fall_wait_sec: float = POST_FALL_WAIT_SEC,
        slow_slump_sec: float = SLOW_SLUMP_SEC,
    ):
        self.dt = 1.0 / max(float(fps), 1.0)
        self.prob_thresh = prob_thresh
        self.confirm_frames = confirm_frames
        self.post_fall_wait_sec = post_fall_wait_sec
        self.slow_slump_sec = slow_slump_sec
        self.states: dict[int, PersonState] = {}

    def _is_lying_or_low(self, torso_angle: float, aspect_ratio: float, d_head_hip: float) -> bool:
        return (
            torso_angle >= HORIZONTAL_ANGLE_THRESH
            or aspect_ratio >= ASPECT_RATIO_LYING
            or d_head_hip <= 0.25
        )

    def _is_upright(self, torso_angle: float, aspect_ratio: float) -> bool:
        return torso_angle <= UPRIGHT_ANGLE_THRESH and aspect_ratio < 0.85

    def update(
        self,
        track_id: int,
        fall_prob: float,
        torso_angle: float,
        aspect_ratio: float,
        motion_energy: float,
        d_head_hip: float,
    ) -> PersonState:
        st = self.states.setdefault(track_id, PersonState())
        st.last_prob = float(fall_prob)

        lying = self._is_lying_or_low(torso_angle, aspect_ratio, d_head_hip)
        upright = self._is_upright(torso_angle, aspect_ratio)
        is_still = motion_energy < STILL_MOTION_THRESH

        # Track consecutive high-probability Fall predictions
        if fall_prob >= self.prob_thresh:
            st.high_prob_streak += 1
        else:
            st.high_prob_streak = max(0, st.high_prob_streak - 1)

        # Track ground immobility duration (for Slow Slump / Fainting)
        if lying and is_still:
            st.ground_still_sec += self.dt
        elif upright:
            st.ground_still_sec = 0.0
        else:
            st.ground_still_sec = max(0.0, st.ground_still_sec - 0.5 * self.dt)

        # === State Transitions ===
        if st.status == "NORMAL":
            if st.high_prob_streak >= self.confirm_frames:
                st.status = "POTENTIAL_FALL"
                st.post_fall_sec = 0.0
            elif st.ground_still_sec >= self.slow_slump_sec:
                st.status = "SLOW_SLUMP_ALERT"

        elif st.status == "POTENTIAL_FALL":
            st.post_fall_sec += self.dt
            if upright and st.post_fall_sec >= 0.4:
                # Quickly stood back up -> either bending/squatting or quick recovery
                if st.high_prob_streak == 0 and st.post_fall_sec < 1.2:
                    st.status = "NORMAL"
                else:
                    st.status = "FALL_RECOVERED"
                    st.recovered_cooldown_sec = 2.0
                st.post_fall_sec = 0.0
            elif lying and st.post_fall_sec >= self.post_fall_wait_sec:
                st.status = "FALL_ALERT"
            elif st.post_fall_sec >= self.post_fall_wait_sec + 1.5:
                # Timeout without lying down -> filter out false positive
                st.status = "NORMAL"
                st.post_fall_sec = 0.0

        elif st.status in ("FALL_ALERT", "SLOW_SLUMP_ALERT"):
            # Stay in ALERT until person clearly gets back upright
            if upright and not lying:
                st.status = "FALL_RECOVERED"
                st.recovered_cooldown_sec = 3.0
                st.ground_still_sec = 0.0
                st.post_fall_sec = 0.0

        elif st.status == "FALL_RECOVERED":
            st.recovered_cooldown_sec -= self.dt
            if st.high_prob_streak >= self.confirm_frames:
                st.status = "POTENTIAL_FALL"
                st.post_fall_sec = 0.0
            elif st.recovered_cooldown_sec <= 0.0:
                st.status = "NORMAL"

        return st

    def update_missing(self, active_ids: set[int]) -> list[tuple[int, PersonState]]:
        """
        Tick tracks that temporarily disappeared (e.g., person fell flat on the floor
        or behind a bush/walker so pose detector briefly lost them).
        If already in POTENTIAL_FALL, continue counting and escalate to FALL_ALERT.
        """
        escalated: list[tuple[int, PersonState]] = []
        for tid, st in self.states.items():
            if tid in active_ids:
                continue
            if st.status == "POTENTIAL_FALL":
                st.post_fall_sec += self.dt
                if st.post_fall_sec >= self.post_fall_wait_sec:
                    st.status = "FALL_ALERT"
                    escalated.append((tid, st))
        return escalated

    def cleanup_inactive(self, active_ids: set[int]) -> None:
        stale = [
            tid
            for tid, st in self.states.items()
            if tid not in active_ids and st.status not in ("POTENTIAL_FALL", "FALL_ALERT", "SLOW_SLUMP_ALERT")
        ]
        for tid in stale:
            del self.states[tid]
