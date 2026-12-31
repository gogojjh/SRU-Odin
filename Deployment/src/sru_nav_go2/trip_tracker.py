"""Decide when a goal starts a new trip, i.e. when the policy memory (LSTM state) must be cleared.

Training starts every episode with an empty memory, so each trip must do the same. Within one trip the
memory is kept however far the goal moves: exploration keeps updating its goal while walking.
"""

import math
from typing import Optional, Tuple

STREAM_GAP_S = 1.0  # goals closer in time than this form a stream (normal senders repeat at 5 Hz)
SILENCE_S = 2.0  # a stream silent for longer than this has ended
SAME_GOAL_M = 0.25  # goals closer than this are the same place

Point = Tuple[float, float]


class TripTracker:
    """Follow the goal messages of one robot. Times are monotonic seconds."""

    def __init__(self) -> None:
        self._last_goal: Optional[Point] = None
        self._last_time = -math.inf
        self._streaming = False
        self._ended_at_goal: Optional[Point] = None  # set on arrival, until a different goal comes

    def on_goal(self, goal: Point, now: float) -> bool:
        """Register a goal message; return True when it starts a new trip."""
        gap = now - self._last_time
        if self._last_goal is None:
            new_trip = True
        elif gap > SILENCE_S:
            # A sender that repeats rarely may resend the same goal in the middle of a trip.
            new_trip = self._streaming or math.dist(goal, self._last_goal) > SAME_GOAL_M
        else:
            new_trip = (self._ended_at_goal is not None
                        and math.dist(goal, self._ended_at_goal) > SAME_GOAL_M)
        if new_trip:
            self._streaming = False
            self._ended_at_goal = None
        self._streaming = self._streaming or gap < STREAM_GAP_S
        self._last_goal, self._last_time = goal, now
        return new_trip

    def on_arrived(self) -> None:
        """The robot reached the last goal: the next different goal is a new trip."""
        self._ended_at_goal = self._last_goal

    def is_cancelled(self, now: float) -> bool:
        """True when a goal stream has stopped. A goal that was sent once stays valid."""
        return self._streaming and now - self._last_time > SILENCE_S
