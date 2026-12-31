"""When the policy memory is cleared: at the start of a trip, never in the middle of one."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sru_nav_go2.trip_tracker import TripTracker  # noqa: E402


def stream(trip: TripTracker, goals, start: float) -> list:
    """Send goals at 5 Hz and return which of them started a trip."""
    return [trip.on_goal(g, start + 0.2 * i) for i, g in enumerate(goals)]


def test_moving_and_jumping_goal_is_one_trip():
    goals = [(0.1 * i, 0.0) for i in range(20)] + [(9.0, 5.0)] * 5
    assert stream(TripTracker(), goals, 0.0) == [True] + [False] * 24


def test_goal_after_silence_starts_a_trip_even_nearby():
    trip = TripTracker()
    stream(trip, [(3.01, -0.59)] * 10, 0.0)
    assert not trip.is_cancelled(3.0)
    assert trip.is_cancelled(4.0)
    assert stream(trip, [(3.21, 0.11)] * 3, 60.0) == [True, False, False]
    assert not trip.is_cancelled(61.0)


def test_only_a_different_goal_after_arrival_starts_a_trip():
    trip = TripTracker()
    stream(trip, [(2.0, 0.0)] * 5, 0.0)
    trip.on_arrived()
    assert stream(trip, [(2.0, 0.1), (2.0, 0.2), (2.0, 0.3), (2.0, 0.4)], 1.0) == [False, False, True, False]


def test_goal_sent_once_or_rarely_stays_valid():
    trip = TripTracker()
    assert trip.on_goal((5.0, 0.0), 0.0)
    assert not trip.is_cancelled(100.0)
    assert not trip.on_goal((5.0, 0.0), 5.0)
    assert not trip.on_goal((5.0, 0.0), 10.0)
    assert trip.on_goal((8.0, 0.0), 15.0)
