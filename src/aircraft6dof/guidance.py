"""Deterministic flight references and waypoint path guidance."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Waypoint:
    """Waypoint in local NED horizontal coordinates and positive-up altitude."""

    north_m: float
    east_m: float
    altitude_m: float
    airspeed_m_s: float = 55.0

    def __post_init__(self):
        values = (self.north_m, self.east_m, self.altitude_m, self.airspeed_m_s)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("waypoint values must be finite")
        if self.airspeed_m_s <= 0.0:
            raise ValueError("waypoint airspeed_m_s must be positive")


class FixedGuidance:
    """Constant altitude, airspeed and ground-course reference."""

    def __init__(self, altitude_m: float, airspeed_m_s: float, course_rad: float = 0.0):
        values = (altitude_m, airspeed_m_s, course_rad)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("fixed guidance values must be finite")
        if airspeed_m_s <= 0.0:
            raise ValueError("airspeed_m_s must be positive")
        self.altitude_m = float(altitude_m)
        self.airspeed_m_s = float(airspeed_m_s)
        self.course_rad = float(course_rad)

    def __call__(self, state, time_s: float) -> dict[str, float]:
        del state, time_s
        return {
            "altitude_m": self.altitude_m,
            "airspeed_m_s": self.airspeed_m_s,
            "course_rad": self.course_rad,
        }


class WaypointGuidance:
    """Pure-pursuit guidance over a piecewise-linear local-NED waypoint route.

    The first waypoint is the route anchor; guidance initially tracks the leg
    from waypoint 0 to waypoint 1. Altitude and airspeed are interpolated along
    the active leg. The active waypoint advances inside the acceptance radius
    or after the aircraft has passed it. Guidance is deterministic for a given
    state history and route.
    """

    def __init__(
        self,
        waypoints,
        *,
        acceptance_radius_m: float = 35.0,
        lookahead_distance_m: float = 220.0,
    ):
        self.waypoints = tuple(
            point if isinstance(point, Waypoint) else Waypoint(*point)
            for point in waypoints
        )
        if len(self.waypoints) < 2:
            raise ValueError("waypoint guidance requires at least two waypoints")
        if not np.isfinite(acceptance_radius_m) or acceptance_radius_m <= 0.0:
            raise ValueError("acceptance_radius_m must be positive and finite")
        if not np.isfinite(lookahead_distance_m) or lookahead_distance_m <= 0.0:
            raise ValueError("lookahead_distance_m must be positive and finite")
        self.acceptance_radius_m = float(acceptance_radius_m)
        self.lookahead_distance_m = float(lookahead_distance_m)
        self.waypoint_index = 1
        self.route_complete = False

    def reset(self) -> None:
        self.waypoint_index = 1
        self.route_complete = False

    def __call__(self, state, time_s: float) -> dict[str, float]:
        del time_s
        position = np.asarray(state.position_ned_m, dtype=float)
        north, east = float(position[0]), float(position[1])

        while not self.route_complete:
            start = self.waypoints[self.waypoint_index - 1]
            target = self.waypoints[self.waypoint_index]
            dn = target.north_m - start.north_m
            de = target.east_m - start.east_m
            length = float(np.hypot(dn, de))
            if length <= 1e-6:
                raise ValueError("consecutive waypoints must be horizontally distinct")
            unit_n, unit_e = dn / length, de / length
            rel_n, rel_e = north - start.north_m, east - start.east_m
            along = rel_n * unit_n + rel_e * unit_e
            remaining = length - along
            distance = float(np.hypot(target.north_m - north, target.east_m - east))
            passed = remaining <= 0.0
            if distance <= self.acceptance_radius_m or passed:
                if self.waypoint_index == len(self.waypoints) - 1:
                    self.route_complete = True
                    break
                self.waypoint_index += 1
                continue
            break

        start = self.waypoints[self.waypoint_index - 1]
        target = self.waypoints[self.waypoint_index]
        dn = target.north_m - start.north_m
        de = target.east_m - start.east_m
        length = float(np.hypot(dn, de))
        unit_n, unit_e = dn / length, de / length
        rel_n, rel_e = north - start.north_m, east - start.east_m
        along = rel_n * unit_n + rel_e * unit_e
        progress = float(np.clip(along / length, 0.0, 1.0))
        cross_track = float(unit_n * rel_e - unit_e * rel_n)
        lookahead_s = min(max(along, 0.0) + self.lookahead_distance_m, length)
        aim_n = start.north_m + lookahead_s * unit_n
        aim_e = start.east_m + lookahead_s * unit_e
        aim_dn, aim_de = aim_n - north, aim_e - east
        aim_distance = float(np.hypot(aim_dn, aim_de))
        if self.route_complete or aim_distance <= 1e-8:
            course = float(np.arctan2(unit_e, unit_n))
        else:
            course = float(np.arctan2(aim_de, aim_dn))
        if self.route_complete:
            progress = 1.0
        altitude = start.altitude_m + progress * (target.altitude_m - start.altitude_m)
        airspeed = start.airspeed_m_s + progress * (target.airspeed_m_s - start.airspeed_m_s)
        distance_to_waypoint = float(np.hypot(target.north_m - north, target.east_m - east))
        return {
            "altitude_m": float(altitude),
            "airspeed_m_s": float(airspeed),
            "course_rad": course,
            "waypoint_index": float(self.waypoint_index),
            "distance_to_waypoint_m": distance_to_waypoint,
            "cross_track_error_m": cross_track,
            "route_complete": float(self.route_complete),
            "target_north_m": float(target.north_m),
            "target_east_m": float(target.east_m),
        }
