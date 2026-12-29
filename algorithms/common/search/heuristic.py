"""Obstacle-free circular-turn and tangent estimates used only to rank OPEN."""
import math


def tangent_legs(start, heading, goal, radius):
    """Yield (length, arrival course) for left/right arc followed by a tangent."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    for sign in (-1, 1):
        # Vector from the centre of the turning circle to the destination.
        x = dx + sign * radius * math.sin(heading)
        y = dy - sign * radius * math.cos(heading)
        distance = math.hypot(x, y)
        if distance < radius:
            continue
        course = math.atan2(y, x) + sign * math.asin(radius / distance)
        angle = (sign * (course - heading)) % math.tau
        if math.tau - angle < 1e-12:
            angle = 0.
        yield radius * angle + math.sqrt(max(0., distance**2 - radius**2)), course


def roundtrip_estimate(state, returning, target, home, radius):
    if returning:
        if math.dist(state[:2], home[:2]) <= 2.:
            return 0.
        return min(length for length, _ in tangent_legs(state, state[4], home, radius))
    return min(outbound + back
               for outbound, arrival_course in tangent_legs(state, state[4], target, radius)
               for back, _ in tangent_legs(target, arrival_course, home, radius))
