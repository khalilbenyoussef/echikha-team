"""Survey planning and price estimate. Pure functions, no I/O."""
import math

M_PER_DEG = 111_320.0
MAX_SIDE_M = 3000.0       # bounds the length of the survey track


def _check_polygon(polygon):
    if not isinstance(polygon, list) or not 3 <= len(polygon) <= 40:
        raise ValueError("Draw an area with 3 to 40 points.")
    out = []
    for p in polygon:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)):
            raise ValueError("The area has an invalid point.")
        if not (-80 <= p[0] <= 80 and -180 <= p[1] <= 180):
            raise ValueError("A point is outside the map.")
        out.append([float(p[0]), float(p[1])])
    return out


def _scale(lat0):
    return M_PER_DEG, M_PER_DEG * math.cos(math.radians(lat0))


def length(path):
    """Length in metres of a list of [lat, lon]."""
    total = 0.0
    for a, b in zip(path, path[1:]):
        ky, kx = _scale(a[0])
        total += math.hypot((b[1] - a[1]) * kx, (b[0] - a[0]) * ky)
    return total


def position(path, fraction):
    """The [lat, lon] at a fraction (0..1) of the way along a path."""
    if fraction <= 0:
        return path[0]
    if fraction >= 1:
        return path[-1]
    target, done = fraction * length(path), 0.0
    for a, b in zip(path, path[1:]):
        step = length([a, b])
        if done + step >= target and step > 0:
            t = (target - done) / step
            return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        done += step
    return path[-1]


def _split(path, parts):
    """Cut a path into pieces of equal length."""
    total = length(path)
    pieces, current, done, k = [], [path[0]], 0.0, 1
    for a, b in zip(path, path[1:]):
        step = length([a, b])
        while k < parts and step > 0 and done + step >= total * k / parts:
            t = (total * k / parts - done) / step
            cut = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
            pieces.append(current + [cut])
            current, k = [cut], k + 1
        current.append(b)
        done += step
    pieces.append(current)
    return pieces


def lawnmower(xy, swath):
    """Back-and-forth track covering a polygon given in metres."""
    ys = [p[1] for p in xy]
    y, track, forward = min(ys) + swath / 2, [], True
    while y < max(ys):
        xs = sorted(x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    for (x1, y1), (x2, y2) in zip(xy, xy[1:] + xy[:1]) if (y1 <= y) != (y2 <= y))
        segments = [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)]
        for a, b in (segments if forward else segments[::-1]):
            track += [(a, y), (b, y)] if forward else [(b, y), (a, y)]
        forward = not forward
        y += swath
    return track


def quote(polygon, drones, depth_m, cfg):
    polygon = _check_polygon(polygon)
    if not isinstance(drones, int) or isinstance(drones, bool) or not 1 <= drones <= cfg["max_drones"]:
        raise ValueError(f"Choose between 1 and {cfg['max_drones']} drones.")
    if not 0 < depth_m <= cfg["max_depth_m"]:
        raise ValueError(f"Water depth here is about {depth_m:.0f} m; our drones are limited to {cfg['max_depth_m']} m.")
    lat0 = sum(p[0] for p in polygon) / len(polygon)
    lon0 = sum(p[1] for p in polygon) / len(polygon)
    ky, kx = _scale(lat0)
    xy = [((lon - lon0) * kx, (lat - lat0) * ky) for lat, lon in polygon]
    if any(max(v[i] for v in xy) - min(v[i] for v in xy) > MAX_SIDE_M for i in (0, 1)):
        raise ValueError(f"The area is too long: each side must stay under {MAX_SIDE_M / 1000:.0f} km.")
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(xy, xy[1:] + xy[:1]))) / 2
    if area > cfg["max_area_ha"] * 10_000:
        raise ValueError(f"The area is {area / 10_000:.1f} ha; the limit per mission is {cfg['max_area_ha']} ha.")
    track = lawnmower(xy, cfg["swath_m"])
    if area < 50 or len(track) < 2:
        raise ValueError("The area is too small to survey.")
    path = [[lat0 + y / ky, lon0 + x / kx] for x, y in track]
    paths = _split(path, drones)
    track_m = length(path)
    dive_h = track_m / drones / cfg["speed_ms"] / 3600
    dives = max(1, math.ceil(dive_h / cfg["endurance_h"]))
    mission_h = dive_h + (dives - 1) * cfg["swap_h"] + cfg["transit_h"]
    p, run = cfg["price"], cfg["running"]
    depth_factor = 1 + max(0.0, depth_m - p["depth_free_m"]) * p["depth_per_m"]
    work = p["per_drone"] * drones + p["per_drone_hour"] * dive_h * drones
    price = round((p["mobilisation"] + work * depth_factor) * (1 + p["margin"]))
    running = round(run["per_mission"] + run["per_drone_hour"] * dive_h * drones)
    return {"area_ha": round(area / 10_000, 3), "track_m": track_m, "drones": drones, "depth_m": round(depth_m, 1),
            "dive_hours": round(dive_h, 2), "dives_per_drone": dives, "mission_hours": round(mission_h, 2),
            "price": price, "running_cost": running, "profit": price - running, "currency": cfg["currency"], "paths": paths}
