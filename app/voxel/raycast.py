from __future__ import annotations

from math import sqrt

from ..scan_models import CameraIntrinsics, CameraPose


def normalize(vec: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2) or 1.0
    return (vec[0] / norm, vec[1] / norm, vec[2] / norm)


def quat_rotate(vec: tuple[float, float, float], q: list[float]) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = vec
    tx = 2 * (qy * vz - qz * vy)
    ty = 2 * (qz * vx - qx * vz)
    tz = 2 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return (rx, ry, rz)


def pixel_to_world_ray(
    u: float,
    v: float,
    pose: CameraPose,
    intrinsics: CameraIntrinsics,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    x = (u - intrinsics.cx) / intrinsics.fx
    y = (v - intrinsics.cy) / intrinsics.fy
    cam_dir = normalize((x, y, 1.0))
    world_dir = normalize(quat_rotate(cam_dir, pose.rotation))
    origin = (pose.position[0], pose.position[1], pose.position[2])
    return origin, world_dir


def traverse_ray(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    distance: float,
    step_size: float,
) -> list[tuple[float, float, float]]:
    samples: list[tuple[float, float, float]] = []
    steps = max(1, int(distance / max(step_size, 1e-3)))
    for i in range(1, steps):
        t = i * step_size
        if t >= distance:
            break
        samples.append(
            (
                origin[0] + direction[0] * t,
                origin[1] + direction[1] * t,
                origin[2] + direction[2] * t,
            )
        )
    return samples
