from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceProfile:
    id: str
    family: str
    has_depth: bool
    point_scale: float


PROFILES: dict[str, DeviceProfile] = {
    "phone-rgb": DeviceProfile(id="phone-rgb", family="phone", has_depth=False, point_scale=1.0),
    "phone-lidar": DeviceProfile(id="phone-lidar", family="phone", has_depth=True, point_scale=1.0),
    "camera-360": DeviceProfile(id="camera-360", family="dedicated", has_depth=False, point_scale=1.15),
    "camera-depth-rig": DeviceProfile(id="camera-depth-rig", family="dedicated", has_depth=True, point_scale=1.0),
}


def resolve_profile(profile_id: str | None) -> DeviceProfile:
    if not profile_id:
        return PROFILES["phone-rgb"]
    return PROFILES.get(profile_id, PROFILES["phone-rgb"])


def normalize_point(profile: DeviceProfile, point: tuple[float, float, float]) -> tuple[float, float, float]:
    return (point[0] * profile.point_scale, point[1] * profile.point_scale, point[2] * profile.point_scale)
