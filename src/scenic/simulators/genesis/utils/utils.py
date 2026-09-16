import math

def euler_zyx_to_quat(yaw: float, pitch: float, roll: float) -> tuple[float, float, float, float]:
    """Convert ZYX (yaw, pitch, roll) Euler angles (radians) to quaternion (w, x, y, z).

    Angles are applied in Z (yaw), then Y (pitch), then X (roll).
    """
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y, z)


