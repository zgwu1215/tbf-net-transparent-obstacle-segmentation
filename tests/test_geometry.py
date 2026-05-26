import numpy as np

from transparent_obstacle_perception.geometry import fit_cylinder_least_squares, fit_plane_least_squares


def test_fit_plane_and_cylinder() -> None:
    rng = np.random.default_rng(0)

    plane_points = rng.uniform(-1.0, 1.0, size=(256, 2))
    z = 1.5 + 0.01 * rng.normal(size=(256, 1))
    plane_cloud = np.concatenate([plane_points, z], axis=1)
    normal, d = fit_plane_least_squares(plane_cloud)
    assert abs(abs(normal[2]) - 1.0) < 0.02
    assert abs(abs(d) - 1.5) < 0.05

    theta = rng.uniform(0.0, 2.0 * np.pi, size=512)
    y = rng.uniform(-1.0, 1.0, size=512)
    x = 0.5 * np.cos(theta)
    z = 0.5 * np.sin(theta)
    cyl_cloud = np.stack([x, y, z], axis=1) + 0.01 * rng.normal(size=(512, 3))
    axis_point, axis_direction, radius, axis_range = fit_cylinder_least_squares(cyl_cloud)
    assert 0.42 < radius < 0.58
    assert abs(abs(axis_direction[1]) - 1.0) < 0.1
    assert axis_range[1] > axis_range[0]
