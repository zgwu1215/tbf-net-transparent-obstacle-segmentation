from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Tuple

import cv2
import numpy as np


GeometryType = Literal["plane", "cylinder"]


@dataclass
class Calibration:
    intrinsic: np.ndarray
    lidar_to_camera: np.ndarray

    def __post_init__(self) -> None:
        self.intrinsic = np.asarray(self.intrinsic, dtype=np.float64)
        self.lidar_to_camera = np.asarray(self.lidar_to_camera, dtype=np.float64)
        if self.intrinsic.shape != (3, 3):
            raise ValueError("intrinsic must be 3x3")
        if self.lidar_to_camera.shape != (4, 4):
            raise ValueError("lidar_to_camera must be 4x4")

    @property
    def camera_to_lidar(self) -> np.ndarray:
        return np.linalg.inv(self.lidar_to_camera)


@dataclass
class PlaneModel:
    normal: np.ndarray
    d: float
    inlier_ratio: float
    residual: float


@dataclass
class CylinderModel:
    axis_point: np.ndarray
    axis_direction: np.ndarray
    radius: float
    axis_range: Tuple[float, float]
    inlier_ratio: float
    residual: float


@dataclass
class ReconstructionResult:
    geometry_type: Optional[GeometryType]
    mask_pixels: np.ndarray
    context_points: np.ndarray
    virtual_points: np.ndarray
    augmented_points: np.ndarray
    model: Optional[object]
    debug_info: dict[str, Any] = field(default_factory=dict)


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v)
    return v / max(norm, 1e-12)


def _orthonormal_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    axis = _normalize(axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, axis)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    b1 = _normalize(np.cross(axis, ref))
    b2 = _normalize(np.cross(axis, b1))
    return b1, b2


def project_points(points_lidar: np.ndarray, calibration: Calibration) -> Tuple[np.ndarray, np.ndarray]:
    points_lidar = np.asarray(points_lidar, dtype=np.float64)
    hom = np.concatenate([points_lidar, np.ones((points_lidar.shape[0], 1), dtype=np.float64)], axis=1)
    points_cam = (calibration.lidar_to_camera @ hom.T).T[:, :3]
    z = points_cam[:, 2]
    valid = z > 1e-6
    uv = np.full((points_lidar.shape[0], 2), -1.0, dtype=np.float64)
    if valid.any():
        proj = (calibration.intrinsic @ points_cam[valid].T).T
        uv[valid, 0] = proj[:, 0] / proj[:, 2]
        uv[valid, 1] = proj[:, 1] / proj[:, 2]
    return uv, valid


def extract_mask_band(mask: np.ndarray, dilation: int = 8) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    kernel = np.ones((dilation, dilation), dtype=np.uint8)
    dilated = cv2.dilate(mask, kernel, iterations=1)
    eroded = cv2.erode(mask, kernel, iterations=1)
    band = np.logical_or(dilated > 0, mask > 0) & np.logical_not(eroded > 0)
    return band.astype(np.uint8)


def select_context_points(points: np.ndarray, mask: np.ndarray, calibration: Calibration, dilation: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    uv, valid = project_points(points, calibration)
    band = extract_mask_band(mask, dilation=dilation)
    h, w = band.shape[:2]
    x = np.round(uv[:, 0]).astype(np.int32)
    y = np.round(uv[:, 1]).astype(np.int32)
    in_image = valid & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    picked = np.zeros(points.shape[0], dtype=bool)
    picked[in_image] = band[y[in_image], x[in_image]] > 0
    return points[picked], np.where(picked)[0]


def fit_plane_least_squares(points: np.ndarray) -> Tuple[np.ndarray, float]:
    centroid = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
    normal = _normalize(vh[-1])
    d = -float(np.dot(normal, centroid))
    return normal, d


def plane_residual(points: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    return np.abs(points @ normal + d)


def _clip_float(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def _adaptive_refine_threshold(base_threshold: float, residual: np.ndarray) -> float:
    residual = np.asarray(residual, dtype=np.float64)
    residual = residual[np.isfinite(residual)]
    if residual.size == 0:
        return base_threshold
    med = float(np.median(residual))
    q75 = float(np.quantile(residual, 0.75))
    return _clip_float(max(base_threshold * 0.6, med * 2.5, q75 * 1.5), base_threshold * 0.6, base_threshold)


def _build_stage_debug(
    *,
    geometry_type: GeometryType,
    coarse_threshold: float,
    refined_threshold: float,
    coarse_inlier_ratio: float,
    refined_inlier_ratio: float,
    coarse_residual: float,
    refined_residual: float,
    coarse_candidate_count: int,
    refined_candidate_count: int,
) -> dict[str, Any]:
    return {
        "geometry_type": geometry_type,
        "coarse_threshold": float(coarse_threshold),
        "refined_threshold": float(refined_threshold),
        "coarse_inlier_ratio": float(coarse_inlier_ratio),
        "refined_inlier_ratio": float(refined_inlier_ratio),
        "coarse_residual": float(coarse_residual),
        "refined_residual": float(refined_residual),
        "coarse_candidate_count": int(coarse_candidate_count),
        "refined_candidate_count": int(refined_candidate_count),
    }


def _score_model_from_residual(residual: np.ndarray, threshold: float) -> tuple[float, np.ndarray, float]:
    residual = np.asarray(residual, dtype=np.float64)
    inliers = residual < threshold
    if inliers.any():
        mean_residual = float(np.mean(residual[inliers]))
    else:
        mean_residual = float("inf")
    normalized = mean_residual / max(threshold, 1e-8)
    score = float(inliers.mean() - 0.25 * normalized)
    return score, inliers, mean_residual


def ransac_plane(points: np.ndarray, iterations: int = 120, threshold: float = 0.05) -> Optional[Tuple[PlaneModel, np.ndarray]]:
    if points.shape[0] < 3:
        return None

    best_inliers = None
    best_score = -1.0
    rng = np.random.default_rng(42)
    for _ in range(iterations):
        sample = points[rng.choice(points.shape[0], size=3, replace=False)]
        normal, d = fit_plane_least_squares(sample)
        residual = plane_residual(points, normal, d)
        inliers = residual < threshold
        score = inliers.mean()
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 3:
        return None

    normal, d = fit_plane_least_squares(points[best_inliers])
    residual = plane_residual(points[best_inliers], normal, d).mean()
    model = PlaneModel(normal=normal, d=float(d), inlier_ratio=float(best_inliers.mean()), residual=float(residual))
    return model, best_inliers


def two_stage_ransac_plane(
    points: np.ndarray,
    base_threshold: float = 0.05,
    stage1_iterations: int = 180,
    stage2_iterations: int = 120,
) -> Optional[Tuple[PlaneModel, np.ndarray, dict[str, Any]]]:
    coarse_threshold = base_threshold * 1.6
    coarse_result = ransac_plane(points, iterations=stage1_iterations, threshold=coarse_threshold)
    if coarse_result is None:
        return None

    coarse_model, coarse_inliers = coarse_result
    coarse_residual_full = plane_residual(points, coarse_model.normal, coarse_model.d)
    refined_threshold = _adaptive_refine_threshold(base_threshold, coarse_residual_full[coarse_inliers])
    refined_candidate_mask = coarse_residual_full < max(refined_threshold * 2.5, coarse_threshold * 0.9)
    refined_points = points[refined_candidate_mask]
    if refined_points.shape[0] < 3:
        refined_points = points[coarse_inliers]

    refined_result = ransac_plane(refined_points, iterations=stage2_iterations, threshold=refined_threshold)
    if refined_result is None:
        refined_model = coarse_model
    else:
        refined_model = refined_result[0]

    coarse_eval_residual = plane_residual(points, coarse_model.normal, coarse_model.d)
    coarse_score, _, _ = _score_model_from_residual(coarse_eval_residual, base_threshold)
    refined_eval_residual = plane_residual(points, refined_model.normal, refined_model.d)
    refined_score, _, _ = _score_model_from_residual(refined_eval_residual, base_threshold)
    selected_model = refined_model if refined_score >= coarse_score else coarse_model
    selected_threshold = refined_threshold if selected_model is refined_model else base_threshold

    full_residual = plane_residual(points, selected_model.normal, selected_model.d)
    full_inliers = full_residual < selected_threshold
    if full_inliers.sum() >= 3:
        normal, d = fit_plane_least_squares(points[full_inliers])
        final_residual = plane_residual(points[full_inliers], normal, d).mean()
        final_model = PlaneModel(
            normal=normal,
            d=float(d),
            inlier_ratio=float(full_inliers.mean()),
            residual=float(final_residual),
        )
    else:
        final_model = selected_model
        full_inliers = full_residual < max(selected_threshold, coarse_threshold)

    debug = _build_stage_debug(
        geometry_type="plane",
        coarse_threshold=coarse_threshold,
        refined_threshold=refined_threshold,
        coarse_inlier_ratio=coarse_model.inlier_ratio,
        refined_inlier_ratio=final_model.inlier_ratio,
        coarse_residual=coarse_model.residual,
        refined_residual=final_model.residual,
        coarse_candidate_count=int(points.shape[0]),
        refined_candidate_count=int(refined_points.shape[0]),
    )
    return final_model, full_inliers, debug


def fit_cylinder_least_squares(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, Tuple[float, float]]:
    centroid = points.mean(axis=0)
    cov = np.cov((points - centroid).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = _normalize(eigvecs[:, np.argmax(eigvals)])
    b1, b2 = _orthonormal_basis(axis)

    rel = points - centroid
    u = rel @ b1
    v = rel @ b2
    a = np.stack([2 * u, 2 * v, np.ones_like(u)], axis=1)
    b = u ** 2 + v ** 2
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cu, cv, c0 = sol
    radius = float(np.sqrt(max(c0 + cu ** 2 + cv ** 2, 1e-8)))
    axis_point = centroid + cu * b1 + cv * b2
    axial = (points - axis_point) @ axis
    return axis_point, axis, radius, (float(axial.min()), float(axial.max()))


def cylinder_residual(points: np.ndarray, axis_point: np.ndarray, axis_direction: np.ndarray, radius: float) -> np.ndarray:
    axis_direction = _normalize(axis_direction)
    rel = points - axis_point
    axial = np.outer(rel @ axis_direction, axis_direction)
    radial = rel - axial
    radial_norm = np.linalg.norm(radial, axis=1)
    return np.abs(radial_norm - radius)


def ransac_cylinder(points: np.ndarray, iterations: int = 120, threshold: float = 0.06) -> Optional[Tuple[CylinderModel, np.ndarray]]:
    if points.shape[0] < 6:
        return None

    best_inliers = None
    best_score = -1.0
    rng = np.random.default_rng(123)
    for _ in range(iterations):
        sample = points[rng.choice(points.shape[0], size=6, replace=False)]
        try:
            axis_point, axis_direction, radius, axis_range = fit_cylinder_least_squares(sample)
        except np.linalg.LinAlgError:
            continue
        residual = cylinder_residual(points, axis_point, axis_direction, radius)
        inliers = residual < threshold
        score = inliers.mean()
        if score > best_score:
            best_score = score
            best_inliers = inliers

    if best_inliers is None or best_inliers.sum() < 6:
        return None

    axis_point, axis_direction, radius, axis_range = fit_cylinder_least_squares(points[best_inliers])
    residual = cylinder_residual(points[best_inliers], axis_point, axis_direction, radius).mean()
    model = CylinderModel(
        axis_point=axis_point,
        axis_direction=axis_direction,
        radius=float(radius),
        axis_range=axis_range,
        inlier_ratio=float(best_inliers.mean()),
        residual=float(residual),
    )
    return model, best_inliers


def two_stage_ransac_cylinder(
    points: np.ndarray,
    base_threshold: float = 0.06,
    stage1_iterations: int = 200,
    stage2_iterations: int = 140,
) -> Optional[Tuple[CylinderModel, np.ndarray, dict[str, Any]]]:
    coarse_threshold = base_threshold * 1.5
    coarse_result = ransac_cylinder(points, iterations=stage1_iterations, threshold=coarse_threshold)
    if coarse_result is None:
        return None

    coarse_model, coarse_inliers = coarse_result
    coarse_residual_full = cylinder_residual(points, coarse_model.axis_point, coarse_model.axis_direction, coarse_model.radius)
    refined_threshold = _adaptive_refine_threshold(base_threshold, coarse_residual_full[coarse_inliers])
    refined_candidate_mask = coarse_residual_full < max(refined_threshold * 2.5, coarse_threshold * 0.9)
    refined_points = points[refined_candidate_mask]
    if refined_points.shape[0] < 6:
        refined_points = points[coarse_inliers]

    refined_result = ransac_cylinder(refined_points, iterations=stage2_iterations, threshold=refined_threshold)
    if refined_result is None:
        refined_model = coarse_model
    else:
        refined_model = refined_result[0]

    coarse_eval_residual = cylinder_residual(points, coarse_model.axis_point, coarse_model.axis_direction, coarse_model.radius)
    coarse_score, _, _ = _score_model_from_residual(coarse_eval_residual, base_threshold)
    refined_eval_residual = cylinder_residual(points, refined_model.axis_point, refined_model.axis_direction, refined_model.radius)
    refined_score, _, _ = _score_model_from_residual(refined_eval_residual, base_threshold)
    selected_model = refined_model if refined_score >= coarse_score else coarse_model
    selected_threshold = refined_threshold if selected_model is refined_model else base_threshold

    full_residual = cylinder_residual(points, selected_model.axis_point, selected_model.axis_direction, selected_model.radius)
    full_inliers = full_residual < selected_threshold
    if full_inliers.sum() >= 6:
        axis_point, axis_direction, radius, axis_range = fit_cylinder_least_squares(points[full_inliers])
        final_residual = cylinder_residual(points[full_inliers], axis_point, axis_direction, radius).mean()
        final_model = CylinderModel(
            axis_point=axis_point,
            axis_direction=axis_direction,
            radius=float(radius),
            axis_range=axis_range,
            inlier_ratio=float(full_inliers.mean()),
            residual=float(final_residual),
        )
    else:
        final_model = selected_model
        full_inliers = full_residual < max(selected_threshold, coarse_threshold)

    debug = _build_stage_debug(
        geometry_type="cylinder",
        coarse_threshold=coarse_threshold,
        refined_threshold=refined_threshold,
        coarse_inlier_ratio=coarse_model.inlier_ratio,
        refined_inlier_ratio=final_model.inlier_ratio,
        coarse_residual=coarse_model.residual,
        refined_residual=final_model.residual,
        coarse_candidate_count=int(points.shape[0]),
        refined_candidate_count=int(refined_points.shape[0]),
    )
    return final_model, full_inliers, debug


def choose_geometry_model(
    points: np.ndarray,
    geometry_mode: str = "auto",
) -> Tuple[Optional[GeometryType], Optional[object], Optional[np.ndarray], dict[str, Any]]:
    geometry_mode = geometry_mode.lower()
    if geometry_mode not in {"auto", "plane", "cylinder"}:
        raise ValueError("geometry_mode must be one of: auto, plane, cylinder")

    plane = two_stage_ransac_plane(points) if geometry_mode in {"auto", "plane"} else None
    cylinder = two_stage_ransac_cylinder(points) if geometry_mode in {"auto", "cylinder"} else None

    candidates = []
    if plane is not None:
        candidates.append(("plane", plane[0], plane[1], plane[2]))
    if cylinder is not None:
        candidates.append(("cylinder", cylinder[0], cylinder[1], cylinder[2]))
    if not candidates:
        return None, None, None, {}

    candidates.sort(key=lambda item: (item[1].inlier_ratio, -item[1].residual), reverse=True)
    geometry_type, model, inliers, debug = candidates[0]
    return geometry_type, model, inliers, debug


def mask_to_sample_pixels(mask: np.ndarray, stride: int = 8) -> np.ndarray:
    if stride <= 1:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        return np.stack([xs, ys], axis=1).astype(np.float64)

    sampled_mask = mask[::stride, ::stride]
    ys, xs = np.where(sampled_mask > 0)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    sampled = np.stack([xs * stride, ys * stride], axis=1).astype(np.float64)
    return sampled


def refine_fill_mask(mask: np.ndarray) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    kernel_close = np.ones((5, 5), dtype=np.uint8)
    kernel_open = np.ones((3, 3), dtype=np.uint8)
    refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel_open, iterations=1)
    return refined


def adaptive_pixel_stride(mask: np.ndarray, target_points: int = 4500, min_stride: int = 2, max_stride: int = 8) -> int:
    area = int((mask > 0).sum())
    if area <= 0:
        return max_stride
    stride = int(np.sqrt(max(area / max(target_points, 1), 1.0)))
    return int(np.clip(stride, min_stride, max_stride))


def rays_from_pixels(pixels: np.ndarray, calibration: Calibration) -> Tuple[np.ndarray, np.ndarray]:
    intrinsic_inv = np.linalg.inv(calibration.intrinsic)
    camera_to_lidar = calibration.camera_to_lidar
    origin_lidar = camera_to_lidar[:3, 3]
    rotation = camera_to_lidar[:3, :3]

    rays = []
    for u, v in pixels:
        pixel = np.array([u, v, 1.0], dtype=np.float64)
        direction_cam = _normalize(intrinsic_inv @ pixel)
        direction_lidar = _normalize(rotation @ direction_cam)
        rays.append(direction_lidar)
    return origin_lidar, np.asarray(rays, dtype=np.float64)


def intersect_plane(origin: np.ndarray, directions: np.ndarray, model: PlaneModel) -> np.ndarray:
    denom = directions @ model.normal
    valid = np.abs(denom) > 1e-6
    t = np.full(directions.shape[0], np.nan, dtype=np.float64)
    t[valid] = -(origin @ model.normal + model.d) / denom[valid]
    valid &= t > 0
    points = origin[None, :] + directions * t[:, None]
    return points[valid]


def intersect_cylinder(origin: np.ndarray, directions: np.ndarray, model: CylinderModel) -> np.ndarray:
    axis = _normalize(model.axis_direction)
    delta = origin - model.axis_point
    result = []
    for direction in directions:
        d_perp = direction - np.dot(direction, axis) * axis
        p_perp = delta - np.dot(delta, axis) * axis
        a = np.dot(d_perp, d_perp)
        b = 2.0 * np.dot(d_perp, p_perp)
        c = np.dot(p_perp, p_perp) - model.radius ** 2
        disc = b ** 2 - 4.0 * a * c
        if abs(a) < 1e-8 or disc < 0:
            continue
        root = np.sqrt(disc)
        candidates = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
        candidates = [t for t in candidates if t > 0]
        if not candidates:
            continue
        t = min(candidates)
        point = origin + t * direction
        axial = np.dot(point - model.axis_point, axis)
        if axial < model.axis_range[0] - 0.2 or axial > model.axis_range[1] + 0.2:
            continue
        result.append(point)
    if not result:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(result, dtype=np.float64)


def filter_points_by_mask(points: np.ndarray, mask: np.ndarray, calibration: Calibration) -> np.ndarray:
    if points.size == 0:
        return points
    uv, valid = project_points(points, calibration)
    h, w = mask.shape[:2]
    x = np.round(uv[:, 0]).astype(np.int32)
    y = np.round(uv[:, 1]).astype(np.int32)
    in_image = valid & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    keep = np.zeros(points.shape[0], dtype=bool)
    keep[in_image] = mask[y[in_image], x[in_image]] > 0
    return points[keep]


def complete_transparent_region(
    points: np.ndarray,
    mask: np.ndarray,
    calibration: Calibration,
    dilation: int = 10,
    pixel_stride: int = 4,
    geometry_mode: str = "auto",
    use_refined_fill_mask: bool = True,
    context_dilation: int = 10,
    context_depth_percentile: float = 1.0,
    mask_filter_dilation: int = 1,
) -> ReconstructionResult:
    points = np.asarray(points, dtype=np.float64)
    mask = (mask > 0).astype(np.uint8)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")

    context_points, _ = select_context_points(points, mask, calibration, dilation=context_dilation)
    context_depth_percentile = float(context_depth_percentile)
    if 0.0 < context_depth_percentile < 1.0 and context_points.shape[0] >= 8:
        hom = np.concatenate([context_points, np.ones((context_points.shape[0], 1), dtype=np.float64)], axis=1)
        context_cam = (calibration.lidar_to_camera @ hom.T).T[:, :3]
        depth = context_cam[:, 2]
        finite = np.isfinite(depth)
        depth = depth[finite]
        context_points = context_points[finite]
        if depth.size >= 8:
            depth_cut = float(np.quantile(depth, context_depth_percentile))
            keep = depth <= depth_cut
            if int(keep.sum()) >= 8:
                context_points = context_points[keep]
    if context_points.shape[0] < 8:
        return ReconstructionResult(
            None,
            np.zeros((0, 2)),
            context_points,
            np.zeros((0, 3)),
            points.copy(),
            None,
            {
                "context_points": int(context_points.shape[0]),
                "virtual_points": 0,
                "status": "insufficient_context_points",
            },
        )

    geometry_type, model, _, stage_debug = choose_geometry_model(context_points, geometry_mode=geometry_mode)
    if geometry_type is None or model is None:
        return ReconstructionResult(
            None,
            np.zeros((0, 2)),
            context_points,
            np.zeros((0, 3)),
            points.copy(),
            None,
            {
                "context_points": int(context_points.shape[0]),
                "virtual_points": 0,
                "status": "model_fitting_failed",
            },
        )

    fill_mask = refine_fill_mask(mask) if use_refined_fill_mask else mask.copy()
    stride = adaptive_pixel_stride(fill_mask, target_points=4500, min_stride=2, max_stride=max(pixel_stride, 2))
    pixels = mask_to_sample_pixels(fill_mask, stride=stride)
    origin, rays = rays_from_pixels(pixels, calibration)
    if geometry_type == "plane":
        virtual_points = intersect_plane(origin, rays, model)
    else:
        virtual_points = intersect_cylinder(origin, rays, model)

    if mask_filter_dilation > 0:
        kernel_size = max(mask_filter_dilation * 2 + 1, 3)
        legal_mask = cv2.dilate(fill_mask, np.ones((kernel_size, kernel_size), dtype=np.uint8), iterations=1)
    else:
        legal_mask = mask
    virtual_points = filter_points_by_mask(virtual_points, legal_mask, calibration)
    if virtual_points.size == 0:
        augmented = points.copy()
    else:
        augmented = np.concatenate([points, virtual_points], axis=0)

    debug_info = dict(stage_debug)
    debug_info.update(
        {
            "context_points": int(context_points.shape[0]),
            "mask_band_pixels": int(pixels.shape[0]),
            "fill_stride": int(stride),
            "context_depth_percentile": float(context_depth_percentile),
            "virtual_points": int(virtual_points.shape[0]),
            "status": "ok",
        }
    )

    return ReconstructionResult(geometry_type, pixels, context_points, virtual_points, augmented, model, debug_info)
