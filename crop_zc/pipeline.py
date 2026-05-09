from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import pyproj
import rasterio
from PIL import Image
from scipy.spatial.transform import Rotation as R


DEFAULT_INTRINSICS = np.array(
    [
        [1350.0, 0.0, 957.85],
        [0.0, 1350.0, 537.55],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

WGS84_CRS = pyproj.CRS("EPSG:4326")
ECEF_CRS = pyproj.CRS("EPSG:4978")
WGS84_TO_ECEF = pyproj.Transformer.from_crs(WGS84_CRS, ECEF_CRS, always_xy=True)
ECEF_TO_WGS84 = pyproj.Transformer.from_crs(ECEF_CRS, WGS84_CRS, always_xy=True)


@dataclass
class CropResult:
    dom: np.ndarray
    point_3d: np.ndarray
    pose_w2c: np.ndarray
    intrinsics: np.ndarray
    yaw_angle: float
    area_min_z: float
    dom_path: Optional[Path] = None
    point_3d_path: Optional[Path] = None


def convert_euler_to_matrix(euler_xyz: Sequence[float]) -> np.ndarray:
    rotation = R.from_euler(
        "xyz",
        [euler_xyz[1] - 90.0, float(euler_xyz[2]), -float(euler_xyz[0])],
        degrees=True,
    )
    return rotation.as_matrix()


def lonlatalt_to_ecef(lon: float, lat: float, alt: float) -> np.ndarray:
    x, y, z = WGS84_TO_ECEF.transform(lon, lat, alt)
    return np.array([x, y, z], dtype=np.float64)


def ecef_to_lonlatalt(x: float, y: float, z: float) -> tuple[float, float, float]:
    lon, lat, alt = ECEF_TO_WGS84.transform(x, y, z)
    return float(lon), float(lat), float(alt)


def get_enu_to_ecef_rotation(lon_deg: float, lat_deg: float) -> np.ndarray:
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0], dtype=np.float64)
    north = np.array(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
        dtype=np.float64,
    )
    up = np.array(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
        dtype=np.float64,
    )
    return np.column_stack([east, north, up])


def get_ecef_to_enu_rotation(lon_deg: float, lat_deg: float) -> np.ndarray:
    return get_enu_to_ecef_rotation(lon_deg, lat_deg).T


def transform_pose_to_camera(
    pose_data: Sequence[float], intrinsics: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray, float]:
    lon, lat, alt, roll, pitch, yaw = [float(v) for v in pose_data]
    yaw = -yaw
    pitch = pitch - 90.0
    euler_xyz = [yaw, pitch, roll]

    r_c2w_local = convert_euler_to_matrix(euler_xyz)
    t_c2w = lonlatalt_to_ecef(lon, lat, alt)
    r_c2w = get_enu_to_ecef_rotation(lon, lat) @ r_c2w_local

    pose_w2c = np.eye(4, dtype=np.float64)
    pose_w2c[:3, :3] = r_c2w.T
    pose_w2c[:3, 3] = -r_c2w.T @ t_c2w

    intrinsics_matrix = (
        np.asarray(intrinsics, dtype=np.float64).copy()
        if intrinsics is not None
        else DEFAULT_INTRINSICS.copy()
    )
    return pose_w2c, intrinsics_matrix, euler_xyz[0]


def load_map_data(
    ref_dsm_path: str | Path,
    ref_dom_path: str | Path,
    ref_npy_path: str | Path,
) -> tuple[np.ndarray, object, np.ndarray, float]:
    ref_dsm_path = Path(ref_dsm_path)
    ref_dom_path = Path(ref_dom_path)
    ref_npy_path = Path(ref_npy_path)

    with rasterio.open(ref_dsm_path) as dsm_ds:
        dsm_crs = dsm_ds.crs
        dsm_data = dsm_ds.read(1)
        dsm_transform = dsm_ds.transform

    with rasterio.open(ref_dom_path) as dom_ds:
        dom_crs = dom_ds.crs
        dom_data = dom_ds.read([1, 2, 3])

    if dsm_crs is None or pyproj.CRS.from_user_input(dsm_crs) != WGS84_CRS:
        raise ValueError(f"DSM CRS must be EPSG:4326, got {dsm_crs}.")
    if dom_crs is None or pyproj.CRS.from_user_input(dom_crs) != WGS84_CRS:
        raise ValueError(f"DOM CRS must be EPSG:4326, got {dom_crs}.")

    if ref_npy_path.exists():
        area = np.load(ref_npy_path)
    else:
        area = dsm_data.copy()
        np.save(ref_npy_path, area)

    valid_mask = np.isfinite(area) & (area > -1000) & (area < 10000)
    if not np.any(valid_mask):
        raise ValueError("DSM has no valid elevation values.")
    area_min_z = float(np.median(area[valid_mask]))
    return dsm_data, dsm_transform, dom_data, area_min_z


def ray_intersect_altitude_plane(
    ray_origin_ecef: np.ndarray,
    ray_dir_ecef: np.ndarray,
    target_alt: float,
    max_iter: int = 60,
) -> Optional[np.ndarray]:
    ray_origin_ecef = np.asarray(ray_origin_ecef, dtype=np.float64)
    ray_dir_ecef = np.asarray(ray_dir_ecef, dtype=np.float64)
    ray_dir_ecef = ray_dir_ecef / np.linalg.norm(ray_dir_ecef)

    def altitude_delta(t: float) -> float:
        p = ray_origin_ecef + t * ray_dir_ecef
        _, _, alt = ecef_to_lonlatalt(*p)
        return alt - target_alt

    t0 = 0.0
    t1 = 100.0
    f0 = altitude_delta(t0)
    f1 = altitude_delta(t1)

    expand_count = 0
    while f0 * f1 > 0 and expand_count < 40:
        t1 *= 2.0
        f1 = altitude_delta(t1)
        expand_count += 1

    if f0 * f1 > 0:
        return None

    for _ in range(max_iter):
        tm = 0.5 * (t0 + t1)
        fm = altitude_delta(tm)
        if abs(fm) < 1e-3:
            return ray_origin_ecef + tm * ray_dir_ecef
        if f0 * fm <= 0:
            t1, f1 = tm, fm
        else:
            t0, f0 = tm, fm

    return ray_origin_ecef + 0.5 * (t0 + t1) * ray_dir_ecef


def pixel_to_world(
    K: np.ndarray, pose_w2c: np.ndarray, uv: tuple[float, float], target_z: float
) -> np.ndarray:
    u, v = uv
    k_inv = np.linalg.inv(K)
    dir_cam = k_inv @ np.array([u, v, 1.0], dtype=np.float64)
    dir_cam = dir_cam / np.linalg.norm(dir_cam)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = pose_w2c[:3, :3].T
    c2w[:3, 3] = -pose_w2c[:3, :3].T @ pose_w2c[:3, 3]

    ray_dir = c2w[:3, :3] @ dir_cam
    ray_dir = ray_dir / np.linalg.norm(ray_dir)
    cam_center = c2w[:3, 3]

    world_pt = ray_intersect_altitude_plane(cam_center, ray_dir, target_z)
    if world_pt is None:
        raise RuntimeError(f"Could not project pixel {uv} to altitude={target_z}m.")
    return world_pt


def geo_coords_to_dsm_index(lon: float, lat: float, transform) -> tuple[int, int]:
    col, row = ~transform * (lon, lat)
    return int(row), int(col)


def ecef_points_to_local_enu_xy(
    points_ecef: np.ndarray, origin_ecef: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points_ecef, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]

    if origin_ecef is None:
        origin_ecef = pts.mean(axis=0)
    origin_ecef = np.asarray(origin_ecef, dtype=np.float64)

    lon0, lat0, _ = ecef_to_lonlatalt(*origin_ecef)
    r_ecef_to_enu = get_ecef_to_enu_rotation(lon0, lat0)
    local = (pts - origin_ecef[None, :]) @ r_ecef_to_enu.T
    return local[:, :2], origin_ecef


def find_short_parallel_edge(
    world_points: Sequence[np.ndarray], parallel_threshold: float = 0.15
) -> Optional[tuple[float, np.ndarray, int, int, np.ndarray]]:
    if len(world_points) < 4:
        return None

    pts_xy, origin_ecef = ecef_points_to_local_enu_xy(np.asarray(world_points, dtype=np.float64))
    edges = []
    for i in range(4):
        p1 = pts_xy[i]
        p2 = pts_xy[(i + 1) % 4]
        vec = p2 - p1
        length = np.linalg.norm(vec)
        direction = vec / length if length > 1e-12 else vec
        edges.append((direction, length, i, (i + 1) % 4))

    parallel_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            dir1, len1, _, _ = edges[i]
            dir2, len2, _, _ = edges[j]
            parallel_degree = abs(np.dot(dir1, dir2))
            if parallel_degree > (1 - parallel_threshold):
                parallel_pairs.append((parallel_degree, i, j, len1, len2))

    if not parallel_pairs:
        return None

    _, edge1_idx, edge2_idx, len1, len2 = max(parallel_pairs, key=lambda x: x[0])
    short_idx = edge1_idx if len1 < len2 else edge2_idx
    direction, length, start_idx, end_idx = edges[short_idx]
    return length, direction, start_idx, end_idx, origin_ecef


def build_rotated_rectangle_from_center_and_edge(
    center_world: Sequence[float],
    edge_length_along_short_direction: float,
    short_edge_direction: Sequence[float],
    image_aspect_ratio: float,
) -> list[np.ndarray]:
    center_world = np.asarray(center_world, dtype=np.float64)
    center_xy, origin_ecef = ecef_points_to_local_enu_xy(center_world, origin_ecef=center_world)
    center_xy = center_xy[0]

    width_along_u = float(edge_length_along_short_direction)
    image_aspect_ratio = image_aspect_ratio if image_aspect_ratio > 0 else 1.0
    height_along_v = width_along_u / image_aspect_ratio

    u = np.array(short_edge_direction, dtype=np.float64)
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)
    v = np.array([-u[1], u[0]], dtype=np.float64)

    half_u = width_along_u / 2.0
    half_v = height_along_v / 2.0
    rect_enu = [
        center_xy + half_u * u + half_v * v,
        center_xy + half_u * u - half_v * v,
        center_xy - half_u * u - half_v * v,
        center_xy - half_u * u + half_v * v,
    ]

    lon0, lat0, _ = ecef_to_lonlatalt(*origin_ecef)
    r_enu_to_ecef = get_enu_to_ecef_rotation(lon0, lat0)

    rect_ecef = []
    for enu_xy in rect_enu:
        enu_vec = np.array([enu_xy[0], enu_xy[1], 0.0], dtype=np.float64)
        rect_ecef.append(origin_ecef + r_enu_to_ecef @ enu_vec)
    return rect_ecef


def build_ecef_grid_from_geo(xs: np.ndarray, ys: np.ndarray, zz: np.ndarray) -> np.ndarray:
    xx, yy = np.meshgrid(xs, ys)
    x, y, z = WGS84_TO_ECEF.transform(xx, yy, zz)
    return np.stack([x, y, z], axis=-1).astype(np.float64)


def create_polygon_mask(
    image_shape_hw: tuple[int, int], polygon_vertices: Optional[Sequence[Sequence[int]]]
) -> np.ndarray:
    height, width = image_shape_hw
    mask = np.zeros((height, width), dtype=np.uint8)
    if polygon_vertices is None or len(polygon_vertices) < 3:
        mask[:, :] = 255
        return mask

    pts = np.array(polygon_vertices, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)
    return mask


def apply_white_mask_to_dom_crop(dom_crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if dom_crop.ndim == 3 and dom_crop.shape[0] == 3:
        img = np.transpose(dom_crop, (1, 2, 0)).copy()
        transposed = True
    else:
        img = dom_crop.copy()
        transposed = False

    img = np.clip(img, 0, 255).astype(np.uint8)
    img[mask == 0] = 255
    return np.transpose(img, (2, 0, 1)) if transposed else img


def crop_dsm_dom_angle(
    dom_data: np.ndarray,
    dsm_data: np.ndarray,
    dsm_transform,
    intrinsics: np.ndarray,
    pose_w2c: np.ndarray,
    image_points: Sequence[tuple[int, int]],
    center_point: tuple[int, int],
    area_min_z: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    world_points = []
    dsm_indices = []
    for uv in image_points:
        xyz = pixel_to_world(intrinsics, pose_w2c, uv, target_z=area_min_z)
        world_points.append(xyz)
        lon_i, lat_i, _ = ecef_to_lonlatalt(*xyz)
        dsm_indices.append(geo_coords_to_dsm_index(lon_i, lat_i, dsm_transform))

    center_xyz = pixel_to_world(intrinsics, pose_w2c, center_point, target_z=area_min_z)
    result = find_short_parallel_edge(world_points)
    if result is None:
        raise RuntimeError("Could not infer the short-edge direction from projected corners.")

    short_len, short_dir, _, _, _ = result
    width = intrinsics[0, 2] * 2
    height = intrinsics[1, 2] * 2
    rect_vertices_ecef = build_rotated_rectangle_from_center_and_edge(
        center_xyz,
        edge_length_along_short_direction=short_len,
        short_edge_direction=short_dir,
        image_aspect_ratio=width / height,
    )

    rect_indices = []
    for vertex in rect_vertices_ecef:
        lon_v, lat_v, _ = ecef_to_lonlatalt(*vertex)
        rect_indices.append(geo_coords_to_dsm_index(lon_v, lat_v, dsm_transform))

    rows, cols = zip(*rect_indices)
    dsm_height, dsm_width = dsm_data.shape
    row_min = max(min(rows), 0)
    row_max = min(max(rows), dsm_height)
    col_min = max(min(cols), 0)
    col_max = min(max(cols), dsm_width)

    if row_max <= row_min or col_max <= col_min:
        raise RuntimeError("Computed crop area is empty.")

    dsm_crop = dsm_data[row_min:row_max, col_min:col_max]
    dom_crop = dom_data[:, row_min:row_max, col_min:col_max]

    xs = np.arange(col_min, col_max) * dsm_transform.a + dsm_transform.c
    ys = np.arange(row_min, row_max) * dsm_transform.e + dsm_transform.f
    zz = dsm_crop
    if zz.shape != (len(ys), len(xs)):
        zz_fixed = np.full((len(ys), len(xs)), fill_value=area_min_z, dtype=np.float64)
        r = min(zz.shape[0], zz_fixed.shape[0])
        c = min(zz.shape[1], zz_fixed.shape[1])
        zz_fixed[:r, :c] = zz[:r, :c]
        zz = zz_fixed

    points_3d = build_ecef_grid_from_geo(xs, ys, np.nan_to_num(zz, nan=area_min_z))
    rotated_rect_vertices_relative = np.array(
        [[col_v - col_min, row_v - row_min] for row_v, col_v in rect_indices],
        dtype=np.int32,
    )
    return dom_crop, points_3d, rotated_rect_vertices_relative


def apply_transform_to_npy(
    npy_data: np.ndarray,
    matrix: np.ndarray,
    new_size: tuple[int, int],
    x_min: int,
    y_min: int,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    rotated_npy = cv2.warpAffine(
        npy_data,
        matrix,
        new_size,
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
    return rotated_npy[y_min:y_min + target_h, x_min:x_min + target_w]


def rotate_all_with_mask(
    image: np.ndarray,
    point_3d: np.ndarray,
    angle: float,
    mask: np.ndarray,
    crop_padding: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    angle_rad = np.radians(angle)
    new_w = int(h * abs(np.sin(angle_rad)) + w * abs(np.cos(angle_rad)))
    new_h = int(w * abs(np.sin(angle_rad)) + h * abs(np.cos(angle_rad)))

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    matrix[0, 2] += (new_w - w) // 2
    matrix[1, 2] += (new_h - h) // 2

    rotated_img = cv2.warpAffine(image, matrix, (new_w, new_h), flags=cv2.INTER_LINEAR)
    rotated_mask = cv2.warpAffine(
        mask,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )

    ys, xs = np.where(rotated_mask > 0)
    if len(xs) == 0:
        return image, point_3d

    x_min = max(int(xs.min()) - crop_padding, 0)
    x_max = min(int(xs.max()) + crop_padding + 1, new_w)
    y_min = max(int(ys.min()) - crop_padding, 0)
    y_max = min(int(ys.max()) + crop_padding + 1, new_h)

    final_img = rotated_img[y_min:y_max, x_min:x_max]
    final_point_3d = apply_transform_to_npy(
        point_3d,
        matrix,
        (new_w, new_h),
        x_min,
        y_min,
        final_img.shape[1],
        final_img.shape[0],
    )
    return final_img, final_point_3d


def crop_map_with_pose(
    ref_dsm_path: str | Path,
    ref_dom_path: str | Path,
    ref_npy_path: str | Path,
    pose_data: Sequence[float],
    *,
    intrinsics: Optional[np.ndarray] = None,
    output_dir: Optional[str | Path] = None,
    name: str = "crop",
) -> CropResult:
    dsm_data, dsm_transform, dom_data, area_min_z = load_map_data(
        ref_dsm_path, ref_dom_path, ref_npy_path
    )
    pose_w2c, intrinsics_matrix, yaw_angle = transform_pose_to_camera(
        pose_data, intrinsics=intrinsics
    )

    width = int(round(intrinsics_matrix[0, 2] * 2))
    height = int(round(intrinsics_matrix[1, 2] * 2))
    image_points = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    center_point = (width // 2, height // 2)

    dom_crop, point_3d_crop, rotated_rect_vertices_relative = crop_dsm_dom_angle(
        dom_data,
        dsm_data,
        dsm_transform,
        intrinsics_matrix,
        pose_w2c,
        image_points,
        center_point,
        area_min_z,
    )

    ref_h = dom_crop.shape[1]
    ref_w = dom_crop.shape[2] if dom_crop.ndim == 3 else dom_crop.shape[1]
    crop_mask = create_polygon_mask((ref_h, ref_w), rotated_rect_vertices_relative)
    dom_crop_masked = apply_white_mask_to_dom_crop(dom_crop, crop_mask)

    stage1_dom = np.clip(dom_crop_masked, 0, 255).astype(np.uint8)
    if stage1_dom.ndim == 3 and stage1_dom.shape[0] == 3:
        stage1_dom = np.transpose(stage1_dom, (1, 2, 0))

    final_dom, final_point_3d = rotate_all_with_mask(
        stage1_dom,
        point_3d_crop,
        float(yaw_angle),
        crop_mask,
        crop_padding=0,
    )

    result = CropResult(
        dom=final_dom,
        point_3d=final_point_3d,
        pose_w2c=pose_w2c,
        intrinsics=intrinsics_matrix,
        yaw_angle=float(yaw_angle),
        area_min_z=area_min_z,
    )
    if output_dir is not None:
        return save_crop_result(result, output_dir=output_dir, name=name)
    return result


def save_crop_result(result: CropResult, output_dir: str | Path, name: str = "crop") -> CropResult:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dom_path = output_dir / f"{name}_dom.png"
    point_3d_path = output_dir / f"{name}_point_3d.npy"

    Image.fromarray(result.dom).save(dom_path)
    np.save(point_3d_path, result.point_3d)

    result.dom_path = dom_path
    result.point_3d_path = point_3d_path
    return result
