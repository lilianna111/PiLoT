# crop_zc

Standalone crop pipeline for:

- map CRS: `EPSG:4326` (WGS84 lon/lat + elevation)
- pose input: WGS84 `[lon, lat, alt, roll, pitch, yaw]`
- geometry / `point_3d`: `ECEF XYZ`

Output:

- rotated DOM: `*_dom.png`
- rotated `point_3d`: `*_point_3d.npy`

## Python API

```python
from crop_zc import crop_map_with_pose

result = crop_map_with_pose(
    ref_dsm_path="DSM_wgs84.tif",
    ref_dom_path="DOM_wgs84.tif",
    ref_npy_path="DSM_wgs84.npy",
    pose_data=[112.992637, 28.294052, 71.691, 0.0, 28.5, 48.2],
    output_dir="outputs",
    name="1",
)
```

## CLI

```bash
python -m crop_zc.run_crop \
  --ref-dsm /media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/wgs84dsm.tif \
  --ref-dom /media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/wgs84dom.tif \
  --ref-npy /media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/wgs84.npy \
  --pose 112.992637 28.294052 71.691 0.0 28.5 48.2 \
  --output-dir /home/amax/Documents/datasets/crop/DJI_20251217153719_0002_V \
  --name 4
```
