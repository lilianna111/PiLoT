# crop_zc_4547

Standalone crop pipeline extracted from `main.py`.

Input:

- map: `ref_dsm_path`, `ref_dom_path`, `ref_npy_path`
- pose: `[lon, lat, alt, roll, pitch, yaw]`

Output:

- rotated DOM: `*_dom.png`
- rotated point cloud grid: `*_point_3d.npy`

## Python API

```python
from crop_zc_4547 import crop_map_with_pose

result = crop_map_with_pose(
    ref_dsm_path="DSM0.3_DSM_merge.tif",
    ref_dom_path="DSM0.3_ortho_merge.tif",
    ref_npy_path="DSM0.3.npy",
    pose_data=[112.992637, 28.294052, 71.691, 0.0, 28.5, 48.2],
    output_dir="outputs",
    name="1",
)
```

## CLI

```bash
python -m crop_zc_4547.run_crop \
  --ref-dsm /media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/DSM0.3_DSM_merge.tif \
  --ref-dom /media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/DSM0.3_ortho_merge.tif \
  --ref-npy /media/amax/AE0E2AFD0E2ABE69/datasets/DSM/0.3/0.3/DSM0.3.npy \
  --pose 112.992637 28.294052 71.691 0.0 28.5 48.2 \
  --output-dir /home/amax/Documents/datasets/crop/DJI_20251217153719_0002_V \
  --name 3
```

