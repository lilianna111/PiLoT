import argparse

from crop_zc_4547.pipeline import crop_map_with_pose


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Crop and rotate DOM/point_3d in EPSG:4547.")
    parser.add_argument("--ref-dsm", required=True, help="DSM tif path")
    parser.add_argument("--ref-dom", required=True, help="DOM tif path")
    parser.add_argument("--ref-npy", required=True, help="DSM cache npy path")
    parser.add_argument(
        "--pose",
        nargs=6,
        type=float,
        metavar=("LON", "LAT", "ALT", "ROLL", "PITCH", "YAW"),
        required=True,
        help="Pose in WGS84: lon lat alt roll pitch yaw",
    )
    parser.add_argument("--output-dir", required=True, help="Output folder")
    parser.add_argument("--name", default="crop", help="Output filename prefix")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = crop_map_with_pose(
        args.ref_dsm,
        args.ref_dom,
        args.ref_npy,
        args.pose,
        output_dir=args.output_dir,
        name=args.name,
    )
    print(f"dom: {result.dom_path}")
    print(f"point_3d: {result.point_3d_path}")
    print(f"shape(dom): {result.dom.shape}")
    print(f"shape(point_3d): {result.point_3d.shape}")


if __name__ == "__main__":
    main()
