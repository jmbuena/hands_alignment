#!/usr/bin/env python3

import argparse
import fnmatch
import json
from pathlib import Path

import numpy as np


ENVMAP_MODES = ("envmap_per_frame", "envmap_per_segment")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def parse_options():
    parser = argparse.ArgumentParser(
        description="Create ReInterHand 42-landmark (21 per hand) annotation files."
    )
    parser.add_argument(
        "--database-dir",
        type=Path,
        default=Path("/home10TB2/ReInterhand"),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--envmap-mode",
        choices=ENVMAP_MODES,
        default="envmap_per_frame",
    )
    parser.add_argument(
        "--train-subjects",
        nargs="+",
        help="Subject identifiers (substrings of capture directory names) for train.",
    )
    parser.add_argument(
        "--test-subjects",
        nargs="+",
        help="Subject identifiers (substrings of capture directory names) for test.",
    )
    parser.add_argument(
        "--train-captures",
        nargs="+",
        help="Capture directory names or glob patterns for train.",
    )
    parser.add_argument(
        "--test-captures",
        nargs="+",
        help="Capture directory names or glob patterns for test.",
    )
    parser.add_argument(
        "--test-capture-ids",
        nargs="+",
        help=(
            "Test capture directory names. Defaults to the three official "
            "ReInterHand Mugsy test captures."
        ),
    )
    parser.add_argument(
        "--check-counts",
        action="store_true",
        help="Fail unless train/test counts match 365940/126640.",
    )
    return parser.parse_args()


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_camera_params(capture_dir):
    camera_file = capture_dir / "Mugsy_cameras" / "cam_params.json"
    if camera_file.is_file():
        return load_json(camera_file)
    for candidate in sorted(camera_file.parent.glob("cam_params.json.*")):
        if candidate.is_file():
            return load_json(candidate)
    raise FileNotFoundError(
        "Could not find Mugsy_cameras/cam_params.json in {}".format(capture_dir)
    )


def find_keypoints(capture_dir, frame_idx):
    keypoints_dir = capture_dir / "keypoints_orig" / "keypoints_orig"
    candidates = (
        keypoints_dir / "{}.json".format(frame_idx),
        keypoints_dir / "{:06d}.json".format(frame_idx),
    )
    for candidate in candidates:
        if candidate.is_file():
            return np.asarray(load_json(candidate), dtype=np.float32)

    right_file = (
        capture_dir
        / "orig_fits"
        / "right"
        / "Keypoints"
        / "keypoint-{:06d}.json".format(frame_idx)
    )
    left_file = (
        capture_dir
        / "orig_fits"
        / "left"
        / "Keypoints"
        / "keypoint-{:06d}.json".format(frame_idx)
    )
    if right_file.is_file() and left_file.is_file():
        right = np.asarray(load_json(right_file), dtype=np.float32)
        left = np.asarray(load_json(left_file), dtype=np.float32)
        return np.concatenate((right, left), axis=0)
    return None


def reinterhand_21_indices(joints):
    joints = np.asarray(joints, dtype=np.float32)
    if joints.shape[0] == 48:
        right = [0] + list(range(2, 6)) + list(range(6, 10))
        right += list(range(10, 14)) + list(range(14, 18)) + list(range(18, 22))
        left = [24] + list(range(26, 30)) + list(range(30, 34))
        left += list(range(34, 38)) + list(range(38, 42)) + list(range(42, 46))
        return joints[right + left]
    if joints.shape[0] == 42:
        return joints
    raise ValueError(
        "Expected 42 or 48 ReInterHand joints, got {}".format(joints.shape)
    )


def world_to_image(joints_world, camera_params):
    joints_world = np.asarray(joints_world, dtype=np.float32) / 1000.0
    rotation = np.asarray(camera_params["R"], dtype=np.float32)
    translation = np.asarray(camera_params["t"], dtype=np.float32) / 1000.0
    # Mugsy parameters store R for camera-to-world; ReInterHand world-to-camera
    # coordinates therefore use R transposed.
    joints_camera = (rotation.T @ (joints_world - translation).T).T

    projected = np.full((joints_world.shape[0], 2), np.nan, dtype=np.float32)
    valid_depth = joints_camera[:, 2] != 0
    depth = joints_camera[valid_depth, 2]
    focal = np.asarray(camera_params["focal"], dtype=np.float32)
    principal = np.asarray(camera_params["princpt"], dtype=np.float32)
    projected[valid_depth, 0] = (
        focal[0] * joints_camera[valid_depth, 0] / depth + principal[0]
    )
    projected[valid_depth, 1] = (
        focal[1] * joints_camera[valid_depth, 1] / depth + principal[1]
    )
    return projected


def capture_matches(capture_name, subjects, captures):
    if subjects and any(subject in capture_name for subject in subjects):
        return True
    return bool(captures and any(
        fnmatch.fnmatch(capture_name, pattern) for pattern in captures
    ))


def split_captures(database_dir, train_subjects, test_subjects,
                   train_captures, test_captures):
    official_test_captures = (
        "m--20221215--0949--RNS217--pilot--ProjectGoliathScript--Hands--two-hands",
        "m--20221216--0953--NKC880--pilot--ProjectGoliathScript--Hands--two-hands",
        "m--20230317--1130--QZX685--pilot--ProjectGoliath--Hands--two-hands",
    )
    captures = sorted(
        path for path in database_dir.iterdir()
        if path.is_dir()
        and path.name not in ("Dataloader", "render")
        and (path / "Mugsy_cameras").is_dir()
    )

    if test_captures or test_subjects:
        test = [
            path for path in captures
            if capture_matches(
                path.name, test_subjects or [], test_captures or []
            )
        ]
    else:
        test_names = set(official_test_captures)
        test = [path for path in captures if path.name in test_names]

    test_names = {path.name for path in test}
    if train_captures or train_subjects:
        train = [
            path for path in captures
            if capture_matches(
                path.name, train_subjects or [], train_captures or []
            )
        ]
    else:
        train = [path for path in captures if path.name not in test_names]

    train_names = {path.name for path in train}
    overlap = train_names.intersection(path.name for path in test)
    if overlap:
        raise ValueError(
            "Captures cannot belong to both splits: {}".format(
                ", ".join(sorted(overlap))
            )
        )
    if not train:
        raise ValueError("No train captures matched the supplied filters.")
    if not test:
        raise ValueError("No test captures matched the supplied filters.")
    return train, test


def image_records(capture_dirs, envmap_mode):
    for capture_dir in capture_dirs:
        images_dir = (
            capture_dir / "Mugsy_cameras" / envmap_mode / "images"
        )
        if not images_dir.is_dir():
            continue
        for camera_dir in sorted(path for path in images_dir.iterdir() if path.is_dir()):
            for image_path in sorted(camera_dir.iterdir()):
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                    yield capture_dir, camera_dir.name, image_path


def relative_image_path(database_dir, image_path):
    return image_path.relative_to(database_dir).as_posix()


def create_annotation_file(database_dir, capture_dirs, envmap_mode,
                           output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    camera_params_cache = {}
    image_count = 0
    skipped_missing_keypoints = 0
    skipped_missing_camera = 0

    with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
        output.write("@;reinterhand\n")
        for capture_dir, camera_name, image_path in image_records(
            capture_dirs, envmap_mode
        ):
            if capture_dir not in camera_params_cache:
                camera_params_cache[capture_dir] = find_camera_params(capture_dir)
            camera_params = camera_params_cache[capture_dir]
            if camera_name not in camera_params:
                skipped_missing_camera += 1
                continue

            frame_idx = int(image_path.stem)
            joints = find_keypoints(capture_dir, frame_idx)
            if joints is None:
                skipped_missing_keypoints += 1
                continue
            try:
                joints_21 = reinterhand_21_indices(joints)
                projected = world_to_image(
                    joints_21, camera_params[camera_name]
                )
            except (KeyError, ValueError, IndexError, TypeError):
                skipped_missing_keypoints += 1
                continue

            fields = [relative_image_path(database_dir, image_path)]
            for point in projected:
                fields.extend(
                    ("{:.3f}".format(float(point[0])), "{:.3f}".format(float(point[1])))
                )
            output.write(";".join(fields) + "\n")
            image_count += 1

    temporary_path.replace(output_path)
    return image_count, skipped_missing_keypoints, skipped_missing_camera


def main():
    args = parse_options()
    database_dir = args.database_dir.resolve()
    if not database_dir.is_dir():
        raise NotADirectoryError(
            "ReInterHand database directory does not exist: {}".format(database_dir)
        )
    if args.test_capture_ids:
        args.test_captures = args.test_capture_ids

    train_captures, test_captures = split_captures(
        database_dir,
        args.train_subjects,
        args.test_subjects,
        args.train_captures,
        args.test_captures,
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path(__file__).resolve().parent
    )

    train_path = output_dir / "reinterhand_train_annotations.txt"
    test_path = output_dir / "reinterhand_test_annotations.txt"
    train_stats = create_annotation_file(
        database_dir, train_captures, args.envmap_mode, train_path
    )
    test_stats = create_annotation_file(
        database_dir, test_captures, args.envmap_mode, test_path
    )

    print(
        "Wrote {} ({} images; {} missing keypoints; {} missing cameras)".format(
            train_path, *train_stats
        )
    )
    print(
        "Wrote {} ({} images; {} missing keypoints; {} missing cameras)".format(
            test_path, *test_stats
        )
    )
    if args.check_counts and (train_stats[0] != 365940 or test_stats[0] != 126640):
        raise RuntimeError(
            "Unexpected annotation counts: train {}, test {} "
            "(expected 365940, 126640).".format(train_stats[0], test_stats[0])
        )


if __name__ == "__main__":
    main()
