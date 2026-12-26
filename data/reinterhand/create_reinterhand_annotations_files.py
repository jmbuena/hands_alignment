#!/usr/bin/env python3

import argparse
from concurrent.futures import ThreadPoolExecutor
import fnmatch
from itertools import islice
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


ENVMAP_MODES = ("envmap_per_frame", "envmap_per_segment")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2]),
)
from src.transformations import CropBbox


def parse_options():
    parser = argparse.ArgumentParser(
        description="Create ReInterHand 42-landmark (21 per hand) annotation files."
    )
    parser.add_argument(
        "--database-dir",
        type=Path,
        default=Path("./ReInterhand"),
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
    parser.add_argument(
        "--cropped-images-dir",
        "--crop-output-dir",
        dest="cropped_images_dir",
        type=Path,
        help="Optionally write cropped/resized images below this directory.",
    )
    parser.add_argument("--crop-width", type=int, default=256)
    parser.add_argument("--crop-height", type=int, default=256)
    parser.add_argument(
        "--crop-bbox-scale",
        type=float,
        default=0.0,
        help="Padding added around the landmark bounding box.",
    )
    parser.add_argument(
        "--crop-workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Number of parallel image cropping threads (default: CPU count).",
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
    if joints.shape[0] == 42:
        right  = [20] # Right wrist center
        right += list(range(3,-1,-1)) # Thumb (0–3): Tip at 0 down to base/CMC at 3
        right += list(range(7,3,-1)) # Index (4–7): Tip at 4 down to base/CMC at 7
        right +=list(range(11,7,-1)) # Middle (8–11): Tip at 8 down to base/CMC at 11
        right += list(range(15,11,-1)) # Ring (12–15): Tip at 12 down to base/CMC at 15
        right += list(range(19,15,-1)) # Pinky (16–19): Tip at 16 down to base/CMC at 19

        left  = [41] # Left wrist center
        left += list(range(24,20,-1)) # Thumb (21–24): Tip at 21 up to base/CMC at 24
        left += list(range(28,24,-1)) # Index (25–28): Tip at 25 up to base/CMC at 28
        left += list(range(32,28,-1)) # Middle (29–32): Tip at 29 up to base/CMC at 32
        left += list(range(36,32,-1)) # Ring (33–36): Tip at 33 up to base/CMC at 36
        left += list(range(40,36,-1)) # Pinky (37–40): Tip at 37 up to base/CMC at 40
        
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
    joints_camera = (rotation @ joints_world.T).T + translation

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


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return "{:d}h {:02d}m {:02d}s".format(hours, minutes, seconds)
    if minutes:
        return "{:d}m {:02d}s".format(minutes, seconds)
    return "{:d}s".format(seconds)


def count_image_records(capture_dirs, envmap_mode):
    return sum(1 for _ in image_records(capture_dirs, envmap_mode))


def print_generation_progress(label, completed, total, start_time):
    elapsed = time.monotonic() - start_time
    fraction = min(completed / total, 1.0) if total else 1.0
    fraction = max(fraction, 0.0)
    remaining = ((elapsed / fraction) - elapsed) if fraction > 0 else 0
    bar_width = 30
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)
    print(
        "\r{} [{}] {:>3.0f}% ({}/{}) elapsed {} ETA {}".format(
            label,
            bar,
            fraction * 100,
            completed,
            total,
            format_duration(elapsed),
            format_duration(remaining),
        ),
        end="",
        flush=True,
    )


def landmark_bbox(projected, image):
    finite = np.isfinite(projected).all(axis=1)
    if not np.any(finite):
        height, width = image.shape[:2]
        return np.asarray((0.0, 0.0, width - 1.0, height - 1.0), dtype=np.float32)

    visible = projected[finite]
    bbox = np.asarray(
        (
            visible[:, 0].min(),
            visible[:, 1].min(),
            visible[:, 0].max(),
            visible[:, 1].max(),
        ),
        dtype=np.float32,
    )
    if bbox[2] <= bbox[0]:
        bbox[0] -= 1.0
        bbox[2] += 1.0
    if bbox[3] <= bbox[1]:
        bbox[1] -= 1.0
        bbox[3] += 1.0
    return bbox


def crop_image_and_annotations(database_dir, image_path, projected,
                               cropped_images_dir, crop_width, crop_height,
                               bbox_scale):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None

    bbox = landmark_bbox(projected, image)
    finite = np.isfinite(projected).all(axis=1)
    landmarks = np.asarray(projected[finite], dtype=np.float32)
    sample = CropBbox(
        crop_width,
        crop_height,
        bbox_scale,
        bbox=bbox,
    )({
        "img": image,
        "landmarks": landmarks,
    })

    cropped_projected = np.full(projected.shape, np.nan, dtype=np.float32)
    cropped_projected[finite] = sample["landmarks"]

    relative_path = image_path.relative_to(database_dir)
    destination = cropped_images_dir / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), sample["img"]):
        raise OSError("Could not write cropped image {}".format(destination))
    return cropped_projected


def create_annotation_file(database_dir, capture_dirs, envmap_mode,
                           output_path, cropped_images_dir=None,
                           crop_width=None, crop_height=None, bbox_scale=0.0,
                           total_records=None, progress_label="", crop_workers=1):
    if crop_workers <= 0:
        raise ValueError("Crop workers must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    camera_params_cache = {}
    image_count = 0
    skipped_missing_keypoints = 0
    skipped_missing_camera = 0
    processed_records = 0
    start_time = time.monotonic()
    if total_records is None:
        total_records = count_image_records(capture_dirs, envmap_mode)
    if progress_label:
        print_generation_progress(progress_label, 0, total_records, start_time)

    records = iter(image_records(capture_dirs, envmap_mode))
    batch_size = max(crop_workers * 2, 1) if cropped_images_dir is not None else 500
    executor = (
        ThreadPoolExecutor(max_workers=crop_workers)
        if cropped_images_dir is not None else None
    )
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            output.write("@;reinterhand\n")
            while True:
                batch = list(islice(records, batch_size))
                if not batch:
                    break

                prepared = []
                for capture_dir, camera_name, image_path in batch:
                    processed_records += 1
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

                    if cropped_images_dir is not None:
                        future = executor.submit(
                            crop_image_and_annotations,
                            database_dir,
                            image_path,
                            projected,
                            cropped_images_dir,
                            crop_width,
                            crop_height,
                            bbox_scale,
                        )
                        prepared.append((image_path, future))
                    else:
                        prepared.append((image_path, projected))

                for image_path, prepared_result in prepared:
                    annotation_projected = (
                        prepared_result.result()
                        if cropped_images_dir is not None
                        else prepared_result
                    )
                    if annotation_projected is None:
                        skipped_missing_keypoints += 1
                        continue
                    fields = [relative_image_path(database_dir, image_path)]
                    for point in annotation_projected:
                        fields.extend(
                            ("{:.3f}".format(float(point[0])), "{:.3f}".format(float(point[1])))
                        )
                    output.write(";".join(fields) + "\n")
                    image_count += 1

                if progress_label:
                    print_generation_progress(
                        progress_label,
                        processed_records,
                        total_records,
                        start_time,
                    )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    temporary_path.replace(output_path)
    if progress_label:
        print_generation_progress(progress_label, total_records, total_records, start_time)
        print()
    return image_count, skipped_missing_keypoints, skipped_missing_camera


def main():
    args = parse_options()
    if args.crop_workers <= 0:
        raise ValueError("Crop workers must be positive.")
    if args.cropped_images_dir and (
            args.crop_width <= 0 or args.crop_height <= 0):
        raise ValueError("Crop width and height must be positive.")
    if args.crop_bbox_scale < 0:
        raise ValueError("Crop bbox scale cannot be negative.")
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
    print("Counting images...")
    train_total = count_image_records(train_captures, args.envmap_mode)
    test_total = count_image_records(test_captures, args.envmap_mode)
    print("Found {} train and {} test images.".format(train_total, test_total))
    train_stats = create_annotation_file(
        database_dir,
        train_captures,
        args.envmap_mode,
        train_path,
        args.cropped_images_dir.resolve() if args.cropped_images_dir else None,
        args.crop_width,
        args.crop_height,
        args.crop_bbox_scale,
        train_total,
        "Train",
        args.crop_workers,
    )
    test_stats = create_annotation_file(
        database_dir,
        test_captures,
        args.envmap_mode,
        test_path,
        args.cropped_images_dir.resolve() if args.cropped_images_dir else None,
        args.crop_width,
        args.crop_height,
        args.crop_bbox_scale,
        test_total,
        "Test",
        args.crop_workers,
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
