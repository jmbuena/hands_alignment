#!/usr/bin/env python3

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np


HAND_CONNECTIONS = [
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
]


def parse_options():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize ReInterHand annotation files through "
            "hands_alignment/src/reinterhand_dataset.py."
        )
    )
    parser.add_argument(
        "--annotations", "-a",
        help=(
            "Annotation file, or 'train'/'test' "
            "(default: train)."
        ),
        default="train",
    )
    parser.add_argument(
        "--database-dir",
        type=Path,
        default=Path("/home10TB2/ReInterhand"),
    )
    parser.add_argument(
        "--save-dir", "-o", type=Path,
        help="Directory in which annotated images are saved.",
    )
    parser.add_argument(
        "--save-n", type=int, default=None,
        help="Save the first N displayed samples (default: 0).",
    )
    parser.add_argument(
        "--n", type=int, default=10,
        help="Number of annotation rows to visualize (default: 10).",
    )
    parser.add_argument("--seed", type=int, default=None)
    display = parser.add_mutually_exclusive_group()
    display.add_argument(
        "--interactive", dest="interactive", action="store_true",
        help="Show an OpenCV window (default).",
    )
    display.add_argument(
        "--no-interactive", dest="interactive", action="store_false",
    )
    parser.set_defaults(interactive=True)
    return parser.parse_args()


def resolve_annotations_path(value):
    if value.lower() in ("train", "test"):
        script_dir = Path(__file__).resolve().parent
        return script_dir / "reinterhand_{}_annotations.txt".format(value.lower())
    return Path(value)


def reservoir_lines(path, count, rng):
    reservoir = []
    seen = 0
    with path.open("r", encoding="utf-8") as annotation_file:
        next(annotation_file, None)
        for line in annotation_file:
            line = line.strip()
            if not line:
                continue
            seen += 1
            if len(reservoir) < count:
                reservoir.append(line)
            else:
                replacement = rng.randrange(seen)
                if replacement < count:
                    reservoir[replacement] = line
    return reservoir


def reinterhand_annotation(image_path, projected):
    from pcr_framework.regression.alignment.landmarks import (
        HandLandmarkPart,
        lps,
    )
    from pcr_framework.src.annotations import (
        GenericImage,
        GenericLandmark,
        GenericVideo,
        PersonObject,
    )

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read {}".format(image_path))
    height, width = image.shape[:2]

    sequence = GenericVideo()
    framework_image = GenericImage(str(image_path))
    person = PersonObject()
    person.bb = (0, 0, width, height)

    right_parts = (
        [HandLandmarkPart.RWRIST]
        + [HandLandmarkPart.RTHUMB] * 4
        + [HandLandmarkPart.RINDEX] * 4
        + [HandLandmarkPart.RMIDDLE] * 4
        + [HandLandmarkPart.RRING] * 4
        + [HandLandmarkPart.RPINKY] * 4
    )
    left_parts = (
        [HandLandmarkPart.LWRIST]
        + [HandLandmarkPart.LTHUMB] * 4
        + [HandLandmarkPart.LINDEX] * 4
        + [HandLandmarkPart.LMIDDLE] * 4
        + [HandLandmarkPart.LRING] * 4
        + [HandLandmarkPart.LPINKY] * 4
    )
    for label, (point, part) in enumerate(
        zip(projected, right_parts + left_parts)
    ):
        person.add_landmark(
            GenericLandmark(
                label,
                part,
                tuple(float(value) for value in point),
                bool(np.isfinite(point).all()),
            ),
            lps[type(part)],
        )

    framework_image.add_object(person)
    sequence.add_image(framework_image)
    return sequence


def draw_landmarks(image, landmarks):
    for hand_offset, color in ((0, (0, 255, 0)), (21, (255, 0, 0))):
        for start, end in HAND_CONNECTIONS:
            p1 = landmarks[start + hand_offset]
            p2 = landmarks[end + hand_offset]
            if np.isfinite(p1).all() and np.isfinite(p2).all():
                cv2.line(
                    image,
                    (int(p1[0]), int(p1[1])),
                    (int(p2[0]), int(p2[1])),
                    color=color,
                    thickness=2,
                )
    for point in landmarks:
        if np.isfinite(point).all():
            cv2.circle(
                image, (int(point[0]), int(point[1])),
                3, (0, 0, 255), -1
            )


def save_name(relative_path, index):
    return "{:06d}_{}".format(index, relative_path.replace("/", "_"))


def main():
    args = parse_options()
    if args.n < 0:
        raise ValueError("--n must be non-negative")
    if args.save_n is not None and args.save_n < 0:
        raise ValueError("--save-n must be non-negative")

    database_dir = args.database_dir.resolve()
    if not database_dir.is_dir():
        raise NotADirectoryError(
            "ReInterHand database directory does not exist: {}".format(
                database_dir
            )
        )

    annotations_path = resolve_annotations_path(args.annotations)
    if not annotations_path.is_file():
        raise FileNotFoundError(
            "Annotations file does not exist: {}".format(annotations_path)
        )

    rng = random.Random(args.seed)
    lines = reservoir_lines(annotations_path, args.n, rng)

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.reinterhand_dataset import Mode, ReInterHandDataset, Regressor

    annotations = []
    relative_paths = []
    for line in lines:
        fields = line.split(";")
        if len(fields) != 85:
            print(
                "Skipping malformed annotation line with {} fields".format(
                    len(fields)
                )
            )
            continue
        coordinates = np.asarray(
            [float(value) for value in fields[1:]], dtype=np.float32
        )
        projected = coordinates.reshape(-1, 2)
        relative_path = fields[0]
        image_path = database_dir / relative_path
        if not image_path.is_file():
            print("Skipping missing image {}".format(image_path))
            continue
        annotations.append(reinterhand_annotation(image_path, projected))
        relative_paths.append(relative_path)

    if not annotations:
        raise RuntimeError("No selected annotation rows had usable images.")

    dataset = ReInterHandDataset(
        annotations,
        list(range(42)),
        Regressor.ENCODER,
        256,
        256,
        Mode.TRAIN,
    )

    save_n = args.save_n if args.save_n is not None else 0
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for dataset_index in range(len(dataset)):
        sample = dataset[dataset_index]
        image = (
            np.asarray(sample["img"], dtype=np.float32)
            .transpose(1, 2, 0)
            * 255.0
        ).clip(0, 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        landmarks = (
            np.asarray(sample["landmarks"], dtype=np.float32) * 256.0
        )
        draw_landmarks(image, landmarks)

        if args.save_dir is not None and saved < save_n:
            output_path = args.save_dir / save_name(
                relative_paths[dataset_index], dataset_index
            )
            cv2.imwrite(str(output_path), image)
            saved += 1

        if args.interactive:
            cv2.imshow("ReInterHand dataloader __getitem__", image)
            key = cv2.waitKey(0) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s") and args.save_dir is not None:
                output_path = args.save_dir / save_name(
                    relative_paths[dataset_index], dataset_index
                )
                cv2.imwrite(str(output_path), image)
                print("Saved {}".format(output_path))

    if args.interactive:
        cv2.destroyAllWindows()

    print(
        "Visualized {} of {} selected samples; saved {} image(s)".format(
            min(dataset_index + 1, len(dataset))
            if "dataset_index" in locals() else 0,
            len(dataset),
            saved,
        )
    )


if __name__ == "__main__":
    main()
