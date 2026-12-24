#!/usr/bin/python
# -*- coding: UTF-8 -*-
__author__ = 'Roberto Valle'
__email__ = 'roberto.valle@upm.es'

import cv2
import numpy as np
import os
import random
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from src.transformations import Illumination, CropBbox, ImgPermute, Heatmaps, RandomAffineComposed, RandomGaussianBlur


@contextmanager
def suppress_native_stderr():
    """Temporarily hide diagnostics written directly to stderr by image codecs."""
    try:
        saved_stderr = os.dup(2)
    except OSError:
        yield
        return

    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        os.close(devnull)


def read_image_silently(filepath):
    with suppress_native_stderr():
        return cv2.imread(filepath, cv2.IMREAD_COLOR)


class Mode(Enum):
    TRAIN = 'train'
    VALID = 'valid'
    TEST = 'test'


class Regressor(Enum):
    ENCODER = 'encoder'
    UNET = 'unet'


class Backbone(Enum):
    RESNET18 = 'resnet18'
    RESNET34 = 'resnet34'
    RESNET50 = 'resnet50'
    RESNET101 = 'resnet101'
    RESNET152 = 'resnet152'
    EFFICIENTNETB0 = 'efficientnet-b0'
    EFFICIENTNETB1 = 'efficientnet-b1'
    EFFICIENTNETB2 = 'efficientnet-b2'
    EFFICIENTNETB3 = 'efficientnet-b3'
    EFFICIENTNETB4 = 'efficientnet-b4'
    EFFICIENTNETB5 = 'efficientnet-b5'
    EFFICIENTNETB6 = 'efficientnet-b6'
    EFFICIENTNETB7 = 'efficientnet-b7'
    VIT = 'vit'


class ReInterHandDataset(Dataset):
    """
    Create a dataset class for our face landmarks data sets.
    """
    def __init__(self, anns, indices, regressor, width, height, mode: Mode,
                 row_indices=None, database_dir=None, preload_images=0,
                 dataset_fraction=None, train_fraction=None, random_seed=1):
        self.regressor = regressor
        self.indices = indices
        self.width = width
        self.height = height
        self.mode = mode
        self.row_indices = None
        self.annotation_file = None
        self.database_dir = Path(database_dir) if database_dir else None
        self.row_offsets = None
        self.preload_images_limit = max(0, preload_images)
        self.preloaded_images = {}

        if isinstance(anns, (str, Path)):
            self.annotation_file = Path(anns)
            self.row_offsets = self._read_row_offsets()
            all_indices = list(range(len(self.row_offsets)))
            fraction = dataset_fraction if dataset_fraction is not None else train_fraction
            if fraction is not None:
                if row_indices is not None:
                    raise ValueError(
                        'row_indices cannot be combined with dataset_fraction'
                    )
                try:
                    fraction = float(fraction)
                except (TypeError, ValueError) as error:
                    raise ValueError('dataset_fraction must be numeric') from error
                if not 0.0 < fraction <= 1.0:
                    raise ValueError('dataset_fraction must be greater than 0 and at most 1')

                shuffled_indices = all_indices.copy()
                random.Random(random_seed).shuffle(shuffled_indices)
                training_count = int(len(shuffled_indices) * fraction)
                if fraction < 1.0:
                    training_count = max(1, training_count)
                    training_count = min(training_count, len(shuffled_indices) - 1)
                if mode is Mode.TRAIN:
                    self.row_indices = shuffled_indices[:training_count]
                elif mode is Mode.VALID:
                    self.row_indices = shuffled_indices[training_count:]
                else:
                    self.row_indices = all_indices
            else:
                self.row_indices = (
                    all_indices if row_indices is None else list(row_indices)
                )
            if self.preload_images_limit > 0:
                self._preload_images(self.preload_images_limit)
            return

        # Set data information
        self.img_indices, self.obj_indices, self.filepaths, self.bboxes, self.landmarks, self.masks = [], [], [], [], [], []
        for ann in anns:
            for img_idx, img_ann in enumerate(ann.images):
                for obj_idx, obj_ann in enumerate(img_ann.objects):
                    self.img_indices.append(img_idx)
                    self.obj_indices.append(obj_idx)
                    self.filepaths.append(img_ann.filename)
                    self.bboxes.append(np.array(obj_ann.bb, dtype=np.float32))
                    # Sort landmarks using self.indices order
                    if mode != Mode.TEST:
                        indices, landmarks = zip(*[(lnd.label, lnd.pos) for lnds in [landmarks for lps in obj_ann.landmarks.values() for landmarks in lps.values()] for lnd in lnds])
                        lnds = np.zeros((len(self.indices), 2), dtype=np.float32)
                        mask = np.zeros(len(self.indices), dtype=np.float32)
                        for i, idx in enumerate(self.indices):
                            if idx in indices:
                                lnds[i] = landmarks[indices.index(idx)]
                                mask[i] = 1.0
                        self.landmarks.append(lnds)
                        self.masks.append(mask)
                    else:
                        self.landmarks.append(np.array([]))
                        self.masks.append(np.array([]))

    def _read_row_offsets(self):
        offsets = []
        with self.annotation_file.open('rb') as annotation_file:
            for line in annotation_file:
                if not line.strip():
                    continue
                if line.startswith(b'@;'):
                    continue
                offsets.append(annotation_file.tell() - len(line))
        return offsets

    def _preload_images(self, requested_count):
        database_dir = self.database_dir or Path('/home10TB2/ReInterhand')
        corrupt_count = 0
        preload_width = int(self.width * 1.3)
        preload_height = int(self.height * 1.3)

        with self.annotation_file.open('rb') as annotation_file:
            for dataset_index in self.row_indices:
                if len(self.preloaded_images) >= requested_count:
                    break
                row_offset = self.row_offsets[dataset_index]
                annotation_file.seek(row_offset)
                line = annotation_file.readline().decode('utf-8')
                fields = line.strip().split(';')
                if not fields:
                    continue

                image_path = database_dir / fields[0]
                image_key = str(image_path)
                if image_key in self.preloaded_images:
                    continue

                image = read_image_silently(image_key)
                if image is None or image.size == 0:
                    corrupt_count += 1
                    continue

                try:
                    coordinates = np.asarray(fields[1:], dtype=np.float32).reshape(-1, 2)
                    if coordinates.shape != (len(self.indices), 2):
                        continue
                    landmarks_bbox = self._landmarks_bbox(
                        coordinates,
                        np.ones(len(coordinates), dtype=np.float32),
                        (0, 0, image.shape[1], image.shape[0]),
                    )
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    preload_sample = {
                        'img': rgb_image,
                        'landmarks': coordinates.copy(),
                    }
                    preload_sample = CropBbox(
                        preload_width,
                        preload_height,
                        0.3,
                        bbox=landmarks_bbox,
                    )(preload_sample)
                    self.preloaded_images[image_key] = {
                        'image': preload_sample['img'],
                        'landmarks': preload_sample['landmarks'],
                        'bbox': np.array(
                            [0, 0, preload_width, preload_height],
                            dtype=np.float32,
                        ),
                    }
                except (ValueError, cv2.error):
                    corrupt_count += 1
                    continue

        decoded_bytes = sum(
            entry.nbytes if isinstance(entry, np.ndarray)
            else entry['image'].nbytes
            for entry in self.preloaded_images.values()
        )
        print(
            'ReInterHand preload: {} images, {:.2f} GiB; '
            '{} inspected rows skipped as unreadable'.format(
                len(self.preloaded_images),
                decoded_bytes / (1024 ** 3),
                corrupt_count,
            )
        )

    def _get_image(self, filepath):
        image_key = str(filepath)
        image = self.preloaded_images.get(image_key)

        # A cache entry should never normally contain None/empty data, but
        # removing it keeps the cache safe if a file or shared dataset object
        # becomes invalid at runtime.
        if isinstance(image, np.ndarray) and image.size == 0:
            del self.preloaded_images[image_key]
            image = None
        if isinstance(image, dict) and (
                'image' not in image or getattr(image['image'], 'size', 0) == 0):
            del self.preloaded_images[image_key]
            image = None

        if image is None:
            image = read_image_silently(filepath)
            if image is None or image.size == 0:
                self.preloaded_images.pop(image_key, None)
                return None

            if self.preload_images_limit > 0:
                if len(self.preloaded_images) >= self.preload_images_limit:
                    cached_key = random.choice(tuple(self.preloaded_images))
                    self.unload_preloaded_image(cached_key)
                self.preloaded_images[image_key] = image

        return image

    def unload_preloaded_image(self, filepath):
        """Release a preloaded decoded image and return whether it was cached."""
        return self.preloaded_images.pop(str(filepath), None) is not None

    def _landmarks_bbox(self, landmarks, mask, fallback_bbox):
        landmarks = np.asarray(landmarks, dtype=np.float32)
        mask = np.asarray(mask, dtype=np.float32)
        if landmarks.size == 0 or landmarks.ndim != 2 or landmarks.shape[1] != 2:
            return np.asarray(fallback_bbox, dtype=np.float32)

        if mask.size == landmarks.shape[0]:
            valid = mask.astype(bool)
        else:
            valid = np.ones(landmarks.shape[0], dtype=bool)
        valid &= np.isfinite(landmarks).all(axis=1)
        if not np.any(valid):
            return np.asarray(fallback_bbox, dtype=np.float32)

        visible_landmarks = landmarks[valid]
        return np.array([
            visible_landmarks[:, 0].min(),
            visible_landmarks[:, 1].min(),
            visible_landmarks[:, 0].max(),
            visible_landmarks[:, 1].max(),
        ], dtype=np.float32)

    def _build_annotation(self, line):
        from PIL import Image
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

        fields = line.strip().split(';')
        if len(fields) != 85:
            raise ValueError(
                'Expected 85 ReInterHand annotation fields, got {}'.format(
                    len(fields)
                )
            )
        database_dir = self.database_dir or Path('/home10TB2/ReInterhand')
        image_path = database_dir / fields[0]
        if not image_path.is_file():
            raise FileNotFoundError('ReInterHand image does not exist: {}'.format(image_path))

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
        with suppress_native_stderr():
            width, height = Image.open(image_path).size
        sequence = GenericVideo()
        framework_image = GenericImage(str(image_path))
        framework_image.tile = np.array([0, 0, width, height])
        person = PersonObject()
        person.bb = (0, 0, width, height)
        coordinates = fields[1:]
        for label, (part, coordinate_index) in enumerate(
                zip(right_parts + left_parts, range(0, len(coordinates), 2))):
            person.add_landmark(
                GenericLandmark(
                    label,
                    part,
                    (float(coordinates[coordinate_index]),
                     float(coordinates[coordinate_index + 1]),
                     ),
                    True,
                ),
                lps[type(part)],
            )
        framework_image.add_object(person)
        sequence.add_image(framework_image)
        return sequence

    def __len__(self):
        if self.row_indices is not None:
            return len(self.row_indices)
        return len(self.filepaths)

    def __getitem__(self, idx):
        if self.annotation_file is not None:
            last_error = None
            for attempt in range(len(self.row_indices)):
                dataset_index = (idx + attempt) % len(self.row_indices)
                row_index = self.row_indices[dataset_index]
                try:
                    with self.annotation_file.open('rb') as annotation_file:
                        annotation_file.seek(self.row_offsets[row_index])
                        line = annotation_file.readline().decode('utf-8')
                    ann = self._build_annotation(line)
                    img_ann = ann.images[0]
                    obj_ann = img_ann.objects[0]
                    filepath = img_ann.filename
                    bbox = np.array(obj_ann.bb, dtype=np.float32)
                    landmark_map = {
                        landmark.label: landmark.pos
                        for landmarks_by_part in obj_ann.landmarks.values()
                        for landmarks in landmarks_by_part.values()
                        for landmark in landmarks
                    }
                    landmarks = np.zeros((len(self.indices), 2), dtype=np.float32)
                    mask = np.zeros(len(self.indices), dtype=np.float32)
                    for i, landmark_index in enumerate(self.indices):
                        if landmark_index in landmark_map:
                            landmarks[i] = landmark_map[landmark_index]
                            mask[i] = 1.0

                    cached_image = self._get_image(filepath)
                    if isinstance(cached_image, dict):
                        image = cached_image['image']
                        landmarks = cached_image['landmarks'].copy()
                        mask = np.ones(len(landmarks), dtype=np.float32)
                        bbox = cached_image['bbox'].copy()
                        image_is_preloaded = True
                    else:
                        image = cached_image
                        bbox = self._landmarks_bbox(landmarks, mask, bbox)
                        image_is_preloaded = False
                    if image is None or image.size == 0:
                        raise OSError(
                            'Could not decode image for annotation row {}: {}'.format(
                                row_index + 1, filepath
                            )
                        )
                    break
                except (OSError, IOError, ValueError, IndexError, cv2.error) as error:
                    last_error = error
                    # import sys
                    # print(
                    #     'Skipping unreadable ReInterHand sample '
                    #     '(row {}, dataset index {}): {}'.format(
                    #         row_index + 1, dataset_index, error
                    #     ),
                    #     file=sys.stderr,
                    # )
            else:
                raise RuntimeError(
                    'No readable ReInterHand samples remain in this dataset'
                ) from last_error
        else:
            filepath = self.filepaths[idx]
            bbox = self.bboxes[idx]
            landmarks = self.landmarks[idx]
            mask = self.masks[idx] if self.mode != Mode.TEST else np.zeros(len(self.indices), dtype=np.float32)
            cached_image = self._get_image(filepath)
            if isinstance(cached_image, dict):
                image = cached_image['image']
                landmarks = cached_image['landmarks'].copy()
                mask = np.ones(len(landmarks), dtype=np.float32)
                bbox = cached_image['bbox'].copy()
                image_is_preloaded = True
            else:
                image = cached_image
                bbox = self._landmarks_bbox(landmarks, mask, bbox)
                image_is_preloaded = False
            if image is None or image.size == 0:
                raise OSError('Could not decode image: {}'.format(filepath))

        # Load image
        # This is memory efficient because all the images are not stored in the memory at once but read as required
        if not image_is_preloaded:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        sample = {'filepath': filepath,
                  'img': image,
                  'idx_img': 0,
                  'idx_obj': 0,
                  'bbox': bbox,
                  'landmarks': landmarks,
                  'mask': mask}

        # Composes several transforms together
        if self.mode is Mode.TRAIN:
            ops = []
            if not image_is_preloaded:
                ops.append(CropBbox(
                    int(self.width * 1.3),
                    int(self.height * 1.3),
                    0.3,
                    bbox=bbox,
                ))
            ops.extend([
                Illumination((0.1, 0.2, 0.2)),
                RandomAffineComposed(max_scale=0.3, p_scale=0.5, max_angle=60, p_rot=0.5, p_trans=0.5),
                RandomGaussianBlur(max_sigma=2.0, p=0.3),
                CropBbox(
                    self.width,
                    self.height,
                    0.0,
                    bbox=(0, 0, int(self.width * 1.3), int(self.height * 1.3)),
                ),
                ImgPermute(),
            ])

            if self.regressor is Regressor.UNET:
                ops.append(Heatmaps(3.0))

        elif self.mode == Mode.VALID:
            if image_is_preloaded:
                ops = [
                    CropBbox(
                        self.width,
                        self.height,
                        0.0,
                        bbox=(0, 0, int(self.width * 1.3), int(self.height * 1.3)),
                    ),
                    ImgPermute(),
                ]
            else:
                ops = [CropBbox(self.width, self.height, 0.0, bbox=bbox), ImgPermute()]
            if self.regressor is Regressor.UNET:
                ops.append(Heatmaps(3.0))

        else:
            if image_is_preloaded:
                ops = [
                    CropBbox(
                        self.width,
                        self.height,
                        0.0,
                        bbox=(0, 0, int(self.width * 1.3), int(self.height * 1.3)),
                    ),
                    ImgPermute(),
                ]
            else:
                ops = [CropBbox(self.width, self.height, 0.0, bbox=bbox), ImgPermute()]

        sample = transforms.Compose(ops)(sample)

        # Normalize landmarks between [0,1]
        if self.mode != Mode.TEST and sample['landmarks'].size > 0:
            sample['landmarks'][:, 0] /= float(self.width)
            sample['landmarks'][:, 1] /= float(self.height)

        return sample
