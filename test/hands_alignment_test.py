#!/usr/bin/python
# -*- coding: UTF-8 -*-
__author__ = 'Roberto Valle'
__email__ = 'roberto.valle@upm.es'

import os
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hands_alignment.src.hands_alignment import HandsAlignment
from pcr_framework.src import annotations as _framework_annotations

if hasattr(_framework_annotations, 'GenericGroup'):
    GenericGroup = _framework_annotations.GenericGroup
else:
    class GenericGroup:
        def __init__(self):
            self.images = []

        def add_image(self, image):
            self.images.append(image)

        def clear(self):
            self.images.clear()
import cv2
import json
import copy
import argparse
import numpy as np
import importlib.util
import torch
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import euclidean_distances
from tqdm import tqdm
from scipy.spatial.transform import Rotation
from pcr_framework.src.constants import Modes
from pcr_framework.src.composite import Composite
from pcr_framework.src.categories import Category as Oi
from pcr_framework.src.annotations import GenericVideo, GenericImage, PersonObject, GenericLandmark, GenericCategory
from pcr_framework.src.viewer import Viewer
from pcr_framework.src.utils import load_geoimage
from pcr_framework.regression.alignment.landmarks import lps
from torch.utils.data import DataLoader
from src.utils import (
    draw_landmarks,
    heatmaps_to_argmax_coordinates,
    heatmaps_to_expected_coordinates,
)
from src.reinterhand_dataset import (
    Mode,
    Regressor,
    ReInterHandDataset,
)
image_extensions = ('bmp', 'jpg', 'jpeg', 'png', 'tif', 'tiff')
video_extensions = ('mp4', 'avi', 'mkv')


def parse_options():
    """
    Parse options from command line.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-data', '-d', dest='input_data', required=False, default='',
                        help='Input as image, directory, camera or video file.')
    parser.add_argument('--show-viewer', '-v', dest='show_viewer', action="store_true",
                        help='Show results visually.')
    parser.add_argument('--save-image', '-i', dest='save_image', action="store_true",
                        help='Save processed images.')
    parser.add_argument('--experiment',
                        help='Experiment subdirectory under hands_alignment/experiments.')
    parser.add_argument('--experiment-config',
                        help='Path to an experiment config JSON file.')
    parser.add_argument('--anns-file',
                        help='Test annotation file used with --metrics.')
    parser.add_argument('--dataset',
                        help='Dataset adapter used by --metrics (default: experiment database).')
    parser.add_argument(
        '--heatmap-coordinates',
        choices=('argmax', 'expected'),
        default='expected',
        help='Heatmap-to-landmark decoding method.',
    )
    parser.add_argument('--metrics-output-dir',
                        default='output/metrics_test_images',
                        help='Directory for metric visualizations.')
    parser.add_argument(
        '--max-images-to-save',
        type=int,
        default=100,
        help='Maximum number of metric visualization images to save (0 disables image saving).',
    )
    parser.add_argument('--metrics', action='store_true',
                        help='Compute EPE and PCK for a test annotation file.')
    args, unknown = parser.parse_known_args()
    if not args.experiment and not args.experiment_config:
        parser.error('one of --experiment or --experiment-config is required')
    if args.experiment and args.experiment_config:
        parser.error('--experiment and --experiment-config are mutually exclusive')
    experiment_args = (
        ['--experiment', args.experiment]
        if args.experiment
        else ['--experiment-config', args.experiment_config]
    )
    print(parser.format_usage())
    input_data = args.input_data
    show_viewer = args.show_viewer
    save_image = args.save_image
    if args.metrics and not args.anns_file:
        parser.error('--metrics requires --anns-file')
    if args.max_images_to_save < 0:
        parser.error('--max-images-to-save must be non-negative')
    return (
        experiment_args + unknown,
        input_data,
        show_viewer,
        save_image,
        args.anns_file,
        args.metrics,
        args.dataset,
        args.metrics_output_dir,
        args.heatmap_coordinates,
        args.max_images_to_save,
    )


class MetricDatasetAdapter:
    def load_ground_truth(self, annotations_file, database_dir):
        raise NotImplementedError

    def load_image_names(self, annotations_file, database_dir):
        raise NotImplementedError

    def create_dataset(self, annotations_file, hands_alignment, database_dir,
                       is_pre_cropped):
        raise NotImplementedError

    def pck_thresholds(self, ground_truth, alpha):
        raise NotImplementedError


class ReInterHandMetricAdapter(MetricDatasetAdapter):
    @staticmethod
    def _annotation_rows(annotations_file):
        with open(annotations_file, 'r', encoding='utf-8') as annotations:
            for line in annotations:
                line = line.strip()
                if not line or line.startswith('@'):
                    continue
                fields = line.split(';')
                if len(fields) != 85:
                    raise ValueError(
                        'Expected 85 ReInterHand annotation fields, got {}'.format(
                            len(fields)
                        )
                    )
                yield fields

    def load_ground_truth(self, annotations_file, database_dir):
        ground_truth = {}
        for fields in self._annotation_rows(annotations_file):
            image_path = str((database_dir / fields[0]).resolve())
            coordinates = np.asarray(
                fields[1:], dtype=np.float32
            ).reshape(-1, 2)
            ground_truth[image_path] = coordinates
        return ground_truth

    def load_image_names(self, annotations_file, database_dir):
        return {
            str((database_dir / fields[0]).resolve()):
            fields[0]
            for fields in self._annotation_rows(annotations_file)
        }

    def create_dataset(self, annotations_file, hands_alignment, database_dir,
                       is_pre_cropped):
        return ReInterHandDataset(
            annotations_file,
            hands_alignment.indices,
            hands_alignment.regressor,
            hands_alignment.width,
            hands_alignment.height,
            Mode.TEST,
            database_dir=str(database_dir),
            is_pre_cropped=is_pre_cropped,
        )

    def pck_thresholds(self, ground_truth, alpha):
        right_width = float(np.ptp(ground_truth[:21, 0]))
        left_width = float(np.ptp(ground_truth[21:, 0]))
        return right_width * alpha, left_width * alpha


METRIC_DATASET_ADAPTERS = {
    'reinterhand': ReInterHandMetricAdapter(),
}


def register_metric_dataset_adapter(name, adapter):
    if not isinstance(adapter, MetricDatasetAdapter):
        raise TypeError('Metrics adapter must inherit MetricDatasetAdapter')
    METRIC_DATASET_ADAPTERS[name.lower()] = adapter


def euclidean_distance(point_a, point_b):
    return float(np.linalg.norm(point_a - point_b))


def compute_pck(ground_truth, predictions, thresholds):
    correct = 0
    for index, (gt_point, pred_point) in enumerate(zip(
            ground_truth, predictions)):
        threshold = thresholds[0 if index < 21 else 1]
        correct += euclidean_distance(gt_point, pred_point) < threshold
    return correct / len(ground_truth) * 100.0


def save_metric_visualization(filepath, predictions, epe, pck, output_dir):
    image = cv2.imread(str(Path(filepath).resolve()), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError('Could not decode test image: {}'.format(filepath))

    height, width = image.shape[:2]
    predictions = np.asarray(predictions, dtype=np.float32).copy()

    draw_landmarks(image, predictions)

    text = 'EPE: {:.2f}  PCK: {:.2f}%'.format(epe, pck)
    cv2.putText(
        image,
        text,
        (max(2, width // 100), max(15, height // 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.35, min(width, height) / 700),
        (255, 255, 255),
        max(1, min(width, height) // 300),
        cv2.LINE_AA,
    )

    source = Path(filepath)
    filename = '{}_EPE_{:.2f}_PCK_{:.2f}{}'.format(
        source.stem,
        epe,
        pck,
        source.suffix,
    )
    destination = Path(output_dir) / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise OSError('Could not save metric visualization: {}'.format(destination))


def save_epe_boxplot(epe_values, output_dir):
    figure, axis = plt.subplots()
    axis.boxplot(epe_values, vert=True, patch_artist=True)
    axis.set_title('EPE distribution')
    axis.set_ylabel('EPE')
    axis.set_xticklabels(['Test'])
    figure.tight_layout()
    destination = Path(output_dir) / 'epe_boxplot.eps'
    figure.savefig(destination, format='eps')
    plt.close(figure)


def run_dataset_metrics(hands_alignment, annotations_file, dataset_name,
                        output_dir, coordinate_method, max_images_to_save):
    if hands_alignment.regressor is not Regressor.UNET:
        raise ValueError('EPE/PCK metrics are currently available for UNET only')

    try:
        adapter = METRIC_DATASET_ADAPTERS[dataset_name.lower()]
    except KeyError as error:
        available = ', '.join(sorted(METRIC_DATASET_ADAPTERS))
        raise ValueError(
            "No metrics adapter registered for dataset '{}'. Available: {}".format(
                dataset_name, available
            )
        ) from error

    data_config = hands_alignment.experiment_config['data']
    database_dir = Path(
        data_config.get('database_dir') or '/home10TB2/ReInterhand'
    )
    database_dir = database_dir.resolve()
    is_pre_cropped = data_config.get('is_pre_cropped', False)
    ground_truth_by_image = adapter.load_ground_truth(
        annotations_file,
        database_dir,
    )
    image_names_by_path = adapter.load_image_names(
        annotations_file,
        database_dir,
    )

    dataset = adapter.create_dataset(
        annotations_file,
        hands_alignment,
        database_dir,
        is_pre_cropped,
    )
    num_workers = data_config['num_workers']
    persistent_workers = data_config.get('persistent_workers', False)
    dataloader_options = (
        {
            'persistent_workers': persistent_workers,
            'prefetch_factor': data_config['prefetch_factor'],
        }
        if num_workers > 0 else {}
    )
    dataloader = DataLoader(
        dataset,
        batch_size=hands_alignment.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=data_config['pin_memory'],
        drop_last=False,
        **dataloader_options
    )

    hands_alignment.model.eval()
    epe_values = []
    pck_values = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / 'metrics.txt'
    metrics_file.write_text('', encoding='utf-8')
    progress = tqdm(
        total=len(dataset),
        desc='Testing images',
        unit='image',
    )
    saved_images = 0
    with torch.no_grad(), metrics_file.open('a', encoding='utf-8') as metrics:
        for batch in dataloader:
            outputs = hands_alignment.model(
                batch['img'].float().to(hands_alignment.device)
            )
            heatmaps = outputs.cpu().numpy()
            if is_pre_cropped:
                batch_bbox_enlarged = None
            else:
                batch_bbox_enlarged = batch['bbox_enlarged'].cpu().numpy()

            for sample_index, (sample_heatmaps, filepath) in enumerate(
                    zip(heatmaps, batch['filepath'])):
                coordinate_converter = (
                    heatmaps_to_argmax_coordinates
                    if coordinate_method == 'argmax'
                    else heatmaps_to_expected_coordinates
                )
                predictions = coordinate_converter(
                    sample_heatmaps,
                    hands_alignment.width,
                    hands_alignment.height,
                )
                if is_pre_cropped:
                    input_image = cv2.imread(
                        str(Path(filepath).resolve()),
                        cv2.IMREAD_COLOR,
                    )
                    if input_image is None:
                        raise OSError(
                            'Could not decode test image: {}'.format(filepath)
                        )
                    input_height, input_width = input_image.shape[:2]
                    predictions *= np.array([
                        input_width / hands_alignment.width,
                        input_height / hands_alignment.height,
                    ], dtype=np.float32)
                elif batch_bbox_enlarged is not None:
                    bbox_enlarged = batch_bbox_enlarged[sample_index]
                    bbox_width = bbox_enlarged[2] - bbox_enlarged[0]
                    bbox_height = bbox_enlarged[3] - bbox_enlarged[1]
                    scale = np.array([
                        hands_alignment.width / bbox_width,
                        hands_alignment.height / bbox_height,
                    ])
                    predictions = predictions / scale + bbox_enlarged[:2]

                ground_truth = ground_truth_by_image[str(Path(filepath).resolve())]
                distances = euclidean_distances(
                    ground_truth,
                    predictions,
                ).diagonal()
                epe = float(distances.mean())
                pck = compute_pck(
                    ground_truth,
                    predictions,
                    adapter.pck_thresholds(ground_truth, 0.2),
                )
                epe_values.append(epe)
                pck_values.append(pck)
                if saved_images < max_images_to_save:
                    save_metric_visualization(
                        filepath,
                        predictions,
                        epe,
                        pck,
                        output_dir,
                    )
                    saved_images += 1
                metrics.write('{}\t{:.6f}\t{:.6f}\n'.format(
                    image_names_by_path[str(Path(filepath).resolve())],
                    epe,
                    pck,
                ))
                progress.update(1)
    progress.close()

    if not epe_values:
        raise RuntimeError('No test samples were evaluated')
    save_epe_boxplot(epe_values, output_dir)
    average_epe = float(np.mean(epe_values))
    average_pck = float(np.mean(pck_values))
    statistics_file = output_dir / 'statistics.txt'
    statistics_file.write_text(
        'Average EPE: {:.6f}\nAverage PCK: {:.6f}%\n'.format(
            average_epe,
            average_pck,
        ),
        encoding='utf-8',
    )
    print('EPE medio: {:.2f}'.format(average_epe))
    print('PCK medio: {:.2f}'.format(average_pck))


def process_frame(composite, filename, show_viewer, save_image, viewer, delay, dirname):
    """
    Process frame and show results.
    """
    # Read annotations
    ann, pred = GenericGroup(), GenericGroup()
    img_ann = GenericImage(filename)
    img, _ = load_geoimage(img_ann.filename)
    img_ann.tile = np.array([0, 0, img.shape[1], img.shape[0]])
    pred.add_image(copy.deepcopy(img_ann))
    ifs = os.path.splitext(filename)[0]+'.json'
    if os.path.exists(ifs):
        mapping = json.load(open(ifs))['mapping'][0]
        for line in json.load(open(ifs))['annotations']:
            obj = PersonObject()
            x, y, w, h = line['bbox']
            obj.bb = (x, y, x+w, y+h)
            obj.add_category(GenericCategory(label=Oi.FACE))
            pred.images[-1].add_object(copy.deepcopy(obj))
            for lnd in line['landmarks']:
                name = list(mapping.keys())[next((ids for ids, xs in enumerate(mapping.values()) for x in xs if x == lnd['label']), None)]
                lp = next((elem for part in lps.keys() for elem in part if elem.value == name), None)
                obj.add_landmark(GenericLandmark(lnd['label'], lp, lnd['pos'], lnd['visible'], lnd['confidence']), lps[type(lp)])
            img_ann.add_object(obj)
    ann.add_image(img_ann)

    # Process frame and show results
    ticks = cv2.getTickCount()
    composite.process(ann, pred)
    ticks = cv2.getTickCount() - ticks

    if show_viewer:
        for img_pred in pred.images:
            viewer.set_image(img_pred)
        composite.show(viewer, ann, pred)
        fps = 'FPS = ' + "{0:.3f}".format(cv2.getTickFrequency() / ticks)
        viewer.text(pred.images[0], fps, (20, np.shape(viewer.get_image(pred.images[0]))[0] - 20), 0.5, (0, 255, 0))
        viewer.show(delay, as_video=False)
        
    if save_image:
        for img_pred in pred.images:
            viewer.set_image(img_pred)
        composite.show(viewer, ann, pred)
        viewer.save(dirname, as_video=False, format='tif')
        composite.save(dirname, pred)


def main():
    """
    Hands alignment test script.
    """
    (
        unknown,
        input_data,
        show_viewer,
        save_image,
        annotations_file,
        compute_metrics,
        dataset_name,
        metrics_output_dir,
        heatmap_coordinates,
        max_images_to_save,
    ) = parse_options()

    # Determine if we get the images from a camera, video or directory
    process_image, process_directory, process_video = False, False, False
    if compute_metrics:
        process_image = process_directory = process_video = False
    elif os.path.isfile(input_data):
        if input_data.lower().endswith(image_extensions):
            print('Processing an image file ...')
            process_image = True
        elif input_data.lower().endswith(video_extensions):
            print('Processing from a video file ...')
            process_video = True
            capture = cv2.VideoCapture(input_data)
            if not capture.isOpened():
                raise ValueError('Could not grab images from video')
        else:
            raise ValueError('Unknown input file extension')
    else:
        if os.path.isdir(input_data):
            print('Processing a directory ...')
            process_directory = True
        else:
            print('Processing from camera ...')
            process_video = True
            capture = cv2.VideoCapture(0)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not capture.isOpened():
                raise ValueError('Could not grab images from camera')

    # Load vision components
    composite = Composite()
    sa = HandsAlignment('')
    composite.add(sa)
    composite.parse_options(unknown)
    composite.load(Modes.TEST)
    if compute_metrics:
        selected_dataset = dataset_name or sa.database
        run_dataset_metrics(
            sa,
            annotations_file,
            selected_dataset,
            metrics_output_dir,
            heatmap_coordinates,
            max_images_to_save,
        )
        print('End of hands_alignment_test')
        return

    spec = importlib.util.find_spec('pcr_framework')
    output_path = os.path.join('pcr_framework' if spec is None else os.path.dirname(spec.origin), 'output')
    viewer = Viewer('hands_alignment_test')
    dirname = os.path.join(output_path, 'images/')
    Path(dirname).mkdir(parents=True, exist_ok=True)

    # Process frame and show results
    if process_image:
        process_frame(composite, input_data, show_viewer, save_image, viewer, 0, dirname)
    elif process_directory:
        for filename in os.listdir(input_data):
            filename = input_data + '/' + filename
            if not filename.lower().endswith(image_extensions):
                continue
            process_frame(composite, filename, show_viewer, save_image, viewer, 0, dirname)
    elif process_video:
        idx = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            # Save camera frame into disk to continue processing
            filename = dirname + str(idx).zfill(5) + '.png'
            cv2.imwrite(filename, frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            idx += 1
            process_frame(composite, filename, show_viewer, save_image, viewer, 1, dirname)
        capture.release()
    print('End of hands_alignment_test')


if __name__ == '__main__':
    main()
