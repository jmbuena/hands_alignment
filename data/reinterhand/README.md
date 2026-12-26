# ReInterHand utilities

This directory contains utilities for generating ReInterHand annotation files
and visualizing them both directly and through the hands-alignment dataloader.

Run commands from `hands_alignment/` unless otherwise noted.

## 1. Create annotation files

`create_reinterhand_annotations_files.py` scans ReInterHand Mugsy captures,
projects 42 source joints into 42 2D landmarks (21 for each hand), and writes
the train/test annotation text files.

```bash
python3 data/reinterhand/create_reinterhand_annotations_files.py \
  --database-dir /path/to/ReInterhand
```

By default, the database is `/home10TB2/ReInterhand`, and files are written to
the directory containing the script:

- `reinterhand_train_annotations.txt`
- `reinterhand_test_annotations.txt`

Use `--output-dir DIRECTORY` to choose another output directory.

The script uses the three official ReInterHand Mugsy test captures by default.
For custom split filters, use either subject substrings or capture name/glob
patterns:

```bash
python3 data/reinterhand/create_reinterhand_annotations_files.py \
  --database-dir /path/to/ReInterhand \
  --train-subjects RNS217 \
  --test-captures "*--RNS217--*" \
  --output-dir /tmp/reinterhand-annotations
```

Useful options:

- `--envmap-mode {envmap_per_frame,envmap_per_segment}`: image layout to scan
  (default: `envmap_per_frame`).
- `--train-subjects SUBJECT [SUBJECT ...]`: subject substrings for train.
- `--test-subjects SUBJECT [SUBJECT ...]`: subject substrings for test.
- `--train-captures PATTERN [PATTERN ...]`: capture names or glob patterns for
  train.
- `--test-captures PATTERN [PATTERN ...]`: capture names or glob patterns for
  test.
- `--test-capture-ids CAPTURE [CAPTURE ...]`: alias for
  `--test-captures`.
- `--check-counts`: fail unless the generated train/test counts are 365940 and
  126640, respectively.

The script expects capture directories containing `Mugsy_cameras/cam_params.json`
and images under `Mugsy_cameras/<mode>/images/<camera>/`. Keypoints are read
from `keypoints_orig/keypoints_orig/`; if those files are unavailable,
`orig_fits/right/Keypoints` and `orig_fits/left/Keypoints` are also supported.
Temporary `.tmp` output files are replaced atomically after generation.
Before generation, the script counts candidate images and prints train/test
totals. During each split, it displays a terminal progress bar with elapsed
time and an estimated remaining time (ETA). Cropped-image generation is slower
than annotation-only generation, so its ETA is calculated from the current run
and may change as I/O and image encoding speed become known.

### Crop and resize images during annotation generation

Use `--cropped-images-dir` to optionally crop and resize source images while
generating the annotation files. The crop is based on the landmark bounding
box and uses `CropBbox` from `src/transformations.py`. A squared, optionally
scaled bounding box is transformed to the requested output size, and the
landmark coordinates are transformed together with the image.

```bash
python3 data/reinterhand/create_reinterhand_annotations_files.py \
  --database-dir /path/to/ReInterhand \
  --output-dir /path/to/annotations \
  --cropped-images-dir /path/to/ReInterhand_cropped \
  --crop-width 256 \
  --crop-height 256 \
  --crop-bbox-scale 0.0
```

Cropping options:

- `--cropped-images-dir, --crop-output-dir DIRECTORY`: destination root for
  cropped/resized images. When omitted, images are not exported.
- `--crop-width PIXELS`: output image width (default: 256).
- `--crop-height PIXELS`: output image height (default: 256).
- `--crop-bbox-scale SCALE`: padding added around the landmark box, expressed
  as a fraction of the squared box size (default: 0.0).
- `--crop-workers NUMBER`: number of parallel threads used for image reads,
  cropping/resizing, and image writes (default: the detected CPU count).

Both crop dimensions must be positive, the bbox scale cannot be negative, and
the worker count must be positive. Cropping is parallelized across bounded
batches, so higher worker counts can reduce elapsed time on systems with
sufficient CPU and storage bandwidth. As with other I/O-heavy operations,
speedup is not guaranteed to equal the number of threads because disk reads,
image encoding, codec/driver limits, and shared storage may dominate.

Images are written below the cropped-images root with the same relative paths
as in the original ReInterHand database. For example:

```text
/path/to/ReInterhand_cropped/<capture>/Mugsy_cameras/<mode>/images/<camera>/<frame>.jpg
```

The generated train/test annotation files use these original relative image
paths and contain the transformed pixel coordinates for the cropped images.
When using the exported images, point the dataset `database_dir` (or
`--images-dir` for visualization tools) at the cropped-images root. The
annotation output directory can be separate.

## 2. Visualize an annotation or results file

`visualize_hand_landmarks.py` (singular `hand` in the repository filename)
draws hand landmarks on randomly selected images and writes the resulting
images to disk.

To visualize a train annotation file:

```bash
python3 data/reinterhand/visualize_hand_landmarks.py \
  --db reinterhand \
  --mode train \
  --anns-file data/reinterhand/reinterhand_train_annotations.txt \
  --images-dir /path/to/ReInterhand \
  --output-dir data/reinterhand/visualized_train \
  --n 10
```

To visualize test/prediction results:

```bash
python3 data/reinterhand/visualize_hand_landmarks.py \
  --db reinterhand \
  --mode test \
  --results-file /path/to/results.txt \
  --images-dir /path/to/ReInterhand \
  --output-dir data/reinterhand/visualized_test \
  --n 10
```

Options:

- `--db {reinterhand,h2o}`: database format/prefix used for test results.
- `--anns-file`, `-a`: train annotation file.
- `--results-file`, `-r`: test results file.
- `--images-dir`, `-i`: image root. This option is required for both modes.
- `--output-dir`, `-o`: output directory.
- `--mode`, `-m {train,test}`: visualization mode.
- `--n`: number of randomly selected rows/images (default: 10).

For test mode, the script reads absolute image paths and fixed-position
ground-truth/predicted landmark fields from the results format. Its database
prefixes are currently hardcoded for a specific filesystem layout, so update
`prefixes` in the script when using a different installation path.

There is no file named `visualize_hands_landmarks.py` in this directory; the
repository script is `visualize_hand_landmarks.py`.

## 3. Visualize annotations through the hands-alignment dataloader

`visualize_dataloader_reinterhand.py` reads an annotation file, converts its
rows into PCR framework annotations, passes them through
`ReInterHandDataset.__getitem__`, and draws the resulting dataloader landmarks.

```bash
python3 data/reinterhand/visualize_dataloader_reinterhand.py \
  --database-dir /path/to/ReInterhand \
  --annotations train \
  --save-dir data/reinterhand/reinterhand_dataloader_visualizations \
  --save-n 10 \
  --n 10
```

`train` and `test` select
`reinterhand_train_annotations.txt` and `reinterhand_test_annotations.txt`
beside the script. To use another file, pass its path with `--annotations`.

Useful options:

- `--database-dir`: ReInterHand database root (default:
  `/home10TB2/ReInterhand`).
- `--annotations`, `-a`: `train`, `test`, or an annotation file path.
- `--save-dir`, `-o`: directory for saved images.
- `--save-n`: save the first N processed samples (default: 0).
- `--n`: number of annotation rows to sample (default: 10).
- `--seed`: random sampling seed.
- `--interactive` / `--no-interactive`: show OpenCV windows or run without
  display (default: interactive).

In interactive mode, press `q` or Escape to quit. Press `s` to save the current
image when `--save-dir` is set. Dataloader output is resized/cropped according
to the dataset implementation, and the code converts dataloader coordinates
back to the 256x256 visualization image before drawing.

## Annotation format

Generated annotation files begin with `@;reinterhand`. Each following line is
semicolon-separated:

```text
relative/image/path.png;x1;y1;x2;y2;...;x42;y42
```

There are 84 coordinate fields after the image path (42 landmarks, each with
an x/y pair), for 85 fields in total including the path.

## Requirements

- Python 3
- NumPy
- OpenCV (`cv2`)
- PCR framework / Hands Alignment environment for dataloader visualization
- PyTorch/torchvision as required by the hands-alignment dataloader
