# Face alignment for PCR students

#### Requisites
The required dependencies are installed in the [`Dockerfile`](./Dockerfile#L32).

#### Usage

### Generate ReInterHand annotations

Generate the train and test annotation files with
[`data/reinterhand/create_reinterhand_annotations_files.py`](./data/reinterhand/create_reinterhand_annotations_files.py).
By default, the script reads the ReInterHand database from
`./ReInterhand` and writes `reinterhand_train_annotations.txt` and
`reinterhand_test_annotations.txt` next to the script.

For the default envmap-per-frame split:

```
> cd hands_alignment
> python data/reinterhand/create_reinterhand_annotations_files.py \
    --database-dir /home10TB2/ReInterhand \
    --output-dir data/reinterhand
```

Use `--envmap-mode envmap_per_segment` to process the other supported envmap
layout. Capture and subject selection can be restricted with
`--train-subjects`, `--test-subjects`, `--train-captures`,
`--test-captures`, or `--test-capture-ids`. The script writes both files
atomically and reports missing keypoints/cameras skipped for each split.
Use `--check-counts` to require the official counts (365940 train and 126640
test images).

```
usage: hands_alignment_test.py [-h] [--input-data INPUT_DATA] [--show-viewer] [--save-image]
```

* Use the --input-data option to set an image, directory, camera or video file as input.

* Use the --show-viewer option to show results visually.

* Use the --save-image option to save the processed images.

UNet test predictions can also be evaluated against a test annotation file
using mean end-point error (EPE) and percentage of correct keypoints (PCK):

```
> cd hands_alignment
> python test/hands_alignment_test.py \
    --anns-file data/reinterhand/reinterhand_test_annotations.txt \
    --metrics \
    --dataset reinterhand \
    --experiment <experiment-name>
```

`--dataset` selects the metrics dataset adapter. If it is omitted, the
adapter named by the experiment's `database` setting is used. The
`reinterhand` adapter is currently registered. EPE is reported in the
original image coordinate units. PCK uses the default threshold of 20% of
the corresponding hand width (`PCK@0.2`), with separate right and left hand
width thresholds.

Metric visualizations are limited to 100 images by default. Use
`--max-images-to-save` to change the limit; set it to `0` to disable metric
image saving while still computing and reporting metrics.

Metric dataset support is extensible: a new dataset adapter must inherit
`MetricDatasetAdapter`, implement ground-truth loading, test dataset creation,
and PCK threshold calculation, and then be registered with
`register_metric_dataset_adapter()`. The adapter name can then be supplied
through `--dataset`.
```
usage: Alignment --database DATABASE
```

* Use the --database option to select the database model.
```
usage: HandsAlignment (--experiment NAME | --experiment-config PATH)
```

Training parameters are read from the selected experiment's `config.json`.
Select a named experiment under `hands_alignment/experiments/`:

```
> cd hands_alignment
> python test/hands_alignment_train.py --anns-file data/reinterhand/reinterhand_train_annotations.txt --experiment experiments/unet_heatmaps/config.json
```

Or select an explicit config:

```
> cd hands_alignment
> python test/hands_alignment_train.py --anns-file data/reinterhand/reinterhand_train_annotations.txt --experiment-config /path/to/experiment/config.json
```

The experiment directory contains the config and receives TensorBoard logs,
checkpoints, and other configured training outputs. See
`experiments/example/config.json` for the available settings.
To view logs for the UNet heatmap experiment from the `hands_alignment`
directory, use the configured `logs` directory (note the plural):

```
tensorboard --logdir ./experiments/unet_heatmaps/logs
```

The `optimizer` section selects the optimizer with `name` (`adamw`, `adam`,
or `sgd`) and configures learning rate, weight decay, and SGD momentum.
For ReInterHand, `data.dataset_fraction` randomly selects that fraction of the
original annotation rows. `data.validation_fraction` then selects that fraction
of the sampled subset for validation, with the remainder used for training.
`data.split_random_seed` controls both the subset selection and the train/validation
split. If `dataset_fraction` is omitted, `validation_fraction` is applied directly
to the complete annotation dataset.
```
> python test/hands_alignment_test.py --input-data test/example.tif --database wflw --gpu 0 --regressor encoder --backbone resnet50 --save-image
```
```
> python test/hands_alignment_database.py --anns-file wflw_ann_test.txt --database wflw --gpu 0 --regressor encoder --backbone resnet50 --save-file
```
