#!/usr/bin/python
# -*- coding: UTF-8 -*-

import os
import sys
import json
import random
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
_framework_build_lib = Path(__file__).resolve().parents[2] / 'images_framework' / 'build' / 'lib'
if _framework_build_lib.is_dir() and str(_framework_build_lib) not in sys.path:
    sys.path.insert(0, str(_framework_build_lib))
_manos_root = str(Path(__file__).resolve().parents[2])
if _manos_root not in sys.path:
    sys.path.insert(0, _manos_root)
import torch
import numpy as np
from torch.utils.data import DataLoader
from pcr_framework.src.alignment import Alignment
from src.pcrlogger import PCRLogger
import cv2
from pcr_framework.src.datasets import Database
from pcr_framework.src.annotations import GenericLandmark
from pcr_framework.regression.alignment.landmarks import lps
from src.reinterhand_dataset import Mode, Regressor, Backbone, ReInterHandDataset

import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, TQDMProgressBar
from pytorch_lightning.loggers import WandbLogger


def _format_progress_time(seconds):
    seconds = max(0, int(seconds or 0))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f'{hours:d}:{minutes:02d}:{seconds:02d}'
    return f'{minutes:02d}:{seconds:02d}'


class EpochProgressBar(TQDMProgressBar):
    def get_metrics(self, trainer, model):
        metrics = super().get_metrics(trainer, model)
        progress_bar = getattr(self, 'train_progress_bar', None)
        if progress_bar is not None:
            total = progress_bar.total or 0
            completed = progress_bar.n
            remaining = max(total - completed, 0)
            elapsed = progress_bar.format_dict.get('elapsed', 0)
            rate = progress_bar.format_dict.get('rate') or 0
            eta = remaining / rate if rate > 0 else 0
            metrics.update({
                'remaining': remaining,
                'elapsed': _format_progress_time(elapsed),
                'ETA': _format_progress_time(eta),
            })
        return metrics


os.environ['PYTHONHASHSEED'] = '0'
np.random.seed(42)


class HandsAlignment(Alignment):
    """
    Hands alignment on images using landmarks coordinate regression.
    """
    def __init__(self, path):
        super().__init__()
        self.project_root = Path(__file__).resolve().parents[1]
        self.path = str(self.project_root if not path else Path(path).resolve())
        self.model = None
        self.gpus = None
        self.device = None
        self.regressor = None
        self.backbone = None
        self.indices = None
        self.batch_size = None
        self.epochs = None
        self.patience = None
        self.order = None
        self.width = None
        self.height = None
        self.experiment_dir = None
        self.experiment_config = None

    def parse_options(self, params):
        import argparse
        parser = argparse.ArgumentParser(prog='HandsAlignment', add_help=False)
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument('--experiment',
                           help='Experiment subdirectory under hands_alignment/experiments.')
        group.add_argument('--experiment-config',
                           help='Path to an experiment config JSON file.')
        args, unknown = parser.parse_known_args(params)

        if args.experiment:
            experiment = Path(args.experiment).expanduser()
            if not experiment.is_absolute():
                candidate = Path.cwd() / experiment
                if candidate.exists():
                    experiment = candidate
                else:
                    experiment = self.project_root / 'experiments' / args.experiment
            experiment = experiment.resolve()
            if experiment.is_dir():
                self.experiment_dir = experiment
                config_path = experiment / 'config.json'
            elif experiment.is_file():
                config_path = experiment
                self.experiment_dir = experiment.parent
            else:
                config_path = experiment
                self.experiment_dir = experiment.parent
        else:
            config_path = Path(args.experiment_config).expanduser()
            if not config_path.is_absolute():
                config_path = Path.cwd() / config_path
            config_path = config_path.resolve()
            self.experiment_dir = config_path.parent

        if not config_path.is_file():
            raise FileNotFoundError('Experiment configuration file does not exist: {}'.format(config_path))

        with config_path.open('r', encoding='utf-8') as config_file:
            self.experiment_config = json.load(config_file)

        if not isinstance(self.experiment_config, dict):
            raise ValueError('Experiment configuration root must be a JSON object')

        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_path.resolve()
        self.experiment_config['_config_path'] = str(config_path)
        self.experiment_config['_experiment_dir'] = str(self.experiment_dir)

        def cfg(*keys):
            value = self.experiment_config
            for key in keys:
                if isinstance(value, dict) and key in value:
                    value = value[key]
                else:
                    raise KeyError("Missing required configuration parameter: {}".format('.'.join(keys)))
            return value

        def optional_cfg(default, *keys):
            try:
                return cfg(*keys)
            except KeyError:
                return default

        self.database = cfg('database')
        print(parser.format_usage())
        self.gpu = cfg('gpu')
        mode_gpu = torch.cuda.is_available() and -1 not in self.gpu
        self.gpus = self.gpu
        self.device = torch.device('cuda' if mode_gpu else 'cpu')
        self.regressor = Regressor(cfg('regressor').lower())
        self.backbone = Backbone(cfg('backbone').lower())
        self.batch_size = cfg('training', 'batch_size')
        self.epochs = cfg('training', 'epochs')
        self.patience = cfg('training', 'patience')
        self.lr = cfg('optimizer', 'lr')
        self.weight_decay = cfg('optimizer', 'weight_decay')
        self.optimizer_name = cfg('optimizer', 'name')
        self.optimizer_momentum = cfg('optimizer', 'momentum')
        self.lr_scheduler_patience = optional_cfg(
            7, 'optimizer', 'lr_scheduler_patience'
        )
        self.lr_scheduler_factor = optional_cfg(
            0.5, 'optimizer', 'lr_scheduler_factor'
        )
        self.width = cfg('data', 'width')
        self.height = cfg('data', 'height')
        if self.database in 'reinterhand':
            self.indices = list(range(42))  # 42 landmarks for hands
        else:
            raise ValueError('Database is not implemented')

    def train(self, anns_train, anns_valid):
        def cfg(*keys):
            value = self.experiment_config
            for key in keys:
                value = value[key]
            return value

        # Prepare dataloaders
        database_dir = self.experiment_config['data'].get('database_dir')
        preload_images = self.experiment_config['data'].get('preload_images', 0)
        data_config = self.experiment_config['data']
        random_seed = data_config.get('split_random_seed', 1)
        is_pre_cropped = data_config.get('is_pre_cropped', False)

        def make_dataset(annotations, mode, **dataset_kwargs):
            return ReInterHandDataset(
                annotations, self.indices, self.regressor, self.width, self.height,
                mode, database_dir=database_dir,
                is_pre_cropped=is_pre_cropped, **dataset_kwargs)

        if isinstance(anns_train, (str, Path)) and isinstance(anns_valid, (str, Path)):
            # File-based train and validation inputs are split from the same
            # annotation file.
            if Path(anns_train).resolve() != Path(anns_valid).resolve():
                raise ValueError('Training and validation currently must use the same annotation file')
            dataset_fraction = data_config.get(
                'dataset_fraction', data_config.get('train_fraction'))
            try:
                validation_fraction = float(
                    data_config.get('validation_fraction', 0.1))
            except (TypeError, ValueError) as error:
                raise ValueError('validation_fraction must be numeric') from error
            if not 0.0 < validation_fraction < 1.0:
                raise ValueError('validation_fraction must be greater than 0 and less than 1')

            # Build one dataset to determine the available rows, then sample
            # and split deterministically.
            full_dataset = make_dataset(anns_train, Mode.TRAIN)
            all_indices = list(range(len(full_dataset)))
            if dataset_fraction is not None:
                try:
                    dataset_fraction = float(dataset_fraction)
                except (TypeError, ValueError) as error:
                    raise ValueError('dataset_fraction must be numeric') from error
                if not 0.0 < dataset_fraction <= 1.0:
                    raise ValueError('dataset_fraction must be greater than 0 and at most 1')

                subset_count = max(1, int(len(all_indices) * dataset_fraction))
                subset_count = min(subset_count, len(all_indices))
                random.Random(random_seed).shuffle(all_indices)
                split_indices = all_indices[:subset_count]
            else:
                split_indices = all_indices

            if len(split_indices) < 2:
                raise ValueError(
                    'The selected dataset must contain at least two rows to create '
                    'train and validation splits')
            validation_count = max(1, int(np.ceil(len(split_indices) * validation_fraction)))
            if validation_count >= len(split_indices):
                raise ValueError(
                    'validation_fraction leaves no rows for training in the selected '
                    'dataset')

            from sklearn.model_selection import train_test_split
            train_indices, valid_indices = train_test_split(
                split_indices,
                test_size=validation_fraction,
                random_state=random_seed,
                shuffle=True)

            train_args = {
                'row_indices': train_indices,
                'preload_images': preload_images,
            }
            valid_args = {'row_indices': valid_indices}

            dataset_specs = (
                (anns_train, Mode.TRAIN, train_args),
                (anns_valid, Mode.VALID, valid_args),
            )
        else:
            dataset_specs = (
                (anns_train, Mode.TRAIN, {}),
                (anns_valid, Mode.VALID, {}),
            )

        datasets = {
            name: make_dataset(annotations, mode, **dataset_args)
            for name, (annotations, mode, dataset_args) in zip(
                ('train', 'valid'), dataset_specs)
        }
        dataset_train = datasets['train']
        dataset_valid = datasets['valid']

        num_workers = data_config['num_workers']
        persistent_workers = data_config.get('persistent_workers', False)
        if persistent_workers and num_workers == 0:
            raise ValueError('persistent_workers requires num_workers to be greater than 0')
        prefetch_factor = data_config['prefetch_factor']
        if num_workers > 0 and prefetch_factor < 1:
            raise ValueError('prefetch_factor must be greater than 0')
        dataloader_worker_options = (
            {
                'persistent_workers': persistent_workers,
                'prefetch_factor': prefetch_factor,
            }
            if num_workers > 0 else {}
        )

        drop_last = data_config['drop_last']
        if drop_last == 'single_sample':
            drop_last = (len(dataset_train) % self.batch_size) == 1

        dl_train = DataLoader(
            dataset_train, batch_size=self.batch_size,
            shuffle=data_config['train_shuffle'],
            num_workers=num_workers,
            pin_memory=data_config['pin_memory'], drop_last=drop_last,
            **dataloader_worker_options)

        dl_valid = DataLoader(
            dataset_valid, batch_size=self.batch_size,
            shuffle=data_config['valid_shuffle'],
            num_workers=num_workers,
            pin_memory=data_config['pin_memory'], drop_last=data_config['valid_drop_last'],
            **dataloader_worker_options)

        # Train the model
        print('Train model')
        model_path = self.experiment_dir
        loggers = []
        tensorboard_config = self.experiment_config['logging']['tensorboard']
        if tensorboard_config['enabled']:
            loggers.append(pl_loggers.TensorBoardLogger(
                save_dir=str(model_path),
                name=tensorboard_config['subdir'],
                default_hp_metric=tensorboard_config['default_hp_metric']))

        if self.experiment_config['logging']['pcr']['enabled']:
            loggers.append(PCRLogger())

        wandb_logger = None
        wandb_config = self.experiment_config['logging']['wandb']
        if wandb_config['enabled']:
            wandb_logger = WandbLogger(
                project=wandb_config['project'],
                entity=wandb_config.get('entity'),
                name=wandb_config.get('name'),
                save_dir=str(model_path),
                config=wandb_config.get('config', self.experiment_config))
            loggers.append(wandb_logger)

        if not loggers:
            loggers = True

        checkpoint_config = self.experiment_config['checkpoints']
        checkpoint_dir = model_path / checkpoint_config['dir']
        ckpt_path = checkpoint_dir / checkpoint_config['resume']
        early_callback = EarlyStopping(monitor='val_loss', mode='min', patience=self.patience)
        ckpt_callback = ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename=checkpoint_config['filename'],
            monitor=checkpoint_config['monitor'],
            mode=checkpoint_config['mode'],
            save_last=checkpoint_config['save_last'],
            save_top_k=checkpoint_config['save_top_k'])
        trainer_config = self.experiment_config['trainer']
        callbacks = [early_callback, ckpt_callback]
        if trainer_config['enable_progress_bar']:
            callbacks.insert(0, EpochProgressBar())
        trainer = pl.Trainer(
            accelerator=trainer_config['accelerator'],
            devices=self.gpus,
            strategy=trainer_config.get('strategy'),
            enable_progress_bar=trainer_config['enable_progress_bar'],
            max_epochs=self.epochs,
            precision=trainer_config['precision'],
            deterministic=trainer_config['deterministic'],
            gradient_clip_val=trainer_config['gradient_clip_val'],
            logger=loggers,
            callbacks=callbacks)
        trainer.fit(
            model=self.model,
            train_dataloaders=dl_train,
            val_dataloaders=dl_valid,
            ckpt_path=str(ckpt_path) if ckpt_path.is_file() else None)

        if wandb_logger is not None:
            import wandb
            wandb.finish()

    def load(self, mode):
        import torchinfo
        from pcr_framework.src.constants import Modes
        from src.lit_encoder import LitEncoder
        from src.lit_unet import LitUNet
        from src.transformer import LitUnetTransformer

        # Set up the neural network to train
        print('Load model')
        torch.set_float32_matmul_precision(self.experiment_config['runtime']['float32_matmul_precision'])

        # Add lr and weight_decay to find hyperparamters with Wandb
        model_config = self.experiment_config['model']
        common_params = {'num_classes': len(self.indices),
                         'backbone': self.backbone,
                         'epochs': self.epochs,
                         'batch_size': self.batch_size,
                         'transfer': model_config['transfer'],
                         'tune_fc_only': model_config['tune_fc_only'],
                         'lr': self.lr,
                         'weight_decay': self.weight_decay,
                         'optimizer': self.optimizer_name,
                         'momentum': self.optimizer_momentum,
                         'lr_scheduler_patience': self.lr_scheduler_patience,
                         'lr_scheduler_factor': self.lr_scheduler_factor}
        regressors = {Regressor.ENCODER: LitEncoder,
                      Regressor.UNET: LitUNet}

        is_transformer = hasattr(Regressor, 'TRANSFORMER') and self.regressor is Regressor.TRANSFORMER
        if is_transformer:
            unet_ckpt = model_config['transformer_unet_checkpoint']
            if not os.path.isabs(unet_ckpt):
                unet_ckpt = str(self.project_root / unet_ckpt)
            self.model = LitUnetTransformer(
                unet_ckpt=unet_ckpt,
                num_classes=len(self.indices),
                backbone=self.backbone,
                epochs=self.epochs,
                batch_size=self.batch_size,
                lr=self.lr,
                weight_decay=self.weight_decay,
                optimizer=self.optimizer_name,
                momentum=self.optimizer_momentum,
                lr_scheduler_patience=self.lr_scheduler_patience,
                lr_scheduler_factor=self.lr_scheduler_factor
            )
        else:
            ModelClass = regressors[self.regressor]
            self.model = ModelClass(**common_params)

        self.model.to(self.device)
        summary_config = self.experiment_config['model']['summary']
        torchinfo.summary(
            self.model,
            input_size=(self.batch_size, 3, self.width, self.height),
            depth=summary_config['depth'],
            device=self.device.type,
            col_names=summary_config['columns'])

        # Set up the neural network to test
        if mode is Modes.TEST:
            model_path = self.experiment_dir
            checkpoint_config = self.experiment_config['checkpoints']
            test_checkpoint = model_path / checkpoint_config['dir'] / checkpoint_config['test_checkpoint']

            print('Loading model from {}'.format(model_path))
            if hasattr(Regressor, 'TRANSFORMER') and self.regressor is Regressor.TRANSFORMER:
                unet_ckpt = model_config['transformer_unet_checkpoint']
                if not os.path.isabs(unet_ckpt):
                    unet_ckpt = str(self.project_root / unet_ckpt)
                self.model = LitUnetTransformer.load_from_checkpoint(
                    str(test_checkpoint),
                    unet_ckpt=unet_ckpt,
                    num_classes=len(self.indices),
                    backbone=self.backbone,
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                    optimizer=self.optimizer_name,
                    momentum=self.optimizer_momentum
                )
            else:
                self.model = ModelClass.load_from_checkpoint(
                    str(test_checkpoint),
                    num_classes=len(self.indices),
                    backbone=self.backbone,
                    lr=self.lr,
                    weight_decay=self.weight_decay,
                    optimizer=self.optimizer_name,
                    momentum=self.optimizer_momentum)

            self.model.to(self.device)
            self.model.eval()

    def process(self, ann, pred):

        datasets = [subclass().get_names() for subclass in Database.__subclasses__()]
        idx = [datasets.index(subset) for subset in datasets if self.database in subset]
        parts = Database.__subclasses__()[idx[0]]().get_landmarks()
        # Prepare dataloader
        dataset_test = ReInterHandDataset([pred], self.indices, self.regressor, self.width, self.height, Mode.TEST)
        data_config = self.experiment_config['data']
        num_workers = data_config['num_workers']
        persistent_workers = data_config.get('persistent_workers', False)
        if persistent_workers and num_workers == 0:
            raise ValueError('persistent_workers requires num_workers to be greater than 0')
        prefetch_factor = data_config['prefetch_factor']
        if num_workers > 0 and prefetch_factor < 1:
            raise ValueError('prefetch_factor must be greater than 0')
        dataloader_worker_options = (
            {
                'persistent_workers': persistent_workers,
                'prefetch_factor': prefetch_factor,
            }
            if num_workers > 0 else {}
        )
        dl_test = DataLoader(
            dataset_test, batch_size=1, shuffle=False,
            num_workers=num_workers,
            pin_memory=data_config['pin_memory'], drop_last=False,
            **dataloader_worker_options)
        with torch.no_grad():
            for batch in dl_test:
                # Generate prediction
                outputs = self.model(batch['img'].float().to(self.device))
                if self.regressor is Regressor.ENCODER:  # [batch_size, num_landmarks*2]
                    outputs = outputs.view(-1, len(self.indices), 2)
                    landmarks = outputs.squeeze().cpu().numpy()
                    landmarks[:, 0] *= float(self.width)
                    landmarks[:, 1] *= float(self.height)
                elif hasattr(Regressor, 'TRANSFORMER') and self.regressor is Regressor.TRANSFORMER:
                    landmarks = outputs.squeeze().cpu().numpy()
                elif self.regressor is Regressor.UNET:  # [batch_size, num_landmarks, height_heatmap, width_heatmap]
                    heatmaps = outputs.squeeze().cpu().numpy()

                    argmax = False
                    if argmax:
                        landmarks = np.array([tuple(np.unravel_index(np.argmax(heatmaps[idx]), heatmaps[idx].shape)[::-1]) for idx in range(len(self.indices))])
                    else:
                        landmarks = []

                        h, w = heatmaps[0].shape
                        coords_x, coords_y= np.meshgrid(np.arange(w), np.arange(h))

                        for idx in range(len(self.indices)):
                            heatmap = heatmaps[idx]  # [256, 256]


                            e_x = np.exp(100 * (heatmap - np.max(heatmap)))
                            heatmap_norm = e_x / e_x.sum()

                            x_esperada = np.sum(coords_x * heatmap_norm)
                            y_esperada = np.sum(coords_y * heatmap_norm)

                            landmarks.append((x_esperada, y_esperada))

                        landmarks = np.array(landmarks)


                    # cv2.imshow('img', cv2.cvtColor((batch['img']*255).squeeze().cpu().numpy().astype('uint8').transpose(1, 2, 0), cv2.COLOR_BGR2RGB))
                    # for idx in range(len(self.indices)):
                    #     aux = cv2.normalize(heatmaps[idx][:, :, np.newaxis], None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
                    #     cv2.circle(aux, landmarks[idx], 3, (0, 0, 0))
                    #     cv2.imshow('pred'+str(idx), aux)
                    #     cv2.waitKey(0)


                # Save prediction
                obj_pred = pred.images[batch['idx_img']].objects[batch['idx_obj']]
                bbox_enlarged = batch['bbox_enlarged'].squeeze().cpu().numpy()
                bbox_width = bbox_enlarged[2] - bbox_enlarged[0]
                bbox_height = bbox_enlarged[3] - bbox_enlarged[1]
                scale = np.array([self.width/bbox_width, self.height/bbox_height])
                landmarks = (landmarks/scale) + bbox_enlarged[0:2]
                for idx, pt in enumerate(landmarks):
                    label = self.indices[idx]
                    lp = list(parts.keys())[next((ids for ids, xs in enumerate(parts.values()) for x in xs if x == label), None)]
                    obj_pred.add_landmark(GenericLandmark(label, lp, pt, True), lps[type(lp)])
