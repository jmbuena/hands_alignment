#!/usr/bin/python
# -*- coding: UTF-8 -*-
__author__ = 'Roberto Valle'
__email__ = 'roberto.valle@upm.es'

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import pytorch_lightning as pl
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from src.reinterhand_dataset import Backbone
from src.utils import (
    draw_landmarks_on_tensor,
    log_training_landmarks,
    log_validation_landmarks,
    log_combined_losses,
)


class WingLoss(nn.Module):
    """
    Wing Loss (CVPR 2018)
    Feng et al., "Wing Loss for Robust Facial Landmark Localisation with Convolutional Neural Networks"
    """
    def __init__(self, omega=10.0, epsilon=2.0, reduction='mean'):
        super().__init__()
        self.omega = omega
        self.epsilon = epsilon
        self.reduction = reduction
        self.constant = omega - omega * math.log(1 + omega / epsilon)

    def forward(self, pred, gt, mask):
        w, e = self.omega, self.epsilon
        mask = mask.unsqueeze(-1)  # (batch, num_landmarks, 1)
        gt = gt * mask
        pred = pred * mask
        abs_diff = torch.abs(gt - pred)
        loss = w * torch.log(1 + abs_diff / e) * (abs_diff < w)
        loss = loss + (abs_diff - self.constant) * (abs_diff >= w)
        # Reduce loss
        loss = loss * mask
        loss = loss.sum(-1)
        valid_fraction = torch.clamp(mask.sum(), min=1e-8) / mask.numel()
        if self.reduction == 'mean':
            return torch.mean(loss) / valid_fraction
        elif self.reduction == 'sum':
            return torch.sum(loss) / valid_fraction
        else:
            raise NotImplementedError(f"Reduction type '{self.reduction}' is not implemented.")

class LitEncoder(pl.LightningModule):
    """
    Pytorch Lightning wrapper to turn an encoder into a coordinates regressor.
    """
    encoders = {
        Backbone.RESNET18: models.resnet18,
        Backbone.RESNET34: models.resnet34,
        Backbone.RESNET50: models.resnet50,
        Backbone.RESNET101: models.resnet101,
        Backbone.RESNET152: models.resnet152,
        Backbone.EFFICIENTNETB0: models.efficientnet_b0,
        Backbone.EFFICIENTNETB1: models.efficientnet_b1,
        Backbone.EFFICIENTNETB2: models.efficientnet_b2,
        Backbone.EFFICIENTNETB3: models.efficientnet_b3,
        Backbone.EFFICIENTNETB4: models.efficientnet_b4,
        Backbone.EFFICIENTNETB5: models.efficientnet_b5,
        Backbone.EFFICIENTNETB6: models.efficientnet_b6,
        Backbone.EFFICIENTNETB7: models.efficientnet_b7,
        Backbone.VIT: models.maxvit_t
    }

    def __init__(self, num_classes, backbone, epochs=100, batch_size=16, 
                 transfer=True, 
                 tune_fc_only=True, 
                 lr=3e-4, weight_decay=1e-4, 
                 optimizer='adamw', 
                 momentum=0.9, 
                 lr_scheduler_patience=7, 
                 lr_scheduler_factor=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer.lower()
        self.optimizer_momentum = momentum
        self.lr_scheduler_patience = lr_scheduler_patience
        self.lr_scheduler_factor = lr_scheduler_factor
        self.validation_images = []
        self.train_loss_values = []
        self.val_loss_values = []
        self.combined_loss_history = {'epochs': [], 'train': [], 'val': []}
        # Encoder architecture
        self.model = self.encoders[backbone](weights='IMAGENET1K_V1' if transfer else None)
        # Replace final layer
        if backbone in [Backbone.RESNET18,
                        Backbone.RESNET34,
                        Backbone.RESNET50,
                        Backbone.RESNET101,
                        Backbone.RESNET152]:
            classifier = 'fc'
            linear_size = list(self.model.children())[-1].in_features
            self.model.fc = nn.Linear(in_features=linear_size, out_features=num_classes*2)
        elif backbone in [Backbone.EFFICIENTNETB0,
                          Backbone.EFFICIENTNETB1,
                          Backbone.EFFICIENTNETB2,
                          Backbone.EFFICIENTNETB3,
                          Backbone.EFFICIENTNETB4,
                          Backbone.EFFICIENTNETB5,
                          Backbone.EFFICIENTNETB6,
                          Backbone.EFFICIENTNETB7]:
            classifier = 'classifier.1'
            linear_size = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(in_features=linear_size, out_features=num_classes*2)
        else:
            classifier = 'classifier.5'
            linear_size = self.model.classifier[5].in_features
            self.model.classifier[5] = nn.Linear(in_features=linear_size, out_features=num_classes*2)

        if tune_fc_only:
            for name, param in self.model.named_parameters():
                if not any(sub in name for sub in [classifier]):
                    param.requires_grad = False

    def forward(self, x):
        return self.model(x)

    def configure_optimizers(self):
        optimizers = {
            'adam': Adam,
            'adamw': AdamW,
            'sgd': SGD,
        }
        if self.optimizer_name not in optimizers:
            raise ValueError("Unsupported optimizer '{}'. Choose from {}".format(
                self.optimizer_name, ', '.join(sorted(optimizers))))
        optimizer_params = {'lr': self.lr, 'weight_decay': self.weight_decay}
        if self.optimizer_name == 'sgd':
            optimizer_params['momentum'] = self.optimizer_momentum
        opt = optimizers[self.optimizer_name](self.parameters(), **optimizer_params)
        scheduler = ReduceLROnPlateau(
            opt,
            mode='min',
            factor=self.lr_scheduler_factor,
            patience=self.lr_scheduler_patience,
            min_lr=1e-6,
        )
        return {
            'optimizer': opt,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1,
            },
        }

    def _step(self, batch):
        inputs = batch['img'].float()
        targets = batch['landmarks'].float()
        mask = batch['mask'].float()
        outputs = self.model(inputs)
        outputs = outputs.view(-1, self.num_classes, 2)
        loss = WingLoss()(outputs, targets, mask)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.train_loss_values.append(loss.detach())
        if batch_idx == 0:
            inputs = batch['img'].float()
            targets = batch['landmarks'].float()
            predictions = self.model(inputs).view(
                -1, self.num_classes, 2
            ).detach()
            annotated_images = []
            estimated_images = []
            for image, target, prediction in zip(
                    inputs[:5].detach().cpu(),
                    targets[:5].detach().cpu(),
                    predictions[:5].detach().cpu()):
                image_size = torch.tensor(
                    [image.shape[2], image.shape[1]],
                    dtype=target.dtype,
                )
                annotated_images.append(draw_landmarks_on_tensor(
                    image, target * image_size
                ))
                estimated_images.append(draw_landmarks_on_tensor(
                    image, prediction * image_size
                ))
            if self.trainer.is_global_zero:
                log_training_landmarks(
                    self.loggers,
                    annotated_images,
                    estimated_images,
                    self.current_epoch,
                    self.global_step,
                )
        # Perform logging
        self.log('train_loss', loss, batch_size=self.batch_size, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def on_train_epoch_start(self):
        self.train_loss_values = []

    def validation_step(self, batch, batch_idx):
        inputs = batch['img'].float()
        targets = batch['landmarks'].float()
        mask = batch['mask'].float()
        outputs = self.model(inputs).view(-1, self.num_classes, 2)
        loss = WingLoss()(outputs, targets, mask)
        self.val_loss_values.append(loss.detach())

        remaining = 5 - len(self.validation_images)
        if remaining > 0:
            for image, prediction in zip(
                    inputs[:remaining].detach().cpu(),
                    outputs[:remaining].detach().cpu()):
                landmarks = prediction * torch.tensor(
                    [image.shape[2], image.shape[1]],
                    dtype=prediction.dtype,
                )
                self.validation_images.append(
                    draw_landmarks_on_tensor(image, landmarks)
                )
        # Perform logging
        self.log('val_loss', loss, batch_size=self.batch_size, on_step=False, on_epoch=True, sync_dist=True)

    def on_validation_start(self):
        self.validation_images = []
        self.val_loss_values = []

    def on_validation_epoch_end(self):
        lr = self.trainer.optimizers[0].param_groups[0]['lr']
        # Perform logging
        self.log('learning_rate', lr, batch_size=self.batch_size, on_step=False, on_epoch=True, sync_dist=True)
        if self.trainer.is_global_zero and self.train_loss_values and self.val_loss_values:
            train_loss = torch.stack(self.train_loss_values).mean().item()
            val_loss = torch.stack(self.val_loss_values).mean().item()
            log_combined_losses(
                self.loggers,
                train_loss,
                val_loss,
                self.current_epoch,
                self.combined_loss_history,
            )
        if self.trainer.is_global_zero:
            log_validation_landmarks(
                self.loggers,
                self.validation_images,
                self.current_epoch,
                self.global_step,
            )
        self.validation_images = []

    def test_step(self, batch, batch_idx):
        loss = self._step(batch)
        # Perform logging
        self.log('test_loss', loss, batch_size=self.batch_size, on_step=False, on_epoch=True)
