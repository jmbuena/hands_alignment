import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import pytorch_lightning as pl
from src.reinterhand_dataset import Backbone
from src.lit_unet import LitUNet
from src.lit_encoder import WingLoss
from src.utils import (
    draw_landmarks_on_tensor,
    log_training_landmarks,
    log_combined_losses,
)
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau


class LitUnetTransformer(pl.LightningModule):
    def __init__(self, unet_ckpt, num_classes, backbone, feature_map_size = 256, embedding_dim = 128, epochs=50, batch_size=32, lr=3e-4, weight_decay=0.01, optimizer='adamw', momentum=0.9, lr_scheduler_patience=7, lr_scheduler_factor=0.5):
        super().__init__()

        # Hiperparámetros
        self.lr = lr
        self.weight_decay = weight_decay
        self.optimizer_name = optimizer.lower()
        self.optimizer_momentum = momentum
        self.lr_scheduler_patience = lr_scheduler_patience
        self.lr_scheduler_factor = lr_scheduler_factor
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_loss_values = []
        self.val_loss_values = []
        self.combined_loss_history = {'epochs': [], 'train': [], 'val': []}

        unet = LitUNet.load_from_checkpoint(unet_ckpt, num_classes=num_classes, backbone=backbone)
        self.unet = unet.model
        for param in self.unet.parameters():
            param.requires_grad = False

        self.feature_map_size = feature_map_size
        window_scale = 0.25
        window_pixels = window_scale * self.feature_map_size # 0.25 * 256 = (64, 64)
        self.window_resolution = 7 # 7 x 7
        scale = self.window_resolution / self.feature_map_size * (window_pixels - 1) / (self.window_resolution - 1)

        self.theta_s = nn.Parameter(
            torch.tensor([[scale, 0.0], [0.0, scale]]),
            requires_grad=False
        )

        self.embedding_dim = embedding_dim
        self.conv_token = nn.Conv2d(64, self.embedding_dim, self.window_resolution)

        # Mascara para eliminar la diagonal de la matriz de distancias (Diagonal = False)
        diagonal_mask = (torch.ones(num_classes, num_classes) - torch.eye(num_classes)).type(torch.bool)
        self.diagonal_mask = nn.Parameter(diagonal_mask, requires_grad=False)

        # MLP para convertir las distancias en [B, L, emb_dim]
        self.relative_positional_encoding = nn.Sequential(
            nn.Linear(2 * (num_classes - 1), 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.embedding_dim)
        )

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model = self.embedding_dim,
            nhead = 1, # Primeros exp: nhead=4
            dim_feedforward = 4 * self.embedding_dim,
            batch_first = True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=12) # Primeros exp: num_layers=2
        self.refinement_head = nn.Linear(self.embedding_dim, 2)


    def forward(self, x):
        encoder_output = self.unet.encoder(x)
        decoder_output = self.unet.decoder(encoder_output)
        heatmaps = self.unet.segmentation_head(decoder_output)

        coords = self.soft_argmax(heatmaps)
        embeddings = self.extract_embedding(decoder_output, coords)

        output_transformer = self.transformer(embeddings)
        deltas = self.refinement_head(output_transformer)
        coords_finales = coords + deltas
        return coords_finales

    def soft_argmax(self, heatmaps):
        # heatmaps: [B, 42, 256, 256]
        B, L, h, w = heatmaps.shape

        # Crear coordenadas
        coords_y, coords_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        coords_x = coords_x.float().to(heatmaps.device)  # [256, 256]
        coords_y = coords_y.float().to(heatmaps.device)  # [256, 256]

        # β-softmax sobre dimensiones espaciales
        heatmaps_flat = heatmaps - torch.amax(heatmaps, dim=(-1,-2), keepdim=True)
        e_x = torch.exp(100 * heatmaps_flat)
        heatmap_norm = e_x / e_x.sum(dim=(-1,-2), keepdim=True)  # [B, 42, 256, 256]

        # Centro de masa
        x_esperada = torch.sum(coords_x * heatmap_norm, dim=(-1,-2))  # [B, 42]
        y_esperada = torch.sum(coords_y * heatmap_norm, dim=(-1,-2))  # [B, 42]

        return torch.stack([x_esperada, y_esperada], dim=-1)  # [B, 42, 2]

    def extract_embedding(self, feature_map, coords_landmarks):
        visual_emb = self.extract_feature_map_embedding(feature_map, coords_landmarks)

        distances = self.positional_encoding_distances(coords_landmarks)
        positional_emb = self.relative_positional_encoding(distances)

        embedding = visual_emb + positional_emb
        return embedding

    def extract_feature_map_embedding(self, feature_map, coords_landmarks):
        B, L, _ = coords_landmarks.shape # [B, L, 2]

        # Translación
        centers = coords_landmarks/255.0 * 2 - 1 # [B, 42, 2] -> [-1, 1]
        centers = centers.reshape(B * L, 2) # [B * L, 2], ej: B = 2 --> 84 landmarks
        theta_trl = centers.unsqueeze(-1) # [B * L, 2, 1]

        # Escala
        theta_s = self.theta_s.repeat(B * L, 1, 1) # Copia la matriz de escala [2, 2] para cada landmarks de cada imagen del batch

        # Matriz final
        theta = torch.cat((theta_s, theta_trl), dim=-1) # [B * L, 2, 3]

        # AFFINE GRID
        _, C, _, _ = feature_map.shape
        grid = F.affine_grid(theta, (B * L, C, self.window_resolution, self.window_resolution), align_corners=True) #[B * 42, 7, 7, 2]

        grid = grid.reshape(B, L, self.window_resolution, self.window_resolution, 2) # [B, 42, 7, 7, 2]
        grid = grid.reshape(B, L, self.window_resolution * self.window_resolution, 2)# [B, 42, 49, 2]

        # GRID SAMPLE
        crops = F.grid_sample(feature_map, grid, padding_mode="border", align_corners=True) # [B, 64, 256, 256] - [B, 42, 49, 2] --> # [B, 64, 42, 49]
        crops = crops.transpose(1, 2)  # [B, 42, 64, 49]
        crops = crops.reshape(B * L, C, self.window_resolution, self.window_resolution) # [B * 42, 64, 7, 7] # Para la convolucion

        # Pasar de 7x7 a 1x1 y de 64 canales a embedding_dim (64)
        visual_emb = self.conv_token(crops)
        visual_emb = visual_emb.reshape(B, L, self.embedding_dim)
        return visual_emb

    def positional_encoding_distances(self, coords_landmarks):
        B, L, _ = coords_landmarks.shape
        pts_a = coords_landmarks.unsqueeze(-2).repeat(1, 1, L, 1)
        ptos_b = pts_a.transpose(1, 2)
        distances = pts_a - ptos_b # [B, L , L, 2]
        distances = distances / self.feature_map_size
        distances = distances[: , self.diagonal_mask, :].reshape(B, L, -1) # [B, L, 2 * (L - 1)]
        return distances

    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())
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
        opt = optimizers[self.optimizer_name](params, **optimizer_params)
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
        outputs = self(inputs)
        outputs = outputs / 255.0
        loss = WingLoss()(outputs, targets, mask)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.train_loss_values.append(loss.detach())
        if batch_idx == 0:
            inputs = batch['img'].float()
            targets = batch['landmarks'].float()
            predictions = (self(inputs).detach() / 255.0)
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
        loss = self._step(batch)
        self.val_loss_values.append(loss.detach())
        # Perform logging
        self.log('val_loss', loss, batch_size=self.batch_size, on_step=False, on_epoch=True, sync_dist=True)

    def on_validation_start(self):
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

    def test_step(self, batch, batch_idx):
        loss = self._step(batch)
        # Perform logging
        self.log('test_loss', loss, batch_size=self.batch_size, on_step=False, on_epoch=True)



if __name__ == '__main__':
    model = LitUnetTransformer(
        unet_ckpt='/home/jgarzas/TFG_V2/images_framework/regression/alignment/students_landmarks/data/reinterhand/unet/resnet34/ckpt/best.ckpt',
        num_classes=42,
        backbone=Backbone.RESNET34
    ).cuda()
    print("Modelo cargado correctamente")

    congelada = all(not p.requires_grad for p in model.unet.parameters())
    print(f"U-Net congelada: {congelada}")

    x = torch.randn(2, 3, 256, 256).cuda()
    debug = False
    if debug:
        feature_map, heatmaps = model(x)
        print(f"Feature map: {feature_map.shape}")
        print(f"Heatmaps: {heatmaps.shape}")

        coords = model.soft_argmax(heatmaps)
        print(f"Coords: {coords.shape}")

        crops = model.extract_feature_map_embedding(feature_map, coords)
        print(f"Crops: {crops.shape}")

        distances = model.positional_encoding_distances(coords)
        print(f"Distances: {distances.shape}")

        pos_enc = model.relative_positional_encoding(distances)
        print(f"Positional encoding: {pos_enc.shape}")

        embedding = model.extract_embedding(feature_map, coords)
        print(f"Embedding: {embedding.shape}")

    coords_finales = model(x)
    print(f"Coords finales: {coords_finales.shape}")