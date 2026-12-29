#!/usr/bin/python
# -*- coding: UTF-8 -*-
__author__ = 'Roberto Valle'
__email__ = 'roberto.valle@upm.es'

import cv2
import torch
import numpy as np
from scipy.ndimage import gaussian_filter


class Illumination:
    def __init__(self, hsv_range):
        self.hsv_range = hsv_range

    def __call__(self, sample):
        # Convert to HSV colorspace from BGR colorspace
        hsv = cv2.cvtColor(sample['img'], cv2.COLOR_RGB2HSV)
        # Generate new random values
        rnd_hue = np.random.uniform(-self.hsv_range[0], self.hsv_range[0]) + 1.0
        rnd_sat = np.random.uniform(-self.hsv_range[1], self.hsv_range[1]) + 1.0
        rnd_val = np.random.uniform(-self.hsv_range[2], self.hsv_range[2]) + 1.0
        hsv[:, :, 0] = np.clip(rnd_hue*hsv[:, :, 0], 0, 255)
        hsv[:, :, 1] = np.clip(rnd_sat*hsv[:, :, 1], 0, 255)
        hsv[:, :, 2] = np.clip(rnd_val*hsv[:, :, 2], 0, 255)
        # Convert back to BGR colorspace
        sample['img'] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return sample


class CropBbox:
    def __init__(self, width, height, bbox_scale, bbox=None):
        self.width = width
        self.height = height
        self.bbox_scale = bbox_scale
        self.bbox = None if bbox is None else np.asarray(bbox, dtype=np.float32)

    def __call__(self, sample):
        bbox = self.bbox if self.bbox is not None else np.asarray(sample['bbox'], dtype=np.float32)
        bbox_width = bbox[2]-bbox[0]
        bbox_height = bbox[3]-bbox[1]

        # Squared bbox required
        max_size = max(bbox_width, bbox_height)
        shift = (float(max_size-bbox_width)/2.0, 
                 float(max_size-bbox_height)/2.0)
        bbox_squared = (bbox[0]-shift[0], bbox[1]-shift[1], 
                        bbox[2]+shift[0], bbox[3]+shift[1])
        
        # import copy
        # aux = copy.deepcopy(sample['img'])
        # cv2.rectangle(aux, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 255, 0))
        # Enlarge bounding box
        shift = max_size*self.bbox_scale
        bbox_enlarged = (bbox_squared[0]-shift, bbox_squared[1]-shift, 
                         bbox_squared[2]+shift, bbox_squared[3]+shift)
        sample['bbox_enlarged'] = torch.tensor(bbox_enlarged)
        # cv2.rectangle(aux, (int(bbox_enlarged[0]), int(bbox_enlarged[1])), (int(bbox_enlarged[2]), int(bbox_enlarged[3])), (255, 255, 0))
        # cv2.imshow('aa', cv2.cvtColor(aux, cv2.COLOR_BGR2RGB))
        
        # Project image
        T = np.eye(3, dtype=np.float32)
        T[0,2]  = -bbox_enlarged[0] 
        T[1,2]  = -bbox_enlarged[1]

        bbox_width = bbox_enlarged[2]-bbox_enlarged[0] + 1
        bbox_height = bbox_enlarged[3]-bbox_enlarged[1] + 1     
        S = np.matrix([[self.width/bbox_width, 0, 0], 
                       [0, self.height/bbox_height, 0],
                       [0, 0, 1]],
                        dtype=np.float32)
        ST = S @ T

        # Needs to use warpAffine to avoid cropping the image when 
        # the bounding box is out of the image boundaries. It also 
        # deals with the black borders by replicating the border pixels.
        sample['img'] = cv2.warpAffine(sample['img'], 
                                       ST[0:2, :], 
                                       (self.width, self.height), 
                                       borderMode=cv2.BORDER_REPLICATE)
        
        # Project landmarks
        num_landmarks = len(sample['landmarks'])
        if num_landmarks > 0:
            # lnds_translated = np.transpose(T.dot(np.transpose(cv2.convertPointsToHomogeneous(sample['landmarks']).reshape(num_landmarks, 3))))
            # sample['landmarks'] = np.transpose(S.dot(np.transpose(cv2.convertPointsToHomogeneous(lnds_translated).reshape(num_landmarks, 3))))
            lnds = ST @ cv2.convertPointsToHomogeneous(sample['landmarks']).reshape(num_landmarks, 3).T
            lnds = lnds.T
            sample['landmarks'] = lnds[:,:2]


        # for lnd in sample['landmarks']:
        #     pt = np.array(lnd, dtype=int)[0]
        #     cv2.circle(sample['img'], pt, 3, (0, 255, 0))
        # cv2.imshow('img', cv2.cvtColor(sample['img'], cv2.COLOR_BGR2RGB))
        # cv2.waitKey(0)
        return sample


class ImgPermute:
    def __call__(self, sample):
        # Converts a numpy image in H x W x C format to C x H x W format and changes the range to [0, 1]
        sample['img'] = sample['img'].transpose(2, 0, 1) / 255.0
        return sample


class Heatmaps:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, sample):
        # Heatmap generation
        _, height, width = sample['img'].shape
        sample['heatmaps'] = np.zeros(shape=(len(sample['landmarks']), height, width), dtype=np.float32)
        for idx, lnd in enumerate(sample['landmarks']):
            (x, y) = np.array(lnd, dtype=int).reshape(2,)
            x = np.clip(x, 0, width-1)
            y = np.clip(y, 0, height-1)
            heatmap = np.zeros(shape=(height, width), dtype=np.float32)
            heatmap[y, x] = 1.0
            # Apply gaussian filter to the ground-truth
            heatmap = gaussian_filter(heatmap, sigma=self.sigma)
            # Normalize heatmaps between [0,1]
            if heatmap.max() > 0:
                heatmap /= heatmap.max()
            sample['heatmaps'][idx] = torch.from_numpy(heatmap).float()
        return sample

class RandomAffineComposed:
    def __init__(self, max_scale=0.5, p_scale=0.5,
                       max_angle=60, p_rot=0.5,
                       p_trans=0.5):
        self.max_scale = max_scale
        self.p_scale = p_scale
        self.max_angle = max_angle
        self.p_rot = p_rot
        self.p_trans = p_trans

    def __call__(self, sample):
        h, w = sample['img'].shape[:2]
        cx, cy = w / 2.0, h / 2.0

        apply_scale = np.random.random() < self.p_scale
        apply_rot   = np.random.random() < self.p_rot
        apply_trans = np.random.random() < self.p_trans

        if not (apply_scale or apply_rot or apply_trans):
            return sample

        scale = np.random.uniform(self.max_scale, 1.0) if apply_scale else 1.0
        angle = np.random.uniform(-self.max_angle, self.max_angle) if apply_rot else 0.0

        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)

        if apply_trans:
            max_tx = cx * (1 - scale) if apply_scale else cx * 0.25
            max_ty = cy * (1 - scale) if apply_scale else cy * 0.25
            M[0, 2] += np.random.uniform(-max_tx, max_tx)
            M[1, 2] += np.random.uniform(-max_ty, max_ty)

        sample['img'] = cv2.warpAffine(sample['img'], M, (w, h),
                                       borderMode=cv2.BORDER_REPLICATE)

        # Project landmarks
        num_landmarks = sample['landmarks'].shape[0]
        if num_landmarks > 0:
            lnds = M @ cv2.convertPointsToHomogeneous(sample['landmarks']).reshape(num_landmarks, 3).T
            sample['landmarks'] = lnds.T

        return sample

class RandomGaussianBlur:
    def __init__(self, max_sigma=2.0, p=0.3):
        self.max_sigma = max_sigma
        self.p = p

    def __call__(self, sample):
        if np.random.random() > self.p:
            return sample

        sigma = np.random.uniform(0.5, self.max_sigma)
        k = int(sigma * 3) * 2 + 1
        sample['img'] = cv2.GaussianBlur(sample['img'], (k, k), sigma)

        return sample