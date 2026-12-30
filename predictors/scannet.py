import os
import numpy as np
import torch
import torch.nn.functional as F
from utils.image import image_from_path
from .base import BaseDataset

class ScanNetDataset(BaseDataset):
    def __init__(self, *args, resize_to_camera=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.directory = self.directory.replace('images', 'language_features')
        self.resize_to_camera = resize_to_camera

    def __getitem__(self, idx):
        s_map = np.load(os.path.join(self.directory, self.cameras[idx].image_name+'_s.npy'))[0]
        f_map = np.load(os.path.join(self.directory, self.cameras[idx].image_name+'_f.npy'))
        s_map = torch.from_numpy(s_map).long().cuda()
        f_map = torch.from_numpy(f_map).type(torch.float32).cuda()
        f_map /= f_map.norm(dim=1, keepdim=True) + 1e-8

        H, W = s_map.shape
        K, D = f_map.shape

        valid_mask = s_map != -1  # (H, W)
        flat_valid_indices = s_map[valid_mask]  # shape (N,), values in [0, K-1]
        if self.resize_to_camera:
            camera = self.cameras[idx]
            size = (camera.image_height, camera.image_width)
            if size != (H, W):
                # Expand only a few channels at a time before bilinear resizing.
                # The extra row represents the zero feature outside any SAM mask.
                lookup = torch.cat((f_map, f_map.new_zeros(1, D)))
                indices = torch.where(valid_mask, s_map, K)
                if (flat_valid_indices < 0).any() or (flat_valid_indices >= K).any():
                    raise ValueError(f"Invalid mask indices for {camera.image_name}")
                resized = f_map.new_empty((D, *size))
                for start in range(0, D, 32):
                    cols = slice(start, start + 32)
                    pixels = lookup[:, cols][indices].permute(2, 0, 1)
                    resized[cols] = F.interpolate(pixels[None], size=size, mode="bilinear",
                                                  align_corners=False)[0]
                return resized, camera
        output = torch.zeros(H, W, D, dtype=f_map.dtype, device=f_map.device)  # (H, W, 512)
        output[valid_mask] = torch.index_select(f_map, 0, flat_valid_indices)

        return output.permute(2,0,1), self.cameras[idx]
