"""Deterministic diagnostic pixel features, never a foundation-model substitute."""
import torch

class AuditDataset:
    def __init__(self, cameras, **kwargs):
        self.cameras = cameras[:2]

    def __iter__(self):
        for j, cam in enumerate(self.cameras):
            y,x=torch.meshgrid(torch.arange(cam.image_height),torch.arange(cam.image_width),indexing='ij')
            yield torch.stack([x+1,y+1,torch.ones_like(x)*(j+1)]).float(),cam
