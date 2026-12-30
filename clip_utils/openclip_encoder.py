#!/usr/bin/env python
import torch
import os
from pathlib import Path
import torchvision
import open_clip
import numpy as np

class OpenCLIPNetwork:
    def __init__(self, device, checkpoint_path=None):
        device = torch.device(device)
        self.precision = "fp16" if device.type == "cuda" else "fp32"
        self.process = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize((224, 224)),
                torchvision.transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )
        self.clip_model_type = "ViT-B-16"
        default_checkpoint = (Path(__file__).resolve().parents[1] / "checkpoints"
                              / "CLIP-ViT-B-16" / "open_clip_model.safetensors")
        local_ckpt_path = os.fspath(checkpoint_path or os.environ.get("DARA_CLIP_CKPT") or default_checkpoint)
        self.checkpoint_path = local_ckpt_path
        self.clip_n_dims = 512
        model, _, _ = open_clip.create_model_and_transforms(
            self.clip_model_type,
            pretrained=local_ckpt_path,
            precision=self.precision,
        )
        model.eval().requires_grad_(False)

        self.tokenizer = open_clip.get_tokenizer(self.clip_model_type)
        self.model = model.to(device)

        self.negatives = ("object", "things", "stuff", "texture")
        self.positives = (" ",)
        with torch.no_grad():
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.positives]).to(device)
            self.pos_embeds = model.encode_text(tok_phrases)
            tok_phrases = torch.cat([self.tokenizer(phrase) for phrase in self.negatives]).to(device)
            self.neg_embeds = model.encode_text(tok_phrases)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)
        self.neg_embeds /= self.neg_embeds.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def get_relevancy(self, embed: torch.Tensor, positive_id: int) -> torch.Tensor:
        # embed: 32768x512
        phrases_embeds = torch.cat([self.pos_embeds, self.neg_embeds], dim=0)
        p = phrases_embeds.to(embed.dtype)
        output = torch.mm(embed, p.T)
        positive_vals = output[..., positive_id : positive_id + 1]
        negative_vals = output[..., len(self.positives) :]
        repeated_pos = positive_vals.repeat(1, len(self.negatives))

        sims = torch.stack((repeated_pos, negative_vals), dim=-1)
        softmax = torch.softmax(10 * sims, dim=-1)
        best_id = softmax[..., 0].argmin(dim=1)
        return torch.gather(softmax, 1, best_id[..., None, None].expand(best_id.shape[0], len(self.negatives), 2))[
            :, 0, :
        ]

    @torch.no_grad()
    def encode_image(self, input, mask=None):
        # OpenCLIP ViT-B/16 keeps some normalization parameters in fp32 while
        # its visual convolution runs in fp16 under the configured CUDA
        # precision.  The first visual parameter is therefore not a reliable
        # dtype reference for the image tensor.
        visual_dtype = self.model.visual.conv1.weight.dtype
        processed_input = self.process(input).to(dtype=visual_dtype)
        return self.model.encode_image(processed_input)

    @torch.no_grad()
    def encode_text(self, text_list, device):
        text = self.tokenizer(text_list).to(device)
        return self.model.encode_text(text)

    def set_positives(self, text_list):
        self.positives = text_list
        with torch.no_grad():
            tok_phrases = torch.cat(
                [self.tokenizer(phrase) for phrase in self.positives]
                ).to(self.neg_embeds.device)
            self.pos_embeds = self.model.encode_text(tok_phrases)
        self.pos_embeds /= self.pos_embeds.norm(dim=-1, keepdim=True)

    def get_max_across(self, sem):
        n_phrases = len(self.positives)
        n_phrases_sims = [None for _ in range(n_phrases)]
        for j in range(n_phrases):
            probs = self.get_relevancy(sem, j)
            pos_prob = probs[..., 0]
            n_phrases_sims[j] = pos_prob
        relev = torch.stack(n_phrases_sims)
        return relev
