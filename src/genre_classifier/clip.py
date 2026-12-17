"""Frozen CLIP image encoder shared by feature extraction and inference."""

from __future__ import annotations

import torch
import torch.nn as nn

BACKBONES = {
    "vit-b16": "openai/clip-vit-base-patch16",
    "vit-l14": "openai/clip-vit-large-patch14",
}


class ClipImageEncoder(nn.Module):
    """Wraps a HF CLIP vision tower + projection; returns L2-normalised embeddings."""

    def __init__(self, model_id: str):
        super().__init__()
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        from transformers.utils import logging

        logging.set_verbosity_error()  # loading the vision tower alone reports unused text keys
        self.model_id = model_id
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_id).eval()
        self.dim = self.model.config.projection_dim

    def preprocess(self, images) -> torch.Tensor:
        return self.processor(images=images, return_tensors="pt")["pixel_values"]

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        emb = self.model(pixel_values=pixel_values).image_embeds
        return emb / emb.norm(dim=-1, keepdim=True)


@torch.no_grad()
def text_embeddings(model_id: str, prompt_sets: list[list[str]]) -> torch.Tensor:
    """L2-normalised CLIP text embeddings, shape (len(prompt_sets), len(prompts), D)."""
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()  # loading the text tower alone reports unused vision keys
    tok = CLIPTokenizer.from_pretrained(model_id)
    model = CLIPTextModelWithProjection.from_pretrained(model_id).eval()
    out = []
    for prompts in prompt_sets:
        emb = model(**tok(prompts, padding=True, return_tensors="pt")).text_embeds
        out.append(emb / emb.norm(dim=-1, keepdim=True))
    return torch.stack(out)
