from __future__ import annotations

import torch
import torch.nn as nn


class KeyRecorder:
    """Records self-attention *key* projections (attn1.to_k output) in the UNet decoder.

    DreamMotion computes self-similarity on the keys of decoder self-attention layers.
    Each record has shape (B*N, HW, C) where B is the CFG batch (uncond, cond).
    """

    def __init__(self, unet: nn.Module, which: str = "up", layers: list[int] | None = None):
        self.records: list[torch.Tensor] = []
        self.handles = []
        self.enabled = True
        blocks = unet.up_blocks if which == "up" else unet.down_blocks
        mods = []
        for blk in blocks:
            for attn in getattr(blk, "attentions", []):
                mods.append(attn.transformer_blocks[0].attn1.to_k)
        if layers is not None:
            mods = [mods[i] for i in layers]
        self.names = [f"{which}.attn1.to_k[{i}]" for i in range(len(mods))]
        for m in mods:
            self.handles.append(m.register_forward_hook(self._hook))

    def _hook(self, module, inp, out):
        if self.enabled:
            self.records.append(out)

    def pop(self) -> list[torch.Tensor]:
        r, self.records = self.records, []
        return r

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
