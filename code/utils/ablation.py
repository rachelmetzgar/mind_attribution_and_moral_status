"""Subspace ablation: h' = h − α Q Qᵀ h on the residual stream.

Layer indices follow the hidden-state cache convention (index 0 = embedding output, index L =
output of transformer block L), so a direction fit at cache layer L is removed on the output of
block L − 1, at every token position, for the whole forward pass.
"""
import numpy as np


def decoder_layers(model):
    """The ModuleList of transformer blocks, unwrapping the multimodal wrappers (Gemma-3,
    Ministral-3) whose text stack lives under ``.model.language_model``."""
    cands = []
    lm = getattr(model, "language_model", None)
    if lm is not None:
        cands.append(lm)
    base = getattr(model, "model", None)
    if base is not None:
        lm2 = getattr(base, "language_model", None)
        if lm2 is not None:
            cands.append(lm2)
        cands.append(base)
    cands.append(model)
    for obj in cands:
        if obj is None:
            continue
        if hasattr(obj, "layers"):
            return obj.layers
        inner = getattr(obj, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return inner.layers
    raise RuntimeError("cannot locate decoder layers for this architecture")


class SubspaceAblation:
    """Forward hooks applying h' = h − α Q Qᵀ h on the outputs of the selected blocks.

    layer_Q: {cache layer index: Q (hidden_dim × k, orthonormal columns)}."""

    def __init__(self, model, layer_Q, alpha):
        import torch
        self.handles = []
        self.alpha = float(alpha)
        blocks = decoder_layers(model)
        if layer_Q and max(layer_Q) > len(blocks):
            raise RuntimeError(f"decoder_layers resolved {len(blocks)} blocks but a fit layer index up to "
                               f"{max(layer_Q)} was requested — likely the wrong submodule for this architecture")
        for L, Q in layer_Q.items():
            if L == 0:
                raise RuntimeError("cache layer 0 is the embedding; cannot hook a block for it")
            block = blocks[L - 1]
            Qt = torch.from_numpy(np.asarray(Q))
            self.handles.append(block.register_forward_hook(self._make_hook(Qt)))

    def _make_hook(self, Q):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            Qd = Q.to(dtype=h.dtype, device=h.device)
            proj = (h @ Qd) @ Qd.T
            h_new = h - self.alpha * proj
            if isinstance(output, tuple):
                return (h_new,) + tuple(output[1:])
            return h_new
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
