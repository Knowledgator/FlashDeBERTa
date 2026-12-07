"""
FlashDeBERTa kernels for OmniDeBERTa, the DeBERTa encoder for text, images and speech
(``knowledgator/OmniDeBERTa-*`` on the Hugging Face Hub).

The OmniDeBERTa modeling code is loaded from the Hub with ``trust_remote_code=True``. This module swaps the
attention, encoder and model classes of a loaded OmniDeBERTa for versions that compute disentangled attention
with the FlashDeBERTa kernels, so the weights and outputs stay the same while no ``(batch, heads, length, length)``
position bias is built. Image patches keep their 2-D relative positions through the ``positions`` argument of the
kernels.

    from flashdeberta import FlashOmniDebertaModel

    model = FlashOmniDebertaModel.from_pretrained(
        "knowledgator/OmniDeBERTa-300M-A115M-Embedder", dtype=torch.bfloat16
    ).cuda()

A model loaded by another library (Sentence Transformers, mteb) is switched in place with ``flashify``:

    from flashdeberta import flashify

    model = flashify(SentenceTransformer("knowledgator/OmniDeBERTa-300M-A115M-Embedder", trust_remote_code=True))

Training works too (the kernels have a backward), without attention dropout and attention weights. Padded
batches must be padded on the right, as the OmniDeBERTa processor does.
"""

import torch
from torch import nn
import transformers

from .ops.flash_attention import flash_attention_with_disentangled


class _FlashSelfAttention:
    def forward(self, hidden_states, attention_mask=None, relative_pos=None, rel_embeddings=None, **kwargs):
        """
        Called by the flash encoder: ``attention_mask`` is the ``(batch,)`` int32 number of real tokens of every
        row, ``relative_pos`` is ``(positions, span)`` in a layer with 2-D positions and None otherwise.
        """
        if self.training and self.config.attention_probs_dropout_prob > 0:
            raise RuntimeError("FlashOmniDeberta has no attention dropout: set attention_probs_dropout_prob=0")
        batch, length, _ = hidden_states.shape
        query = self.split_heads(self.query_proj(hidden_states)).contiguous()
        key = self.split_heads(self.key_proj(hidden_states)).contiguous()
        value = self.split_heads(self.value_proj(hidden_states)).contiguous()

        pos_key = pos_query = None
        if self.pos_att_type:
            rel_embeddings = rel_embeddings[: 2 * self.pos_ebd_size][None]
            if "c2p" in self.pos_att_type:
                pos_key = self.split_heads((self.key_proj if self.share_att_key else self.pos_key_proj)(rel_embeddings))
                # centred position keys, as in the eager attention (exact, keeps half precision)
                pos_key = (pos_key - pos_key.mean(-2, keepdim=True)).contiguous()
            if "p2c" in self.pos_att_type:
                pos_query = self.split_heads(
                    (self.query_proj if self.share_att_key else self.pos_query_proj)(rel_embeddings)
                ).contiguous()

        sm_scale = 1 / self.scale
        if query.dtype == torch.float16:
            # the released checkpoints were trained in bf16: their unscaled q.k can exceed the fp16 range, so in
            # fp16 the scale is applied before the products (to q for c2p and q.k, to the position queries for p2c)
            query = (query * sm_scale).contiguous()
            if pos_query is not None:
                pos_query = (pos_query * sm_scale).contiguous()
            sm_scale = 1.0

        positions, span = relative_pos if relative_pos is not None else (None, None)
        max_relative_positions = self.config.max_relative_positions
        if max_relative_positions < 1:
            max_relative_positions = self.config.max_position_embeddings
        output = flash_attention_with_disentangled(
            query,
            key,
            value,
            attention_mask,
            pos_key,
            pos_query,
            False,
            sm_scale,
            self.config.position_buckets,
            max_relative_positions,
            positions=positions,
            position_span=span,
        )
        return output.transpose(1, 2).reshape(batch, length, -1), None


class _FlashEncoder:
    def forward(self, hidden_states, attention_mask=None, positions_2d=None, routing=None, **kwargs):
        lengths = self._flash_lengths
        rel_embeddings = self.get_rel_embedding()
        grid = None
        if positions_2d is not None:
            # positions grow along a row, so the last real token holds the largest one
            last = positions_2d.gather(1, (lengths.long() - 1).clamp_min(0)[:, None])
            grid = (positions_2d.to(torch.int32).contiguous(), int(last.max()) + 1)
        for index, layer in enumerate(self.layer, start=1):
            positions = grid if index in self.relative_2d_layers else None
            hidden_states = layer(hidden_states, lengths, positions, rel_embeddings, routing, **kwargs)
        return hidden_states


class _FlashModel:
    def forward(self, input_ids, attention_mask=None, *args, **kwargs):
        length = input_ids.shape[1]
        if attention_mask is None:
            lengths = torch.full((input_ids.shape[0],), length, dtype=torch.int32, device=input_ids.device)
        else:
            mask = attention_mask.bool()
            lengths = mask.sum(-1).to(torch.int32)
            right = torch.arange(length, device=mask.device)[None] < lengths[:, None]
            if not torch.equal(mask, right):
                raise ValueError("FlashOmniDeberta needs right padding (attention_mask 1 ... 1 0 ... 0)")
        self.encoder._flash_lengths = lengths
        try:
            return super().forward(input_ids, attention_mask, *args, **kwargs)
        finally:
            self.encoder._flash_lengths = None


# matched by class name, so the swap works for the remote code of any OmniDeBERTa checkpoint
_MIXINS = {
    "OmniDebertaModel": _FlashModel,
    "OmniDebertaEncoder": _FlashEncoder,
    "OmniDebertaSelfAttention": _FlashSelfAttention,
}
_FLASH_CLASSES = {}


def _flash_class(cls):
    if cls not in _FLASH_CLASSES:
        # same name, module and qualname as the original, so save_pretrained writes a plain OmniDeBERTa checkpoint
        flash = type(cls.__name__, (_MIXINS[cls.__name__], cls), {"_flash_original": cls})
        flash.__module__, flash.__qualname__ = cls.__module__, cls.__qualname__
        _share_output_recording(cls, flash)
        _FLASH_CLASSES[cls] = flash
    return _FLASH_CLASSES[cls]


def _share_output_recording(cls, flash):
    """
    transformers looks up what ``output_hidden_states`` records by the model's class, so the swapped class gets the
    entry of the original one.
    """
    try:
        from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY
    except ImportError:
        return
    entry = dict.get(_CAN_RECORD_REGISTRY, str(cls))
    if entry is not None:
        dict.__setitem__(_CAN_RECORD_REGISTRY, str(flash), entry)


def flashify(model: nn.Module) -> nn.Module:
    """Switch every OmniDeBERTa encoder inside ``model`` to the FlashDeBERTa kernels, in place; returns ``model``."""
    found = False
    for module in model.modules():
        cls = type(module)
        if "_flash_original" in cls.__dict__:
            found |= cls.__name__ == "OmniDebertaModel"
        elif cls.__name__ in _MIXINS:
            module.__class__ = _flash_class(cls)
            found |= cls.__name__ == "OmniDebertaModel"
    if not found:
        raise ValueError("No OmniDebertaModel found in the given model")
    return model


def is_flash(model: nn.Module) -> bool:
    """Whether ``model`` contains an OmniDeBERTa encoder switched by ``flashify``."""
    return any("_flash_original" in type(module).__dict__ for module in model.modules())


def unflashify(model: nn.Module) -> nn.Module:
    """Undo ``flashify``."""
    for module in model.modules():
        original = type(module).__dict__.get("_flash_original")
        if original is not None:
            module.__class__ = original
    return model


class _FlashOmniDebertaLoader:
    """Loads an OmniDeBERTa checkpoint with its transformers auto class and switches it to the FlashDeBERTa kernels."""

    auto_class = None

    def __init__(self, *args, **kwargs):
        raise TypeError(f"Use {type(self).__name__}.from_pretrained(...)")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        kwargs.setdefault("trust_remote_code", True)
        auto = getattr(transformers, cls.auto_class)
        return flashify(auto.from_pretrained(pretrained_model_name_or_path, *args, **kwargs))


class FlashOmniDebertaModel(_FlashOmniDebertaLoader):
    """The encoder; ``pooler_output`` is the embedding of the input."""

    auto_class = "AutoModel"


class FlashOmniDebertaForMaskedLM(_FlashOmniDebertaLoader):
    """Masked language modelling and generation (captions, transcripts) of the Base model."""

    auto_class = "AutoModelForMaskedLM"


class FlashOmniDebertaForReplacedTokenDetection(_FlashOmniDebertaLoader):
    """The replaced-token-detection head of the Discriminator."""

    auto_class = "AutoModelForPreTraining"


class FlashOmniDebertaForSequenceClassification(_FlashOmniDebertaLoader):
    auto_class = "AutoModelForSequenceClassification"


class FlashOmniDebertaForTokenClassification(_FlashOmniDebertaLoader):
    auto_class = "AutoModelForTokenClassification"


class FlashOmniDebertaForQuestionAnswering(_FlashOmniDebertaLoader):
    auto_class = "AutoModelForQuestionAnswering"


class FlashOmniDebertaForImageSegmentation(_FlashOmniDebertaLoader):
    """Referring and class segmentation of the Base model."""

    auto_class = "AutoModelForImageSegmentation"


__all__ = [
    "flashify",
    "unflashify",
    "is_flash",
    "FlashOmniDebertaModel",
    "FlashOmniDebertaForMaskedLM",
    "FlashOmniDebertaForReplacedTokenDetection",
    "FlashOmniDebertaForSequenceClassification",
    "FlashOmniDebertaForTokenClassification",
    "FlashOmniDebertaForQuestionAnswering",
    "FlashOmniDebertaForImageSegmentation",
]
