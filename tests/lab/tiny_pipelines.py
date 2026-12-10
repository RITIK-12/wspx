"""Tiny random-init Diffusers pipelines built from configs, with no downloads (the diffusion
conformance models): a two-expert Wan2.2-style image-to-video pipeline."""

from __future__ import annotations

from pathlib import Path

import torch


def _tokenizer(path: Path) -> object:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "</s>", "<unk>", "a", "probe", "cat", "anime", "photo", "of", "the"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def wan22_i2v(path: Path, *, seed: int = 0) -> Path:
    """A Wan2.2 A14B-style image-to-video pipeline: two experts, a switch point, saved as
    Diffusers saves it (``model_index.json`` and a folder per component)."""
    from diffusers import (
        AutoencoderKLWan,
        FlowMatchEulerDiscreteScheduler,
        WanImageToVideoPipeline,
        WanTransformer3DModel,
    )
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(seed)
    vae = AutoencoderKLWan(
        base_dim=3,
        z_dim=16,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
    )
    text = UMT5EncoderModel(
        UMT5Config(
            vocab_size=10,
            d_model=16,
            d_kv=4,
            d_ff=32,
            num_layers=1,
            num_heads=2,
            relative_attention_num_buckets=8,
            pad_token_id=0,
            eos_token_id=1,
        )
    )

    def expert() -> WanTransformer3DModel:
        return WanTransformer3DModel(
            patch_size=(1, 2, 2),
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=36,
            out_channels=16,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=2,
            cross_attn_norm=True,
            qk_norm="rms_norm_across_heads",
            rope_max_seq_len=32,
        )

    pipe = WanImageToVideoPipeline(
        tokenizer=_tokenizer(path),
        text_encoder=text,
        vae=vae,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0),
        transformer=expert(),
        transformer_2=expert(),
        boundary_ratio=0.875,
    )
    pipe.save_pretrained(str(path))
    return path
