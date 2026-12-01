_COMMON_VARIANT = dict(
    depth=12,
    mlp_ratio=4,
    ffn_layer="mlp",
    block_chunks=0,
    qkv_bias=True,
    proj_bias=True,
    ffn_bias=True,
)

_DINOV2_VARIANT = {
    **_COMMON_VARIANT,
    "patch_size": 14,
    "img_size": 518,
    "init_values": 1e-5,
}

_small_variant = dict(_DINOV2_VARIANT, embed_dim=384, num_heads=6)
_small_dino = "dinov2_vits14"

_base_variant = dict(_DINOV2_VARIANT, embed_dim=768, num_heads=12, out_indices=[7, 11, 14, 17])
_base_dino = "dinov2_vitb14"

_large_variant = dict(_DINOV2_VARIANT, embed_dim=1024, depth=24, num_heads=16)
_large_dino = "dinov2_vitl14"


def _patch16_variant(embed_dim):
    return dict(
        _COMMON_VARIANT,
        patch_size=16,
        embed_dim=embed_dim,
        num_heads=12,
        img_size=224,
        init_values=0,
        out_indices=[7, 11, 14, 17],
    )


_clip_variant = _patch16_variant(embed_dim=768)
_dinov1_variant = _patch16_variant(embed_dim=384)

DINO_VARIANTS = {
    "s": (_small_dino, _small_variant),
    "b": (_base_dino, _base_variant),
    "l": (_large_dino, _large_variant),
}
