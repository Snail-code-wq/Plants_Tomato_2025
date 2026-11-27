"""Inference-only architecture and preprocessing configuration."""

default_scope = 'mmseg'
custom_imports = dict(
    imports=['mlla_release.backbone'], allow_failed_imports=False)

metainfo = dict(
    classes=('background', 'locule'),
    palette=[[0, 0, 0], [255, 255, 255]])

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[44.327, 23.321, 15.297],
        std=[79.506, 45.516, 33.817],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=255,
        size=(512, 512)),
    backbone=dict(
        type='MixVisionTransformer_MLLA_10',
        in_channels=3,
        embed_dims=32,
        num_stages=4,
        num_layers=[2, 2, 2, 2],
        num_heads=[1, 2, 5, 7],
        patch_sizes=[7, 3, 3, 3],
        strides=[4, 2, 2, 2],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.05,
        pretrained=None,
        init_cfg=None),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[32, 64, 160, 224],
        in_index=[0, 1, 2, 3],
        channels=224,
        dropout_ratio=0.1,
        num_classes=2,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False),
    train_cfg=dict(),
    test_cfg=dict(
        mode='slide', crop_size=(512, 512), stride=(256, 256)))

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(2048, 1024), keep_ratio=True),
    dict(type='PackSegInputs'),
]
