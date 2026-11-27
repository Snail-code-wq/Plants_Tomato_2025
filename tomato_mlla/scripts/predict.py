"""Run inference on one image or all supported images in a directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / 'configs' / 'inference.py'
DEFAULT_CHECKPOINT = PACKAGE_ROOT / 'weights' / 'tomato_locule_mlla.pth'
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def load_model(config_path: Path = DEFAULT_CONFIG,
               checkpoint_path: Path = DEFAULT_CHECKPOINT,
               device: str | None = None):
    """Build the model and require an exact state-dict match."""
    package_root = str(PACKAGE_ROOT)
    if package_root not in sys.path:
        sys.path.insert(0, package_root)

    # Import first so the custom backbone is registered in the MMSeg registry.
    import mlla_release  # noqa: F401
    from mmengine.config import Config
    from mmseg.apis import inference_model
    from mmseg.registry import MODELS
    from mmseg.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(config_path))
    model = MODELS.build(cfg.model)
    checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.dataset_meta = checkpoint['meta']['dataset_meta']
    model.cfg = cfg
    if device is None:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()
    return model, inference_model


def predict_one(model, inference_model, image_path: Path) -> np.ndarray:
    result = inference_model(model, str(image_path))
    mask = result.pred_sem_seg.data.squeeze().detach().cpu().numpy()
    if mask.ndim != 2:
        raise RuntimeError(f'Unexpected prediction shape for {image_path}: {mask.shape}')
    return mask.astype(np.uint8, copy=False)


def save_overlay(image_path: Path, mask: np.ndarray, output_path: Path) -> None:
    rgb = np.asarray(Image.open(image_path).convert('RGB'))
    if rgb.shape[:2] != mask.shape:
        raise ValueError(f'Image/mask size mismatch for {image_path}')
    overlay = rgb.copy()
    fg = mask == 1
    color = np.array([30, 220, 70], dtype=np.float32)
    overlay[fg] = (0.45 * overlay[fg] + 0.55 * color).astype(np.uint8)
    Image.fromarray(overlay).save(output_path)


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f'Unsupported image extension: {path.suffix}')
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    return sorted(p for p in path.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path,
                        help='Image file or directory of images.')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--device', default=None, help='cuda:0 or cpu; auto by default.')
    parser.add_argument('--overlay', action='store_true', help='Also save green overlays.')
    args = parser.parse_args()

    images = collect_images(args.input)
    if not images:
        raise FileNotFoundError(f'No images found under {args.input}')
    mask_dir = args.output_dir / 'masks'
    overlay_dir = args.output_dir / 'overlays'
    mask_dir.mkdir(parents=True, exist_ok=True)
    if args.overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    model, inference_model = load_model(args.config, args.checkpoint, args.device)
    for image_path in images:
        mask = predict_one(model, inference_model, image_path)
        Image.fromarray(mask, mode='L').save(mask_dir / f'{image_path.stem}.png')
        if args.overlay:
            save_overlay(image_path, mask, overlay_dir / f'{image_path.stem}.png')
        print(f'predicted: {image_path.name}')
    print(f'saved {len(images)} mask(s) to {mask_dir}')


if __name__ == '__main__':
    main()
