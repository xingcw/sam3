#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Labelme → SAM3 instance segmentation workflow.

1. Load a labelme JSON (image + shapes defining regions of interest as bboxes).
2. For each region bbox: crop the image, run SAM3 with a text prompt, get instance
   masks/boxes in crop space, then map them back to full-image coordinates.
3. Save all detected instance bboxes into a single labelme-format JSON so you can
   open it in labelme and refine the boxes.

Usage:
  python scripts/labelme_to_sam3_instances.py path/to/labelme.json --text-prompt "person" -o output.json
  # Or use each shape's label in labelme as the text prompt:
  python scripts/labelme_to_sam3_instances.py path/to/labelme.json --use-shape-labels -o output.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# SAM3 imports (optional at parse time so --help works without GPU)
def _get_sam3():
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    return build_sam3_image_model, Sam3Processor


# -----------------------------------------------------------------------------
# Labelme I/O
# -----------------------------------------------------------------------------

def shape_to_bbox(shape: dict) -> tuple[float, float, float, float] | None:
    """Get (x_min, y_min, x_max, y_max) from a labelme shape. Handles rectangle and polygon."""
    points = shape.get("points")
    if not points or len(points) < 2:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def load_labelme(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_labelme(data: dict[str, Any], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def bbox_to_labelme_shape(
    x_min: float, y_min: float, x_max: float, y_max: float,
    label: str,
    shape_type: str = "rectangle",
    group_id: int | None = None,
    flags: dict | None = None,
) -> dict[str, Any]:
    """Build a labelme shape for a rectangle (two diagonal corners)."""
    return {
        "label": label,
        "points": [[x_min, y_min], [x_max, y_max]],
        "shape_type": shape_type,
        "group_id": group_id,
        "flags": flags or {},
    }


# -----------------------------------------------------------------------------
# SAM3 inference
# -----------------------------------------------------------------------------

def run_sam3_on_full_image(
    processor,
    image: Image.Image,
    text_prompt: str,
) -> tuple[list[tuple[float, float, float, float]], list[float], np.ndarray | None]:
    """
    Run SAM3 on the full image with text prompt.
    Returns: (list of (x_min, y_min, x_max, y_max), list of scores, masks array [N, H, W]).
    """
    state = processor.set_image(image)
    state = processor.set_text_prompt(text_prompt, state)

    boxes = state.get("boxes")
    scores = state.get("scores")
    masks = state.get("masks")

    if boxes is None or scores is None:
        return [], [], None

    boxes = boxes.cpu().float().numpy()
    scores = scores.cpu().float().numpy().tolist()

    # Masks are [N, 1, H, W] boolean tensors
    if masks is not None:
        masks = masks.cpu().numpy().squeeze(1)  # [N, H, W]
    else:
        masks = None

    out_boxes = [
        (float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]))
        for i in range(len(boxes))
    ]
    return out_boxes, scores, masks


def box_intersection_ratio(
    box: tuple[float, float, float, float],
    roi: tuple[float, float, float, float],
) -> float:
    """Calculate the ratio of box area that intersects with ROI."""
    bx0, by0, bx1, by1 = box
    rx0, ry0, rx1, ry1 = roi

    # Intersection
    ix0 = max(bx0, rx0)
    iy0 = max(by0, ry0)
    ix1 = min(bx1, rx1)
    iy1 = min(by1, ry1)

    if ix0 >= ix1 or iy0 >= iy1:
        return 0.0

    inter_area = (ix1 - ix0) * (iy1 - iy0)
    box_area = (bx1 - bx0) * (by1 - by0)

    if box_area <= 0:
        return 0.0

    return inter_area / box_area


def filter_boxes_by_rois(
    boxes: list[tuple[float, float, float, float]],
    scores: list[float],
    rois: list[tuple[float, float, float, float]],
    min_intersection_ratio: float = 0.5,
    masks: np.ndarray | None = None,
) -> tuple[list[tuple[tuple[float, float, float, float], float, int]], np.ndarray | None, list[int]]:
    """
    Filter boxes to only include those that significantly overlap with any ROI.
    Returns: (list of (box, score, roi_index) tuples, filtered masks array, original indices).
    """
    results = []
    keep_indices = []
    for i, (box, score) in enumerate(zip(boxes, scores)):
        best_roi_idx = -1
        best_ratio = 0.0
        for roi_idx, roi in enumerate(rois):
            ratio = box_intersection_ratio(box, roi)
            if ratio > best_ratio:
                best_ratio = ratio
                best_roi_idx = roi_idx

        if best_ratio >= min_intersection_ratio:
            results.append((box, score, best_roi_idx))
            keep_indices.append(i)

    filtered_masks = None
    if masks is not None and len(keep_indices) > 0:
        filtered_masks = masks[keep_indices]

    return results, filtered_masks, keep_indices


def run_sam3_on_crop(
    processor,
    image: Image.Image,
    crop_bbox: tuple[int, int, int, int],
    text_prompt: str,
    crop_padding: int,
    img_w: int,
    img_h: int,
) -> tuple[list[tuple[float, float, float, float]], list[float], list[np.ndarray] | None]:
    """
    Crop image to bbox (with padding), run SAM3 with text prompt, return instance
    boxes, scores, and masks in full-image coordinates.

    crop_bbox: (x_min, y_min, x_max, y_max) in image pixels.
    Returns: (list of (x_min, y_min, x_max, y_max), list of scores, list of masks [H, W]).
    """
    x_min, y_min, x_max, y_max = crop_bbox
    # Add padding and clip to image
    pad = crop_padding
    c_min_x = max(0, x_min - pad)
    c_min_y = max(0, y_min - pad)
    c_max_x = min(img_w, x_max + pad)
    c_max_y = min(img_h, y_max + pad)
    crop = image.crop((c_min_x, c_min_y, c_max_x, c_max_y))
    crop_h, crop_w = crop.size[1], crop.size[0]

    state = processor.set_image(crop)
    state = processor.set_text_prompt(text_prompt, state)

    boxes = state.get("boxes")
    scores = state.get("scores")
    masks = state.get("masks")
    if boxes is None or scores is None:
        return [], [], None

    # Boxes are [x0,y0,x1,y1] in crop pixel coords; move to image coords
    boxes = boxes.cpu().float().numpy()
    scores = scores.cpu().float().numpy().tolist()
    # Offset by crop top-left
    boxes[:, 0] += c_min_x
    boxes[:, 1] += c_min_y
    boxes[:, 2] += c_min_x
    boxes[:, 3] += c_min_y

    # Clip to image (optional but safe)
    boxes[:, 0] = boxes[:, 0].clip(0, img_w)
    boxes[:, 1] = boxes[:, 1].clip(0, img_h)
    boxes[:, 2] = boxes[:, 2].clip(0, img_w)
    boxes[:, 3] = boxes[:, 3].clip(0, img_h)

    out_boxes = [
        (float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2]), float(boxes[i, 3]))
        for i in range(len(boxes))
    ]

    # Map masks from crop coordinates to full image coordinates
    out_masks = None
    if masks is not None:
        masks_np = masks.cpu().numpy()  # [N, 1, crop_h, crop_w] or [N, crop_h, crop_w]
        if masks_np.ndim == 4:
            masks_np = masks_np.squeeze(1)  # [N, crop_h, crop_w]
        
        # Create full-image masks
        full_masks = []
        for i in range(len(masks_np)):
            mask_crop = masks_np[i].astype(bool)  # [crop_h, crop_w]
            # Create full-size mask
            mask_full = np.zeros((img_h, img_w), dtype=bool)
            mask_full[c_min_y:c_max_y, c_min_x:c_max_x] = mask_crop
            full_masks.append(mask_full.astype(np.uint8) * 255)
        out_masks = full_masks

    return out_boxes, scores, out_masks


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run SAM3 instance segmentation on labelme regions and save bboxes to a new labelme JSON.",
    )
    p.add_argument(
        "labelme_json",
        type=Path,
        help="Path to the labelme JSON file (contains imagePath and shapes with region bboxes).",
    )
    p.add_argument(
        "--text-prompt",
        type=str,
        default=None,
        help="Text prompt for SAM3 (e.g. 'person', 'dog'). Used for all regions unless --use-shape-labels.",
    )
    p.add_argument(
        "--use-shape-labels",
        action="store_true",
        help="Use each shape's 'label' in the labelme file as the text prompt for that region.",
    )
    p.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output labelme JSON path. Default: same dir as input with suffix _sam3.json",
    )
    p.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="SAM3 confidence threshold (0–1). Default: 0.5",
    )
    p.add_argument(
        "--crop-padding",
        type=int,
        default=20,
        help="Pixels to pad around each region crop before running SAM3. Default: 20",
    )
    p.add_argument(
        "--bpe-path",
        type=Path,
        default=None,
        help="Path to BPE vocab (default: use package asset).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for SAM3. Default: cuda if available",
    )
    p.add_argument(
        "--no-autocast",
        action="store_true",
        help="Disable autocast and use explicit dtype conversion instead. Recommended for RTX 5090/Blackwell GPUs.",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Data type for inference. Default: bfloat16. Try float16 if bfloat16 causes issues on your GPU.",
    )
    p.add_argument(
        "--visualize",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save a visualization image showing input ROIs and detected boxes (e.g., --visualize output.png)",
    )
    p.add_argument(
        "--full-image",
        action="store_true",
        help="Run SAM3 on the full image instead of cropping to each ROI. "
             "Detections are then filtered to only include boxes overlapping with ROIs. "
             "This often gives better results as the model has more context.",
    )
    p.add_argument(
        "--min-overlap",
        type=float,
        default=0.5,
        help="When using --full-image, minimum fraction of a detected box that must "
             "overlap with an ROI to be included (0-1). Default: 0.5",
    )
    p.add_argument(
        "--save-masks",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save segmentation masks as a .npz file (contains 'masks' array [N,H,W] and 'labels' list)",
    )
    p.add_argument(
        "--mask-overlay",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save a visualization of masks overlaid on the original image",
    )
    p.add_argument(
        "--binary-masks",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save a visualization of all binary masks (combined and instance-colored)",
    )
    p.add_argument(
        "--save-mask-png",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save a combined white mask PNG (white for buildings, transparent background). "
             "Useful for overlaying multiple building masks on the bird's eye view.",
    )
    p.add_argument(
        "--visualize-mask",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save a visualization showing the white mask overlaid on the original image "
             "for visual verification. If not specified but --save-mask-png is used, "
             "automatically saves to results/mask_verification.png",
    )
    return p.parse_args()


def visualize_results(
    image: Image.Image,
    input_shapes: list[dict],
    output_shapes: list[dict],
    output_path: Path,
) -> None:
    """Create a side-by-side visualization of input ROIs and SAM3 detections."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))

    # Left: Input regions (ROIs)
    ax1 = axes[0]
    ax1.imshow(image)
    ax1.set_title("Input: Labelme ROIs (regions to search)", fontsize=12)

    for i, shape in enumerate(input_shapes):
        points = shape["points"]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x_min, y_min = min(xs), min(ys)
        x_max, y_max = max(xs), max(ys)

        color = plt.cm.Set1.colors[i % 9]
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=3, edgecolor=color, facecolor=color, alpha=0.2
        )
        ax1.add_patch(rect)
        rect_border = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=3, edgecolor=color, facecolor='none'
        )
        ax1.add_patch(rect_border)
        ax1.text(x_min + 5, y_min + 20, f"Region {i}", fontsize=10, color='white',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.8))
    ax1.axis('off')

    # Right: SAM3 detections
    ax2 = axes[1]
    ax2.imshow(image)
    ax2.set_title(f"Output: SAM3 Detections ({len(output_shapes)} objects)", fontsize=12)

    colors = plt.cm.tab10.colors
    for i, shape in enumerate(output_shapes):
        label = shape["label"]
        points = shape["points"]
        x_min, y_min = points[0]
        x_max, y_max = points[1]

        # Extract region index from label (e.g., "building_2_0" -> region 2)
        parts = label.split("_")
        region_idx = int(parts[-2]) if len(parts) >= 2 and parts[-2].isdigit() else 0

        color = colors[region_idx % len(colors)]

        # Filled rectangle with transparency
        rect_fill = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=0, facecolor=color, alpha=0.3
        )
        ax2.add_patch(rect_fill)

        # Border
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax2.add_patch(rect)

        # Label (show instance index only for cleaner display)
        instance_label = parts[-1] if len(parts) >= 1 else str(i)
        ax2.text(x_min, y_min - 3, f"{region_idx}_{instance_label}", fontsize=8, color='white',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.8))

    ax2.axis('off')

    plt.suptitle("SAM3 Detection Results", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved visualization to {output_path}")


def visualize_mask_overlay(
    image: Image.Image,
    masks: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    labels: list[str],
    scores: list[float],
    output_path: Path,
) -> None:
    """Create a visualization of segmentation masks overlaid on the image."""
    img_array = np.array(image)
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    ax.imshow(img_array)

    # Create colormap for different instances
    colors = plt.cm.tab20.colors
    n_masks = len(masks)

    # Create combined mask overlay
    overlay = np.zeros((*img_array.shape[:2], 4), dtype=np.float32)

    for i, (mask, box, label, score) in enumerate(zip(masks, boxes, labels, scores)):
        color = colors[i % len(colors)]

        # Add mask to overlay with transparency
        mask_bool = mask.astype(bool)
        overlay[mask_bool, :3] = color[:3]
        overlay[mask_bool, 3] = 0.5  # alpha

        # Draw bounding box
        x_min, y_min, x_max, y_max = box
        rect = patches.Rectangle(
            (x_min, y_min), x_max - x_min, y_max - y_min,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)

        # Add label with score
        ax.text(x_min, y_min - 5, f"{label} ({score:.2f})", fontsize=7, color='white',
                bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.8))

    ax.imshow(overlay)
    ax.set_title(f"SAM3 Segmentation Masks ({n_masks} objects)", fontsize=14)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved mask overlay visualization to {output_path}")


def save_white_mask_png(
    masks: list[np.ndarray],
    img_h: int,
    img_w: int,
    output_path: Path,
) -> None:
    """
    Save a combined white mask PNG with transparency.
    White (255) where buildings are detected, transparent (0 alpha) elsewhere.
    """
    if len(masks) == 0:
        print("No masks to save")
        return
    
    # Combine all masks (union)
    combined_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for mask in masks:
        # SAM3 masks are typically boolean (True/False) or 0/1.
        # Treat any non-zero value as foreground.
        if mask.dtype == bool:
            mask_binary = mask.astype(np.uint8) * 255
        else:
            mask_binary = (mask > 0).astype(np.uint8) * 255
        combined_mask = np.maximum(combined_mask, mask_binary)
    
    # Create RGBA image: white where mask is, transparent elsewhere
    rgba = np.zeros((img_h, img_w, 4), dtype=np.uint8)
    rgba[:, :, 0] = combined_mask  # R = white
    rgba[:, :, 1] = combined_mask  # G = white
    rgba[:, :, 2] = combined_mask  # B = white
    rgba[:, :, 3] = combined_mask  # A = white (opaque where mask, transparent elsewhere)
    
    mask_img = Image.fromarray(rgba, mode='RGBA')
    mask_img.save(output_path, format='PNG')
    print(f"Saved white mask PNG ({len(masks)} masks combined) to {output_path}")


def visualize_mask_on_image(
    image: Image.Image,
    masks: list[np.ndarray],
    output_path: Path,
    alpha: float = 0.5,
) -> None:
    """
    Create a visualization showing the white mask overlaid on the original image.
    Useful for visually verifying mask alignment.
    """
    if len(masks) == 0:
        print("No masks to visualize")
        return
    
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    
    # Combine all masks (union)
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for mask in masks:
        if mask.dtype == bool:
            mask_binary = mask.astype(np.uint8) * 255
        else:
            mask_binary = (mask > 0).astype(np.uint8) * 255
        combined_mask = np.maximum(combined_mask, mask_binary)
    
    # Create overlay: white mask with transparency over original image
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Left: Original image
    axes[0].imshow(img_array)
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Right: Mask overlaid on image
    axes[1].imshow(img_array)
    # Overlay white mask with transparency
    overlay = np.zeros((h, w, 4), dtype=np.float32)
    overlay[:, :, :3] = 1.0  # White
    overlay[:, :, 3] = (combined_mask > 0).astype(np.float32) * alpha
    axes[1].imshow(overlay)
    axes[1].set_title(f"Mask Overlay ({len(masks)} objects, α={alpha})", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.suptitle("Mask Verification: White mask overlaid on original image", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved mask visualization to {output_path}")


def visualize_binary_masks(
    image: Image.Image,
    masks: np.ndarray,
    output_path: Path,
) -> None:
    """Create a visualization showing all binary masks with unique instance IDs."""
    img_array = np.array(image)
    h, w = img_array.shape[:2]
    n_masks = len(masks)

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    # Left: Original image
    axes[0].imshow(img_array)
    axes[0].set_title("Original Image", fontsize=12)
    axes[0].axis('off')

    # Middle: Combined binary mask (union of all masks)
    combined_binary = np.zeros((h, w), dtype=np.uint8)
    for mask in masks:
        combined_binary = np.maximum(combined_binary, mask.astype(np.uint8) * 255)
    axes[1].imshow(combined_binary, cmap='gray')
    axes[1].set_title(f"Combined Binary Mask ({n_masks} objects)", fontsize=12)
    axes[1].axis('off')

    # Right: Instance segmentation map (each mask gets unique color)
    # Use instance IDs: background=0, instances=1,2,3,...
    instance_map = np.zeros((h, w), dtype=np.int32)
    for i, mask in enumerate(masks):
        instance_map[mask.astype(bool)] = i + 1  # 1-indexed

    # Create a colorful visualization
    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    instance_rgb = np.zeros((h, w, 3), dtype=np.float32)
    for i in range(1, n_masks + 1):
        color = colors[(i - 1) % 20][:3]
        instance_rgb[instance_map == i] = color

    axes[2].imshow(instance_rgb)
    axes[2].set_title(f"Instance Segmentation ({n_masks} objects)", fontsize=12)
    axes[2].axis('off')

    plt.suptitle("SAM3 Binary Masks Visualization", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved binary masks visualization to {output_path}")


def main() -> None:
    args = parse_args()

    labelme_path = args.labelme_json
    if not labelme_path.is_file():
        raise FileNotFoundError(f"Labelme JSON not found: {labelme_path}")

    data = load_labelme(labelme_path)
    image_path = data.get("imagePath")
    if not image_path:
        raise ValueError("Labelme JSON has no 'imagePath'")
    # Resolve image path relative to the JSON file
    image_full = labelme_path.parent / image_path
    if not image_full.is_file():
        raise FileNotFoundError(f"Image not found: {image_full}")

    img_height = data.get("imageHeight")
    img_width = data.get("imageWidth")
    if img_height is None or img_width is None:
        raise ValueError("Labelme JSON must contain imageHeight and imageWidth")

    shapes = data.get("shapes", [])
    if not shapes:
        raise ValueError("No shapes in labelme JSON. Draw at least one region (rectangle or polygon).")

    # Decide text prompt per shape
    use_shape_labels = args.use_shape_labels
    global_prompt = args.text_prompt
    if use_shape_labels and not global_prompt:
        pass  # we'll use shape["label"] for each
    elif not use_shape_labels and global_prompt:
        pass  # we'll use global_prompt for all
    else:
        raise ValueError(
            "Specify exactly one of: --text-prompt <phrase> (same prompt for all regions), "
            "or --use-shape-labels (use each shape's label as the text prompt)."
        )

    # Extract region bboxes and optional per-region prompt
    regions: list[tuple[tuple[float, float, float, float], str]] = []
    for sh in shapes:
        bbox = shape_to_bbox(sh)
        if bbox is None:
            continue
        if use_shape_labels:
            prompt = sh.get("label", "").strip() or "object"
        else:
            prompt = global_prompt
        regions.append((bbox, prompt))

    if not regions:
        raise ValueError("No valid region bboxes could be parsed from shapes.")

    # Create results directory
    results_dir = labelme_path.parent / "results"
    results_dir.mkdir(exist_ok=True)
    print(f"Output directory: {results_dir}")

    # Load image
    image = Image.open(image_full).convert("RGB")
    img_w, img_h = image.size
    if img_w != img_width or img_h != img_height:
        print(f"Warning: image size {img_w}x{img_h} != labelme imageWidth/imageHeight {img_width}x{img_height}; using image size.")

    # Determine dtype settings (matching notebook approach)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    target_dtype = dtype_map[args.dtype]

    # Enable TF32 on Ampere+ GPUs for better performance (same as notebook)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Match notebook: enter autocast and inference_mode ONCE and keep them active
    # for the entire session (model loading + inference). This is critical for
    # numerical consistency with the interactive notebook.
    if args.device == "cuda" and not args.no_autocast:
        torch.autocast("cuda", dtype=target_dtype).__enter__()
    torch.inference_mode().__enter__()

    # Build SAM3 model and processor (now inside autocast/inference_mode context)
    print("Loading SAM3 model...")
    build_sam3_image_model, Sam3Processor = _get_sam3()
    bpe_path = str(args.bpe_path) if args.bpe_path else None
    model = build_sam3_image_model(bpe_path=bpe_path, device=args.device)

    # When autocast is disabled, convert model to target dtype explicitly
    # This is needed for Blackwell GPUs (RTX 5090) which have cuBLAS issues with float32
    if args.no_autocast and target_dtype != torch.float32:
        print(f"Converting model to {args.dtype} (no-autocast mode)...")
        model = model.to(dtype=target_dtype)

    processor = Sam3Processor(model, device=args.device, confidence_threshold=args.confidence)

    # Run SAM3 and collect all instance bboxes
    all_shapes: list[dict[str, Any]] = []
    all_masks: list[np.ndarray] = []
    all_boxes_for_viz: list[tuple[float, float, float, float]] = []
    all_labels_for_viz: list[str] = []
    all_scores_for_viz: list[float] = []

    if args.full_image:
        # Full-image mode: run SAM3 once on the entire image, then filter by ROIs
        # Get unique prompts (in case --use-shape-labels has different labels)
        unique_prompts = list(set(prompt for _, prompt in regions))
        roi_bboxes = [bbox for bbox, _ in regions]

        for prompt in unique_prompts:
            print(f"Running SAM3 on full image with prompt='{prompt}'...")
            if args.device == "cuda":
                torch.cuda.empty_cache()

            boxes, scores, masks = run_sam3_on_full_image(
                processor=processor,
                image=image,
                text_prompt=prompt,
            )
            print(f"  -> {len(boxes)} total detections on full image")

            # Filter boxes by ROI overlap
            filtered, filtered_masks, _ = filter_boxes_by_rois(
                boxes=boxes,
                scores=scores,
                rois=roi_bboxes,
                min_intersection_ratio=args.min_overlap,
                masks=masks,
            )
            print(f"  -> {len(filtered)} detections within ROIs (min_overlap={args.min_overlap})")

            # Group by ROI for labeling
            roi_counts: dict[int, int] = {}
            for i, ((bx_min, by_min, bx_max, by_max), sc, roi_idx) in enumerate(filtered):
                instance_idx = roi_counts.get(roi_idx, 0)
                roi_counts[roi_idx] = instance_idx + 1
                label = f"{prompt}_{roi_idx}_{instance_idx}"
                all_shapes.append(
                    bbox_to_labelme_shape(bx_min, by_min, bx_max, by_max, label=label)
                )
                # Store for visualization
                all_boxes_for_viz.append((bx_min, by_min, bx_max, by_max))
                all_labels_for_viz.append(label)
                all_scores_for_viz.append(sc)
                if filtered_masks is not None:
                    all_masks.append(filtered_masks[i])

    else:
        # Crop mode: run SAM3 on each ROI crop separately
        for idx, ((x_min, y_min, x_max, y_max), text_prompt) in enumerate(regions):
            crop_bbox = (int(x_min), int(y_min), int(x_max), int(y_max))
            print(f"Region {idx + 1}/{len(regions)}: prompt='{text_prompt}', bbox={crop_bbox}")
            if args.device == "cuda":
                torch.cuda.empty_cache()
            boxes, scores, masks = run_sam3_on_crop(
                processor=processor,
                image=image,
                crop_bbox=crop_bbox,
                text_prompt=text_prompt,
                crop_padding=args.crop_padding,
                img_w=img_w,
                img_h=img_h,
            )
            for i, (bx_min, by_min, bx_max, by_max) in enumerate(boxes):
                sc = scores[i] if i < len(scores) else 0.0
                label = f"{text_prompt}_{idx}_{i}" if len(regions) > 1 or len(boxes) > 1 else text_prompt
                all_shapes.append(
                    bbox_to_labelme_shape(bx_min, by_min, bx_max, by_max, label=label)
                )
                # Store for visualization and mask export
                all_boxes_for_viz.append((bx_min, by_min, bx_max, by_max))
                all_labels_for_viz.append(label)
                all_scores_for_viz.append(sc)
                if masks is not None and i < len(masks):
                    all_masks.append(masks[i])
            print(f"  -> {len(boxes)} instances")

    # Build output labelme JSON (same image, new shapes only)
    out_data = {
        "version": data.get("version", "5.0.1"),
        "flags": data.get("flags", {}),
        "shapes": all_shapes,
        "imagePath": image_path,
        "imageData": data.get("imageData"),  # optional; omit to keep file small
        "imageHeight": img_height,
        "imageWidth": img_width,
    }
    if "imageData" in out_data and out_data["imageData"] is None:
        del out_data["imageData"]

    # Helper function to resolve output paths (relative paths go to results/, absolute paths stay as-is)
    def resolve_output_path(path: Path | None, default_name: str) -> Path | None:
        if path is None:
            return None
        if path.is_absolute():
            return path
        # Relative path: put in results/ folder
        return results_dir / path.name if path.name else results_dir / default_name

    out_path = args.output
    if out_path is None:
        out_path = results_dir / (labelme_path.stem + "_sam3.json")
    elif not out_path.is_absolute():
        out_path = results_dir / out_path.name
    save_labelme(out_data, out_path)
    print(f"Saved {len(all_shapes)} instance bboxes to {out_path}")
    print("Open this file in labelme to refine the boxes.")

    # Generate visualization if requested
    if args.visualize:
        viz_path = resolve_output_path(args.visualize, "visualization.png")
        visualize_results(
            image=image,
            input_shapes=shapes,  # original labelme shapes (ROIs)
            output_shapes=all_shapes,  # detected instance boxes
            output_path=viz_path,
        )

    # Save masks if requested (only available in full-image mode)
    if args.save_masks:
        if not args.full_image:
            print("Warning: --save-masks only works with --full-image mode")
        elif len(all_masks) > 0:
            masks_path = resolve_output_path(args.save_masks, "masks.npz")
            masks_array = np.stack(all_masks, axis=0)  # [N, H, W]
            np.savez_compressed(
                masks_path,
                masks=masks_array,
                labels=all_labels_for_viz,
                boxes=np.array(all_boxes_for_viz),
                scores=np.array(all_scores_for_viz),
            )
            print(f"Saved {len(all_masks)} masks to {masks_path}")
        else:
            print("No masks to save")

    # Generate mask overlay visualization if requested
    if args.mask_overlay:
        if not args.full_image:
            print("Warning: --mask-overlay only works with --full-image mode")
        elif len(all_masks) > 0:
            overlay_path = resolve_output_path(args.mask_overlay, "mask_overlay.png")
            masks_array = np.stack(all_masks, axis=0)
            visualize_mask_overlay(
                image=image,
                masks=masks_array,
                boxes=all_boxes_for_viz,
                labels=all_labels_for_viz,
                scores=all_scores_for_viz,
                output_path=overlay_path,
            )
        else:
            print("No masks to visualize")

    # Generate binary masks visualization if requested
    if args.binary_masks:
        if not args.full_image:
            print("Warning: --binary-masks only works with --full-image mode")
        elif len(all_masks) > 0:
            binary_path = resolve_output_path(args.binary_masks, "binary_masks.png")
            masks_array = np.stack(all_masks, axis=0)
            visualize_binary_masks(
                image=image,
                masks=masks_array,
                output_path=binary_path,
            )
        else:
            print("No masks to visualize")

    # Save white mask PNG if requested (works in both crop and full-image modes)
    if args.save_mask_png:
        if len(all_masks) > 0:
            mask_png_path = resolve_output_path(args.save_mask_png, "building_mask.png")
            save_white_mask_png(
                masks=all_masks,
                img_h=img_h,
                img_w=img_w,
                output_path=mask_png_path,
            )
        else:
            print("No masks to save as PNG")

    # Visualize mask on original image (for verification)
    # Auto-save if --save-mask-png was used but --visualize-mask not specified
    should_visualize = args.visualize_mask is not None or (args.save_mask_png is not None and len(all_masks) > 0)
    if should_visualize:
        if len(all_masks) > 0:
            if args.visualize_mask is not None:
                viz_mask_path = resolve_output_path(args.visualize_mask, "mask_verification.png")
            else:
                # Auto-generate name when --save-mask-png is used
                viz_mask_path = results_dir / "mask_verification.png"
            visualize_mask_on_image(
                image=image,
                masks=all_masks,
                output_path=viz_mask_path,
            )
        else:
            print("No masks to visualize")


if __name__ == "__main__":
    main()
