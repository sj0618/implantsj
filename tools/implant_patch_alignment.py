"""Align implant crops and compare ViT tokens within corresponding mask regions."""

import cv2
import numpy as np
import torch
from PIL import Image

from unet_implant_parts_local import parts_from_mask


def align_crop(image, mask, size=224, *, measure_quality=False):
    """Return aligned crop, region map, end-width ratio, and optional sharpness/border statistics."""
    height, width = image.shape[:2]
    scale = min(1.0, 384 / max(height, width))
    frame = (max(1, round(width * scale)), max(1, round(height * scale)))
    image = cv2.resize(image, frame, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask.astype(np.uint8), frame, interpolation=cv2.INTER_NEAREST)
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count == 1 or stats[1:, cv2.CC_STAT_AREA].max() < 50:
        blank = np.zeros((size, size), np.uint8)
        return np.asarray(Image.fromarray(image).resize((size, size))), blank, np.nan, None

    mask = components == (1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    parts, width_ratio = parts_from_mask(mask)
    ys, xs = np.nonzero(mask)
    points = np.column_stack((xs, ys))
    _, axes = np.linalg.eigh(np.cov(points.T))
    down = axes[:, -1]
    # Use the same neck-to-apex direction as the existing part masks.
    labels = parts[ys, xs]
    direction = points[labels == 3].mean(axis=0) - points[labels == 1].mean(axis=0)
    if down @ direction < 0:
        down = -down
    rotation = np.array([[down[1], -down[0]], down])
    coords = points @ rotation.T
    low, high = coords.min(axis=0), coords.max(axis=0)
    scale = (0.80 * size) / max((high - low).max(), 1)
    affine = np.column_stack((scale * rotation, size / 2 - scale * (low + high) / 2))
    fill = tuple(float(v) for v in np.median(image.reshape(-1, 3), axis=0))
    aligned = cv2.warpAffine(image, affine, (size, size), borderValue=fill)
    regions = cv2.warpAffine(parts.astype(np.uint8), affine, (size, size), flags=cv2.INTER_NEAREST)
    quality = measure_part_quality(aligned, regions, parts) if measure_quality else None
    return aligned, regions, width_ratio, quality


def measure_part_quality(image, regions, original_regions):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    laplacian = cv2.Laplacian(smooth, cv2.CV_32F)
    margin = max(1, round(0.02 * min(original_regions.shape)))
    border = np.ones(original_regions.shape, dtype=bool)
    border[margin:-margin, margin:-margin] = False
    stats = np.full((3, 2), np.nan, dtype=np.float32)
    for i in range(3):
        part = i + 1
        original = original_regions == part
        if original.any():
            stats[i, 1] = (original & border).sum() / original.sum()
        interior = cv2.erode((regions == part).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if interior.sum() >= 16:
            stats[i, 0] = np.sqrt(np.mean(laplacian[interior] ** 2)) / (0.05 + gray[interior].std())
    return stats


def gallery_quality_weights(quality, domains):
    """Calibrate sharpness per domain and region using only eligible gallery images."""
    weights = np.ones(quality.shape[:2], dtype=np.float32)
    for i in range(3):
        sharpness = quality[:, i, 0]
        valid = np.isfinite(sharpness)
        for domain in np.unique(domains):
            take = valid & (domains == domain)
            reference = sharpness[take] if take.sum() >= 20 else sharpness[valid]
            if len(reference) >= 20:
                low, high = np.percentile(reference, [20, 80])
                if high > low:
                    sharp = np.clip((sharpness[take] - low) / (high - low), 0, 1)
                    weights[take, i] = 0.95 + 0.05 * sharp
    # Border contact is a proxy for a crop cutting through a part.
    border = np.nan_to_num(quality[:, :, 1], nan=0)
    return weights * (1 - 0.10 * np.clip(border / 0.08, 0, 1))


def region_tokens(regions, grid):
    """Keep a region in a token when it fills at least 1/8 of its image cell."""
    cell = regions.shape[-1] // grid
    cells = regions.reshape(len(regions), grid, cell, grid, cell)
    coverage = torch.stack([(cells == k).float().mean(dim=(2, 4)) for k in (1, 2, 3)], dim=-1)
    return coverage.flatten(1, 2) >= 0.125


def region_scores(query, gallery, query_regions, gallery_regions, fallback, gallery_weights=None):
    """Score foreground, same regions, and optionally quality-adjusted same regions."""
    if not len(gallery):
        return fallback, fallback, fallback if gallery_weights is not None else None
    similarity = query @ gallery.T
    q_fg, g_fg = query_regions.any(-1), gallery_regions.any(-1)
    fg_best = similarity.masked_fill(~g_fg, -2).amax(-1)
    fg_score = (fg_best * q_fg).sum(-1) / q_fg.sum(-1).clamp_min(1)
    fg_score = torch.where(q_fg.any(-1) & g_fg.any(), fg_score, fallback)

    count = query_regions.sum(dim=1)
    shared = (count > 0) & gallery_regions.any(dim=0)

    def aggregate(scores):
        best = scores.masked_fill(~gallery_regions, -2).amax(-2)
        part_score = (best * query_regions).sum(dim=1) / count.clamp_min(1)
        score = (part_score * shared).sum(dim=1) / shared.sum(dim=1).clamp_min(1)
        return torch.where(shared.any(dim=1), score, fallback)

    scores = similarity.unsqueeze(-1)
    regional = aggregate(scores)
    # Scale shifted cosine so even negative matches cannot improve when quality falls.
    weighted = aggregate((scores + 1) * gallery_weights - 1) if gallery_weights is not None else None
    return fg_score, regional, weighted


def selfcheck():
    mask = np.zeros((96, 160), np.uint8)
    cv2.fillConvexPoly(mask, np.array([[15, 25], [145, 42], [145, 53], [15, 70]]), 1)
    cv2.circle(mask, (110, 10), 5, 1)
    image = np.repeat((mask * 200)[..., None], 3, axis=-1)
    for src, seg in ((image, mask), (image[:, ::-1], mask[:, ::-1])):
        aligned, regions, ratio, _ = align_crop(src, seg)
        assert aligned.shape == (224, 224, 3)
        assert 0 < ratio < 0.8
        neck_y = np.where(regions == 1)[0].mean()
        apex_y = np.where(regions == 3)[0].mean()
        assert neck_y < apex_y
        assert region_tokens(torch.from_numpy(regions[None]), 7).any(dim=1).all()
    _, blank, ratio, _ = align_crop(image, np.zeros_like(mask))
    assert not blank.any() and np.isnan(ratio)

    gallery = torch.eye(3)
    flags = gallery.bool()
    query = gallery[[2, 1, 0]][None]
    fallback = torch.tensor([-0.5])
    foreground, regional, weighted = region_scores(query, gallery, flags[None], flags, fallback, torch.ones_like(gallery))
    assert torch.allclose(foreground, torch.ones(1))
    assert torch.allclose(regional, torch.tensor([1 / 3]))
    assert torch.equal(weighted, regional)
    weights = torch.ones_like(gallery)
    weights[1, 1] = 0.9
    _, regional, weighted = region_scores(query, gallery, flags[None], flags, fallback, weights)
    assert torch.allclose(regional - weighted, torch.tensor([0.2 / 3]))
    for score in region_scores(query, gallery, torch.zeros_like(flags[None]), flags, fallback, weights):
        assert torch.equal(score, fallback)
    for score in region_scores(query, gallery[:0], flags[None], flags[:0], fallback, weights[:0]):
        assert torch.equal(score, fallback)

    pattern = (np.indices((224, 224))[1] // 3 % 2 * 255).astype(np.uint8)
    sharp = np.repeat(pattern[..., None], 3, axis=-1)
    blur = cv2.GaussianBlur(sharp, (13, 13), 4)
    cropped = np.zeros_like(pattern)
    cropped[10:60, :80] = 1
    for raw, clip in ((cropped, True), (np.roll(cropped, 20, axis=1), False)):
        sharp_stats = measure_part_quality(sharp, raw, raw)
        blurred_stats = measure_part_quality(blur, raw, raw)
        assert sharp_stats[0, 0] > blurred_stats[0, 0]
        assert bool(sharp_stats[0, 1] > 0) == clip
    sample_quality = np.zeros((40, 3, 2), dtype=np.float32)
    sample_quality[:, 0, 0] = np.arange(40)
    sample_quality[0, 0, 1] = 0.08
    w = gallery_quality_weights(sample_quality, np.repeat("test", 40))
    assert np.isclose(w[0, 0], 0.855) and w[-1, 0] == 1 and np.all(w[:, 1:] == 1)
    print("alignment and region matching selfcheck ok")


if __name__ == "__main__":
    selfcheck()
