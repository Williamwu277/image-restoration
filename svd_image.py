"""Compare five low-rank SVD approximations of a color image."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

INK = "#14334b"
MUTED = "#475c6d"


@dataclass
class RankResult:
    rank: int
    image: np.ndarray
    pixel_errors: np.ndarray
    relative_error: float
    svd_bytes: int
    png_bytes: int

    def savings(self, original_bytes):
        return 1 - self.svd_bytes / original_bytes


def load_image(path, max_size):
    """Fit the image inside a square, preserving its aspect ratio."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(image.convert("RGB"))


def choose_default_ranks(height, width):
    """Choose five ranks that target a smaller file than the raw pixels."""
    # Each rank adds h + w + 1 values per channel, at 4 bytes each.
    bytes_per_rank = 4 * (height + width + 1)
    byte_budget = 0.95 * height * width  # Leave 5% for file headers.
    max_rank = int(byte_budget / bytes_per_rank)

    if max_rank < 10:
        return [1, 2, 3, 4, max(5, max_rank)]
    return [round(k) for k in np.geomspace(2, max_rank, 5)]


def reconstruct_image(u, s, vt):
    """Compute U Σ Vᵀ for each channel and convert the result to RGB pixels."""
    scaled_u = u * s[:, None, :]  # Multiply each column by its singular value.
    channels = scaled_u @ vt
    rgb = np.moveaxis(channels, 0, -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def compare_ranks(image, ranks, output):
    """Compute one SVD per color channel and reuse it for every rank."""
    channels = np.moveaxis(image, -1, 0).astype(np.float32)
    u, s, vt = np.linalg.svd(channels, full_matrices=False)
    reference = image.astype(float)
    reference_norm = np.linalg.norm(reference)
    results = []

    for k in ranks:
        # Keep the k largest singular values and their corresponding vectors.
        u_k = u[:, :, :k]
        s_k = s[:, :k]
        vt_k = vt[:, :k, :]
        approximation = reconstruct_image(u_k, s_k, vt_k)

        difference = reference - approximation
        error = np.linalg.norm(difference) / reference_norm if reference_norm else 0.0
        pixel_errors = np.abs(difference).mean(axis=2)

        archive = output / f"rank_{k}.npz"
        preview = output / f"rank_{k}.png"
        np.savez(archive, u=u_k, s=s_k, vt=vt_k)
        Image.fromarray(approximation).save(preview)
        results.append(RankResult(
            rank=k, image=approximation, pixel_errors=pixel_errors, relative_error=error,
            svd_bytes=archive.stat().st_size, png_bytes=preview.stat().st_size,
        ))

    return results


def print_comparison(image, reference_bytes, results):
    height, width = image.shape[:2]
    print(f"Reference ({width} x {height}): {image.nbytes:,} raw RGB bytes, "
          f"{reference_bytes:,} PNG bytes")
    print("    k   Rel. err.     NPZ bytes   Saved/raw   Saved/PNG    PNG bytes")
    for result in results:
        print(
            f"{result.rank:5d} {result.relative_error:10.2%} {result.svd_bytes:13,} "
            f"{result.savings(image.nbytes):11.1%} {result.savings(reference_bytes):11.1%} "
            f"{result.png_bytes:12,}"
        )


def add_caption(axis, text, offset, bold=False):
    axis.annotate(
        text, (0.5, 0), xycoords="axes fraction", xytext=(0, offset),
        textcoords="offset points", ha="center", va="top",
        weight="bold" if bold else "normal", color=INK if bold else MUTED,
    )


def plot_comparison(image, reference_bytes, results, path, show):
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height, width = image.shape[:2]
    figure_height = 3 + 4.4 * np.clip(height / width, 0.55, 1.15)
    fig, axes = plt.subplots(2, len(results) + 1, figsize=(16, figure_height), facecolor="#f6f8fa")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.81, bottom=0.06, wspace=0.09, hspace=0.36)
    for axis in axes.flat:
        axis.set_axis_off()

    fig.text(0.025, 0.915, "Color image compression with SVD", fontsize=22, weight="bold", color=INK)
    fig.text(
        0.025, 0.865, f"{width} × {height} pixels   /   Rank k per color channel   /   "
        "Relative Frobenius error   /   SVD file savings vs. raw RGB", fontsize=12, color=MUTED,
    )

    original, legend = axes[:, 0]
    original.imshow(image)
    original.set_title("Reference", color=INK, weight="bold")
    add_caption(original, f"{image.nbytes / 1024:.1f} KiB raw RGB", -6)
    add_caption(original, f"{reference_bytes / 1024:.1f} KiB PNG", -21)

    for column, result in enumerate(results, start=1):
        top, bottom = axes[:, column]
        top.imshow(result.image)
        top.set_title(f"k = {result.rank}", color=INK, weight="bold")
        add_caption(top, f"{result.relative_error:.2%} error", -6, bold=True)
        saved = result.savings(image.nbytes)
        add_caption(top, f"{saved:.1%} saved" if saved >= 0 else f"{-saved:.1%} larger", -21)
        heatmap = bottom.imshow(result.pixel_errors, cmap="inferno", vmin=0, vmax=64)

    legend.text(0, 0.69, "Pixel differences", weight="bold", color=INK, fontsize=13)
    legend.text(0, 0.43, "Mean absolute change\nacross R, G and B", color=MUTED)
    bar = fig.colorbar(
        heatmap, cax=legend.inset_axes([0, 0.23, 0.91, 0.075]),
        orientation="horizontal", ticks=[0, 16, 32, 48, 64],
    )
    bar.set_ticklabels(["0", "16", "32", "48", "64+"])
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)


def read_inputs():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input image path")
    parser.add_argument("--size", type=int, default=256, help="maximum side in pixels (default 256)")
    parser.add_argument("--ranks", nargs=5, type=int, metavar="K", help="five distinct ranks")
    parser.add_argument("--output", type=Path, help="output folder (default results/IMAGE_NAME)")
    parser.add_argument("--no-show", action="store_true", help="save without opening a window")
    args = parser.parse_args()
    if args.size < 5:
        parser.error("--size must be at least 5")
    try:
        image = load_image(args.image, args.size)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    height, width = image.shape[:2]
    max_rank = min(height, width)
    if max_rank < 5:
        parser.error("both dimensions must be at least 5 pixels after resizing")
    ranks = sorted(args.ranks) if args.ranks else choose_default_ranks(height, width)
    if len(set(ranks)) != 5 or ranks[0] < 1 or ranks[-1] > max_rank:
        parser.error(f"choose five different ranks between 1 and {max_rank}")
    return args, image, ranks


def main():
    args, image, ranks = read_inputs()
    output = args.output or Path("results") / args.image.stem
    reference = output / "reference.png"
    comparison = output / "comparison.png"
    targets = [reference, comparison] + [output / f"rank_{k}.png" for k in ranks]
    if args.image.resolve() in {path.resolve() for path in targets}:
        raise SystemExit("choose another output folder to avoid overwriting the input")

    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(reference)
    reference_bytes = reference.stat().st_size
    results = compare_ranks(image, ranks, output)

    print(f"Source file: {args.image.stat().st_size:,} bytes")
    print_comparison(image, reference_bytes, results)
    plot_comparison(image, reference_bytes, results, comparison, not args.no_show)
    print(f"Comparison: {comparison}")


if __name__ == "__main__":
    main()
