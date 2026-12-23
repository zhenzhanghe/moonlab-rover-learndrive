"""Compose the final public banner from the archived NASA Apollo 15 LRV image."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SOURCE = ASSETS / "nasa_7022585_apollo15_lrv.jpg"
OUTPUT = ASSETS / "moonlab_learndrive_banner.png"

WIDTH = 2200
HEIGHT = 600
NAVY = (5, 17, 31)
ICE = (87, 190, 232)
WHITE = (241, 247, 252)
MUTED = (187, 204, 218)


def load_font(candidates, size):
    """Load a local font with a Pillow fallback."""
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.truetype("DejaVuSans.ttf", size)


def smoothstep(value):
    """Return a smooth interpolation factor in [0, 1]."""
    value = max(0.0, min(1.0, value))
    return value * value * (3.0 - 2.0 * value)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing NASA source image: {SOURCE}")

    banner = Image.new("RGB", (WIDTH, HEIGHT), NAVY)

    with Image.open(SOURCE) as photo:
        photo = photo.convert("RGB")
        # Preserve the complete side view of the LRV while creating a wide panel.
        crop_box = (0, 385, 3000, 1670)
        panel = photo.crop(crop_box).resize((1400, HEIGHT), Image.Resampling.LANCZOS)
        panel = panel.filter(ImageFilter.UnsharpMask(radius=1.2, percent=80, threshold=3))
        panel_mask = Image.new("L", panel.size, 0)
        mask_pixels = panel_mask.load()
        for x in range(panel.width):
            mask_pixels_panel_column = int(255 * smoothstep((x - 20) / 650))
            for y in range(panel.height):
                mask_pixels[x, y] = mask_pixels_panel_column
        banner.paste(panel, (800, 0), panel_mask)

    # Blend the archival photograph into a deep navy field for readable typography.
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    pixels = overlay.load()
    for x in range(WIDTH):
        if x <= 500:
            alpha = 255
        elif x >= 1400:
            alpha = 0
        else:
            alpha = int(255 * (1.0 - smoothstep((x - 500) / (1400 - 500))))
        for y in range(HEIGHT):
            pixels[x, y] = (*NAVY, alpha)
    banner = Image.alpha_composite(banner.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(banner)
    title_font = load_font(
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        70,
    )
    subtitle_font = load_font(
        [
            r"C:\Windows\Fonts\segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        29,
    )
    eyebrow_font = load_font(
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        15,
    )

    left = 116
    draw.rounded_rectangle((left, 124, left + 72, 129), radius=2, fill=ICE)

    title = "MoonLab-LearnDrive"
    subtitle = "Learning-Based Adaptive Mobility Control for Lunar Rovers"
    eyebrow = "ROBOT LEARNING  /  CONTROL  /  KINEMATIC SIMULATION"

    # A restrained shadow keeps the typography clear over the blended image.
    draw.text((left + 2, 174), title, font=title_font, fill=(0, 0, 0, 150))
    draw.text((left, 170), title, font=title_font, fill=WHITE)
    draw.text((left + 2, 270), subtitle, font=subtitle_font, fill=(0, 0, 0, 130))
    draw.text((left, 267), subtitle, font=subtitle_font, fill=MUTED)
    draw.text((left, 334), eyebrow, font=eyebrow_font, fill=ICE)

    OUTPUT.parent.mkdir(exist_ok=True)
    banner.save(OUTPUT, format="PNG", optimize=True)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
