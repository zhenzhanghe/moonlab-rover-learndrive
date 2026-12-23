"""Compose the conceptual long-term MoonLab Research Vision graphic."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "assets" / "moonlab_research_vision.png"

WIDTH = 2400
HEIGHT = 1480

NAVY = (5, 17, 31)
CARD = (12, 33, 53)
DEEP = (7, 22, 37)
WHITE = (242, 248, 252)
TEXT = (207, 222, 234)
MUTED = (157, 184, 204)
ICE = (78, 168, 222)
GREEN = (92, 200, 161)
ORANGE = (243, 166, 74)
GRAY = (159, 181, 202)
GRID = (114, 145, 168)


def load_font(style, size):
    paths = {
        "bold": [
            r"C:\Windows\Fonts\segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "regular": [
            r"C:\Windows\Fonts\segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
    }
    for candidate in paths[style]:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError("No suitable local font found.")


def text_width(draw, text, font):
    bounds = draw.textbbox((0, 0), text, font=font)
    return bounds[2] - bounds[0]


def draw_card(canvas, box, accent, elevated=False):
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (box[0], box[1] + 10, box[2], box[3] + 14),
        28,
        fill=(0, 0, 0, 135),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    canvas.alpha_composite(shadow)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        box,
        28,
        fill=(18, 47, 70) if elevated else CARD,
        outline=accent,
        width=3 if elevated else 2,
    )


def draw_arrow(draw, x1, y1, x2, y2, color):
    draw.line((x1, y1, x2, y2), fill=color, width=6)
    if y2 != y1:
        direction = 1 if y2 > y1 else -1
        draw.polygon(
            [(x2 - 13, y2 - 20 * direction), (x2, y2), (x2 + 13, y2 - 20 * direction)],
            fill=color,
        )
    else:
        direction = 1 if x2 > x1 else -1
        draw.polygon(
            [(x2 - 20 * direction, y2 - 13), (x2, y2), (x2 - 20 * direction, y2 + 13)],
            fill=color,
        )


def tag(draw, x, y, text, accent, font):
    width = text_width(draw, text, font) + 34
    draw.rounded_rectangle(
        (x, y, x + width, y + 42),
        21,
        fill=(18, 54, 73),
        outline=accent,
        width=2,
    )
    draw.text((x + 17, y + 9), text, font=font, fill=(224, 239, 249))
    return width + 12


def draw_space_icon(draw, x, y):
    draw.rounded_rectangle((x, y, x + 150, y + 120), 18, fill=DEEP, outline=ICE, width=2)
    draw.arc((x + 15, y + 22, x + 130, y + 95), 200, 340, fill=GRAY, width=4)
    draw.arc((x + 20, y + 25, x + 140, y + 105), 15, 155, fill=ICE, width=3)
    draw.line((x + 35, y + 89, x + 75, y + 65, x + 116, y + 78), fill=ORANGE, width=4, joint="curve")
    draw.ellipse((x + 31, y + 84, x + 41, y + 94), fill=ORANGE)
    draw.ellipse((x + 111, y + 73, x + 121, y + 83), fill=WHITE)
    draw.ellipse((x + 68, y + 23, x + 82, y + 37), fill=ICE)


def draw_construction_icon(draw, x, y):
    draw.rounded_rectangle((x, y, x + 150, y + 120), 18, fill=DEEP, outline=ORANGE, width=2)
    # Modular structure and an abstract gantry arm.
    for bx, by in [(x + 25, y + 78), (x + 61, y + 78), (x + 43, y + 50)]:
        draw.rounded_rectangle((bx, by, bx + 31, by + 24), 4, fill=(67, 94, 111), outline=GRAY, width=2)
    draw.line((x + 112, y + 91, x + 112, y + 37, x + 76, y + 37), fill=ORANGE, width=5, joint="curve")
    draw.line((x + 76, y + 37, x + 76, y + 52), fill=ORANGE, width=4)
    draw.rectangle((x + 68, y + 51, x + 84, y + 65), outline=ORANGE, width=3)
    draw.line((x + 20, y + 104, x + 130, y + 104), fill=GRID, width=2)


def draw_swarm_icon(draw, x, y):
    draw.rounded_rectangle((x, y, x + 150, y + 120), 18, fill=DEEP, outline=GREEN, width=2)
    points = [
        (x + 32, y + 38),
        (x + 75, y + 24),
        (x + 118, y + 42),
        (x + 40, y + 86),
        (x + 86, y + 82),
        (x + 124, y + 91),
    ]
    edges = [(0, 1), (1, 2), (0, 3), (0, 4), (1, 4), (2, 4), (2, 5), (3, 4), (4, 5)]
    for a, b in edges:
        draw.line((points[a], points[b]), fill=(86, 139, 143), width=2)
    for index, (px, py) in enumerate(points):
        color = GREEN if index in (1, 4) else ICE
        draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color, outline=WHITE, width=1)


def main():
    # Deep navy gradient background.
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    pixels = canvas.load()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            t = min(1.0, 0.5 * x / WIDTH + 0.5 * y / HEIGHT)
            pixels[x, y] = (
                round(5 + 15 * t),
                round(17 + 31 * t),
                round(31 + 46 * t),
                255,
            )

    # Subtle technical grid.
    grid = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    grid_draw = ImageDraw.Draw(grid)
    for x in range(0, WIDTH, 80):
        grid_draw.line((x, 0, x, HEIGHT), fill=(132, 166, 190, 14), width=1)
    for y in range(0, HEIGHT, 80):
        grid_draw.line((0, y, WIDTH, y), fill=(132, 166, 190, 14), width=1)
    canvas.alpha_composite(grid)

    draw = ImageDraw.Draw(canvas)
    title_font = load_font("bold", 58)
    subtitle_font = load_font("regular", 28)
    layer_font = load_font("bold", 18)
    section_note_font = load_font("bold", 15)
    card_title_font = load_font("bold", 28)
    foundation_title_font = load_font("bold", 24)
    body_font = load_font("regular", 19)
    method_font = load_font("bold", 20)
    future_title_font = load_font("bold", 27)
    bullet_font = load_font("regular", 19)
    vision_font = load_font("bold", 34)
    tag_font = load_font("bold", 15)

    # Header.
    draw.rounded_rectangle((84, 65, 168, 71), 3, fill=ICE)
    draw.text((84, 94), "MoonLab Research Vision", font=title_font, fill=WHITE)
    draw.text(
        (86, 168),
        "Reliable Autonomous Robotics for Lunar Infrastructure and Space Exploration",
        font=subtitle_font,
        fill=(190, 210, 225),
    )
    note = "CONCEPTUAL LONG-TERM RESEARCH FRAMEWORK"
    draw.text(
        (2318 - text_width(draw, note, section_note_font), 112),
        note,
        font=section_note_font,
        fill=(105, 190, 231),
    )

    # LAYER 1: completed foundations.
    draw.text((84, 228), "LAYER 1  /  COMPLETED RESEARCH FOUNDATIONS", font=layer_font, fill=GREEN)
    foundation_boxes = [
        ((80, 266, 660, 438), GRAY, "P0", "Foundational Robotics", "Motion modeling · validation · visualization"),
        ((710, 266, 1290, 438), ICE, "P1", "Autonomous Navigation", "Graph search · risk-aware planning · benchmarks"),
        ((1340, 266, 2320, 438), GREEN, "P2", "Robot Learning & Robust Control", "Continuous control · PPO · robustness · diagnosis"),
    ]
    for box, accent, code, title, description in foundation_boxes:
        elevated = code == "P2"
        draw_card(canvas, box, accent, elevated=elevated)
        draw = ImageDraw.Draw(canvas)
        x1, y1, x2, y2 = box
        draw.rounded_rectangle((x1 + 26, y1 + 27, x1 + 92, y1 + 77), 14, fill=(20, 58, 82), outline=accent, width=2)
        code_width = text_width(draw, code, foundation_title_font)
        draw.text((x1 + 59 - code_width / 2, y1 + 35), code, font=foundation_title_font, fill=accent)
        draw.text((x1 + 116, y1 + 27), title, font=foundation_title_font, fill=WHITE)
        draw.text((x1 + 30, y1 + 103), description, font=body_font, fill=MUTED)
    draw_arrow(draw, 678, 352, 700, 352, GRAY)
    draw_arrow(draw, 1308, 352, 1330, 352, ICE)

    # Vertical transition to core methods.
    draw_arrow(draw, 1200, 442, 1200, 494, GREEN)

    # LAYER 2: core methods around central objective.
    draw.text((84, 500), "LAYER 2  /  CORE RESEARCH METHODS", font=layer_font, fill=ICE)
    note_foundation = "COMPLETED METHODOLOGICAL FOUNDATIONS"
    draw.text(
        (2318 - text_width(draw, note_foundation, section_note_font), 503),
        note_foundation,
        font=section_note_font,
        fill=(139, 170, 192),
    )
    draw_card(canvas, (80, 536, 2320, 914), (64, 91, 113))
    draw = ImageDraw.Draw(canvas)

    left_methods = ["Robot Learning", "Reinforcement Learning", "Autonomous Planning"]
    right_methods = [
        "Feedback & Robust Control",
        "Robustness Evaluation",
        "Systematic Failure Analysis",
    ]
    method_y = [590, 680, 770]
    for y, method in zip(method_y, left_methods):
        draw.rounded_rectangle((180, y, 650, y + 58), 18, fill=(17, 50, 72), outline=ICE, width=2)
        draw.text((215, y + 15), method, font=method_font, fill=(220, 238, 249))
        draw.line((650, y + 29, 840, 679), fill=(76, 139, 177), width=4)
    for y, method in zip(method_y, right_methods):
        draw.rounded_rectangle((1750, y, 2220, y + 58), 18, fill=(17, 50, 72), outline=GREEN, width=2)
        draw.text((1790, y + 15), method, font=method_font, fill=(220, 238, 249))
        draw.line((1750, y + 29, 1560, 679), fill=(83, 159, 141), width=4)

    # Central unifying objective.
    central = (840, 590, 1560, 768)
    draw.rounded_rectangle(central, 38, fill=(20, 64, 88), outline=WHITE, width=3)
    draw.text(
        (1200 - text_width(draw, "Reliable Autonomous", load_font("bold", 36)) / 2, 633),
        "Reliable Autonomous",
        font=load_font("bold", 36),
        fill=WHITE,
    )
    draw.text(
        (1200 - text_width(draw, "Robotic Systems", load_font("bold", 36)) / 2, 684),
        "Robotic Systems",
        font=load_font("bold", 36),
        fill=WHITE,
    )
    draw.text((948, 606), "UNIFYING OBJECTIVE", font=tag_font, fill=GREEN)
    draw.ellipse((850, 602, 866, 618), fill=GREEN)

    # Transition to future directions.
    draw_arrow(draw, 1200, 918, 1200, 968, ICE)

    # LAYER 3: future directions.
    draw.text((84, 978), "LAYER 3  /  FUTURE RESEARCH DIRECTIONS", font=layer_font, fill=ORANGE)
    future_note = "CONCEPTUAL · FUTURE RESEARCH · NOT YET DEVELOPED"
    draw.text(
        (2318 - text_width(draw, future_note, section_note_font), 981),
        future_note,
        font=section_note_font,
        fill=ORANGE,
    )

    future_cards = [
        (
            (80, 1022, 790, 1254),
            ICE,
            "Space Exploration Robotics",
            ["Autonomous exploration", "Mobility in challenging environments", "Learning-enabled autonomy"],
            draw_space_icon,
        ),
        (
            (845, 1022, 1555, 1254),
            ORANGE,
            "Autonomous Construction Robotics",
            ["Robotic construction", "Autonomous infrastructure development", "Construction-oriented systems"],
            draw_construction_icon,
        ),
        (
            (1610, 1022, 2320, 1254),
            GREEN,
            "Swarm Intelligence &\nMulti-Robot Systems",
            ["Swarm intelligence", "Multi-robot coordination", "Distributed cooperative autonomy"],
            draw_swarm_icon,
        ),
    ]
    for box, accent, title, bullets, icon in future_cards:
        draw_card(canvas, box, accent)
        draw = ImageDraw.Draw(canvas)
        x1, y1, x2, y2 = box
        icon(draw, x1 + 26, y1 + 36)
        title_lines = title.split("\n")
        for title_index, title_line in enumerate(title_lines):
            draw.text(
                (x1 + 202, y1 + 22 + title_index * 34),
                title_line,
                font=future_title_font,
                fill=WHITE,
            )
        bullet_start = y1 + (106 if len(title_lines) > 1 else 88)
        for index, bullet in enumerate(bullets):
            cy = bullet_start + index * 43
            draw.ellipse((x1 + 204, cy - 5, x1 + 214, cy + 5), fill=accent)
            draw.text((x1 + 228, cy - 13), bullet, font=bullet_font, fill=TEXT)

    # LAYER 4: long-term scientific vision.
    draw.rounded_rectangle((80, 1292, 2320, 1436), 32, fill=(14, 48, 69), outline=(110, 178, 210), width=3)
    draw.text((122, 1315), "LAYER 4  /  LONG-TERM SCIENTIFIC VISION", font=layer_font, fill=(121, 197, 232))
    draw.text(
        (122, 1350),
        "Lunar Infrastructure Development & Space Exploration",
        font=vision_font,
        fill=WHITE,
    )
    mission = "Reliable, learning-enabled, cooperative robotic systems for autonomous lunar construction and sustained space exploration"
    draw.text((122, 1402), mission, font=load_font("regular", 20), fill=(197, 216, 229))
    draw.text(
        (2280 - text_width(draw, "RESEARCH ASPIRATION", tag_font), 1320),
        "RESEARCH ASPIRATION",
        font=tag_font,
        fill=GREEN,
    )

    OUTPUT.parent.mkdir(exist_ok=True)
    canvas.convert("RGB").save(OUTPUT, format="PNG", optimize=True)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
