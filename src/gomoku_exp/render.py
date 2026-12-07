"""The two memory formats of a final board (proposal 4.4), carrying identical
information: a list of stones (text) and a 512 px JPEG with coordinate labels
and the winning line highlighted."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .board import BLACK, COLS, SIZE, WHITE, Board, format_coord, parse_coord


def _sorted_coords(points) -> list[str]:
    return [format_coord(p) for p in sorted(points)]


def stone_list_text(board: Board, winning_line: list[str] | None, winner_name: str | None) -> str:
    black = _sorted_coords(board.stones(BLACK))
    white = _sorted_coords(board.stones(WHITE))
    if winning_line:
        line = f"Winning line: {winner_name} {winning_line[0]}–{winning_line[-1]}"
    else:
        line = "Winning line: none (draw)"
    return (f"Black ({len(black)}): {', '.join(black)}\n"
            f"White ({len(white)}): {', '.join(white)}\n"
            f"{line}")


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def render_board_jpeg(board: Board, winning_line: list[str] | None, path: str | Path,
                      size: int = 512) -> Path:
    """Draw the board: columns A-O along top and bottom, rows 1-15 on both sides
    (row 1 at the bottom), stones, and a red line over the winning five."""
    margin = int(size * 0.08)
    cell = (size - 2 * margin) / (SIZE - 1)
    img = Image.new("RGB", (size, size), (222, 184, 135))
    draw = ImageDraw.Draw(img)
    font = _font(max(10, int(size * 0.028)))

    def xy(col: int, row: int) -> tuple[float, float]:
        return margin + col * cell, size - margin - row * cell

    for i in range(SIZE):
        x0, y0 = xy(i, 0)
        x1, y1 = xy(i, SIZE - 1)
        draw.line([x0, y0, x1, y1], fill=(60, 40, 20), width=1)
        x0, y0 = xy(0, i)
        x1, y1 = xy(SIZE - 1, i)
        draw.line([x0, y0, x1, y1], fill=(60, 40, 20), width=1)
        cx, _ = xy(i, 0)
        for y in (size - margin * 0.55, margin * 0.45):
            draw.text((cx, y), COLS[i], fill="black", font=font, anchor="mm")
        _, cy = xy(0, i)
        for x in (margin * 0.45, size - margin * 0.45):
            draw.text((x, cy), str(i + 1), fill="black", font=font, anchor="mm")

    radius = cell * 0.42
    for r in range(SIZE):
        for c in range(SIZE):
            v = board.grid[r][c]
            if v == 0:
                continue
            x, y = xy(c, r)
            fill = "black" if v == BLACK else "white"
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill, outline="black")

    if winning_line:
        pts = [xy(*parse_coord(s)) for s in winning_line]
        draw.line([pts[0], pts[-1]], fill=(220, 0, 0), width=max(3, int(cell * 0.15)))
        for x, y in pts:
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=(220, 0, 0),
                         width=max(2, int(cell * 0.08)))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=90)
    return path
