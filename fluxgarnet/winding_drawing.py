"""Scaled planar winding drawing for the adopted series-opposed pickup.

The SVG is rendered from the saved analysis, so reopening or downloading a
finding always redraws the same actual winding. It shows every post-to-post
wire segment, the enclosed native-cell area, the independently masked cells
that make two right-board faces unwritable, winding direction arrows, the
fixed series bridge, terminal polarity and the open-circuit terminal-voltage
value and its nV unit.
"""

from xml.sax.saxutils import escape

from .jig import BOARDS, LEFT_BOARD, RIGHT_BOARD

MARGIN = 30.0
SCALE = 1400.0                      # svg user units per physical mm
WIRE = "#1f6feb"
WIRE_RIGHT = "#0f9d8f"
HOLE = "#d6455d"
POST = "#546674"
FEED = "#cb5329"
FACE_FILL = "#1f6feb"
FACE_FILL_R = "#0f9d8f"
BRIDGE = "#ba8850"
PAPER = "#faf8ee"

# Drawn native-half-cell extents: leftmost post 12.5-0.5=12.0 ... rightmost 72.5+0.5=73.0,
# top post 18.5-0.5=18.0 ... bottom 42.5+0.5=43.0.
X_MIN_HALF, X_MAX_HALF = 12.0, 73.0
Y_MIN_HALF, Y_MAX_HALF = 18.0, 43.0

LINE_HEIGHT, FONT_SIZE, PANEL_PAD = 18, 12.5, 22


def _wrap(text, limit):
    words, rows, current = text.split(), [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) <= limit:
            current = candidate
        else:
            rows.append(current)
            current = word
    if current:
        rows.append(current)
    return rows


def _title_lines(s, meter):
    u = s["terminal_voltage_nV"]
    common = s["common_mode"]
    lines = [
        (88, "Adopted series-opposed single-turn pickup · planar winding on D14 indicator plane"),
        (104, f"Design mode: {escape(s['design_mode'])} · endpoints up-n12 (34 s) → up-p12 (50 s), elapsed 16 s"),
        (104, (f"Open-circuit interval-average terminal voltage  U = {u['central']:.5f} nV  "
               f"guaranteed interval [{u['lower']:.5f}, {u['upper']:.5f}] nV")),
        (104, (f"Enclosed area: left {s['lobe_flux_change_nWb']['left']['area_mm2']:.5f} mm², "
               f"right {s['lobe_flux_change_nWb']['right']['area_mm2']:.5f} mm² · "
               f"uniform +1 mT/s common-mode pickup {common['uniform_ramp_pickup_nV_per_mT_per_s']:.5f} nV "
               f"({'zero (balanced)' if common['balanced'] else 'unbalanced'})")),
        (104, ("Arrows show the physical CCW winding (x right, y up). Flux uses the whole enclosed native-cell "
               "area; red dashed faces are not wound because an endpoint original was masked — unknown, never zero.")),
    ]
    if meter is not None:
        m = meter["interval_comparison"]
        lines.append((104,
                      f"R27 independent meter: observed {m['observed_interval_nV'][0]:.6f} to "
                      f"{m['observed_interval_nV'][1]:.6f} nV vs predicted {m['predicted_interval_nV'][0]:.5f} to "
                      f"{m['predicted_interval_nV'][1]:.5f} nV → {escape(meter['decision'])}"))
    wrapped = []
    for limit, line in lines:
        wrapped.extend(_wrap(line, limit))
    return wrapped


def render_winding_svg(summary, capture, *, meter=None):
    pitch = capture.spacing_mm
    origin_x, origin_y = capture.origin_mm

    def _mm(native_half):
        return origin_x + pitch * native_half

    def _x(native_half):
        return MARGIN + (_mm(native_half) - _mm(X_MIN_HALF)) * SCALE

    def _y(native_half):
        return MARGIN + (_mm(native_half) - _mm(Y_MIN_HALF)) * SCALE

    s = summary
    winding = s["winding"]
    left_cycle = winding["left_post_cycle"]
    right_cycle = winding["right_post_cycle"]
    left_faces = [tuple(c) for c in s["lobe_flux_change_nWb"]["left"]["faces"]]
    right_faces = [tuple(c) for c in s["lobe_flux_change_nWb"]["right"]["faces"]]
    width = MARGIN * 2 + (_mm(X_MAX_HALF) - _mm(X_MIN_HALF)) * SCALE
    panel_lines = _title_lines(s, meter)
    panel_height = len(panel_lines) * LINE_HEIGHT + PANEL_PAD
    height = MARGIN * 2 + (_mm(Y_MAX_HALF) - _mm(Y_MIN_HALF)) * SCALE + panel_height + 26
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" font-family="sans-serif">',
        f'<rect width="100%" height="100%" fill="{PAPER}"/>',
    ]

    def _face_rect(board, i, j, fill, opacity):
        left, top, right, bottom = board.face_roi(i, j)
        x, y = _x(left - 0.5), _y(top - 0.5)
        rect_width = (right - left) * pitch * SCALE
        rect_height = (bottom - top) * pitch * SCALE
        return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{rect_width:.2f}" height="{rect_height:.2f}" '
                f'rx="2" fill="{fill}" fill-opacity="{opacity}" stroke="none"/>')

    def _direction_arrow(cycle, color):
        a, b = cycle[0], cycle[1]
        ax, ay = _x(a["native_half_cell"][0]), _y(a["native_half_cell"][1])
        bx, by = _x(b["native_half_cell"][0]), _y(b["native_half_cell"][1])
        mx, my = (ax + bx) / 2, (ay + by) / 2
        dx, dy = bx - ax, by - ay
        norm = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / norm, dy / norm
        tip = (mx + ux * 7, my + uy * 7)
        base = (mx - ux * 4, my - uy * 4)
        px, py = -uy, ux
        p1 = (base[0] + px * 4, base[1] + py * 4)
        p2 = (base[0] - px * 4, base[1] - py * 4)
        return (f'<polygon points="{tip[0]:.1f},{tip[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} '
                f'{p2[0]:.1f},{p2[1]:.1f}" fill="{color}"/>')

    def _points(cycle):
        return " ".join(f"{_x(p['native_half_cell'][0]):.2f},{_y(p['native_half_cell'][1]):.2f}"
                        for p in cycle)

    # Unwritable faces (mask holes) hatched in red, behind everything.
    for record in s["support"]["excluded_faces"]:
        if record["usable"]:
            continue
        i, j = record["face"]
        board = LEFT_BOARD if record["board"] == "left" else RIGHT_BOARD
        left, top, right, bottom = board.face_roi(i, j)
        x, y = _x(left - 0.5), _y(top - 0.5)
        w = (right - left) * pitch * SCALE
        h = (bottom - top) * pitch * SCALE
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                     f'fill="{HOLE}" fill-opacity="0.16" stroke="{HOLE}" stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{x + w/2:.1f}" y="{y + h/2 - 6:.1f}" text-anchor="middle" '
                     f'font-size="11" font-weight="bold" fill="{HOLE}" stroke="{PAPER}" stroke-width="3" '
                     f'paint-order="stroke">unmeasured</text>')
        parts.append(f'<text x="{x + w/2:.1f}" y="{y + h/2 + 9:.1f}" text-anchor="middle" '
                     f'font-size="8.5" fill="{HOLE}" stroke="{PAPER}" stroke-width="2.5" paint-order="stroke">'
                     'endpoint original masked</text>')

    # Enclosed face areas.
    for i, j in left_faces:
        parts.append(_face_rect(LEFT_BOARD, i, j, FACE_FILL, 0.13))
    for i, j in right_faces:
        parts.append(_face_rect(RIGHT_BOARD, i, j, FACE_FILL_R, 0.13))

    # All posts on both boards.
    for board in BOARDS:
        c0, r0 = board.cell_origin
        for pi in range(4):
            for pj in range(4):
                hx = c0 + pi * 8 + 0.5
                hy = r0 + pj * 8 + 0.5
                is_feed = (pi, pj) == board.feed
                radius = 5.5 if is_feed else 3.6
                parts.append(f'<circle cx="{_x(hx):.2f}" cy="{_y(hy):.2f}" r="{radius}" '
                             f'fill="{FEED if is_feed else POST}"/>')

    # Wire contours.
    parts.append(f'<polyline points="{_points(left_cycle)}" fill="none" stroke="{WIRE}" '
                 f'stroke-width="3.2" stroke-linejoin="round"/>')
    parts.append(f'<polyline points="{_points(right_cycle)}" fill="none" stroke="{WIRE_RIGHT}" '
                 f'stroke-width="3.2" stroke-linejoin="round"/>')
    parts.append(_direction_arrow(left_cycle, WIRE))
    parts.append(_direction_arrow(right_cycle, WIRE_RIGHT))

    # Fixed series bridge between the two feed posts.
    lf = next(p for p in left_cycle if p["is_feed"])
    rf = next(p for p in right_cycle if p["is_feed"])
    x1, y1 = _x(lf["native_half_cell"][0]), _y(lf["native_half_cell"][1])
    x2, y2 = _x(rf["native_half_cell"][0]), _y(rf["native_half_cell"][1])
    cy = (y1 + y2) / 2 + 34
    parts.append(f'<path d="M{x1:.1f},{y1:.1f} C{(x1+x2)/2:.1f},{cy:.1f} {(x1+x2)/2:.1f},{cy:.1f} '
                 f'{x2:.1f},{y2:.1f}" fill="none" stroke="{BRIDGE}" stroke-width="2.4" stroke-dasharray="7 5"/>')
    bridge_mid = (x1 + x2) / 2
    for k, label in enumerate(("fixed paired insulated bridge", "signed pickup area calibrated 0")):
        parts.append(f'<text x="{bridge_mid:.1f}" y="{cy + 18 + k*14:.1f}" text-anchor="middle" font-size="11" '
                     f'fill="#7a5a30" stroke="{PAPER}" stroke-width="3" paint-order="stroke">{escape(label)}</text>')

    # Terminal polarity marks above the feeds, captions below, each with a halo.
    parts.append(f'<text x="{x1:.1f}" y="{y1 - 10:.1f}" text-anchor="middle" font-size="17" font-weight="bold" '
                 f'fill="{WIRE}" stroke="{PAPER}" stroke-width="3" paint-order="stroke">+</text>')
    parts.append(f'<text x="{x2:.1f}" y="{y2 - 10:.1f}" text-anchor="middle" font-size="17" font-weight="bold" '
                 f'fill="{WIRE_RIGHT}" stroke="{PAPER}" stroke-width="3" paint-order="stroke">−</text>')
    parts.append(f'<text x="{x1:.1f}" y="{y1 - 24:.1f}" text-anchor="middle" font-size="10" fill="{WIRE}">'
                 'left feed · positive terminal</text>')
    parts.append(f'<text x="{x2:.1f}" y="{y2 - 24:.1f}" text-anchor="middle" font-size="10" fill="{WIRE_RIGHT}">'
                 'right feed · negative terminal</text>')

    # Title panel with the signed voltage and explicit nV units.
    ty = height - panel_height - 12
    parts.append(f'<rect x="14" y="{ty:.1f}" width="{width - 28:.1f}" height="{panel_height:.1f}" rx="6" '
                 f'fill="#ffffff" fill-opacity="0.94" stroke="#c9c2b0"/>')
    for k, line in enumerate(panel_lines):
        weight = ' font-weight="bold"' if k == 0 or "terminal voltage" in line else ""
        parts.append(f'<text x="26" y="{ty + 18 + k*LINE_HEIGHT:.1f}" font-size="{FONT_SIZE}"{weight} '
                     f'fill="#202b35">{line}</text>')
    parts.append("</svg>")
    return "".join(parts).encode("utf-8")
