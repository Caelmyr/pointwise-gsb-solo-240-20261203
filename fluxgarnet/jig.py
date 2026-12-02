"""Post-board geometry of the single-turn series-opposed pickup fixture.

The jig (work-card.json, jig.svg) provides two disjoint 4x4 post grids on the
native half-cell lattice. Each post face spans 8x8 complete native cells. A
lobe is one nonempty simple closed contour along horizontal/vertical post
edges, passing through its board's feed post. The two feed cuts are joined by
the fixed paired insulated bridge whose signed pickup area is calibrated zero.
"""

from dataclasses import dataclass

from .native import InputError, int_value

STEP_NATIVE = 8                       # native cells between neighboring posts
FACE_INDICES = (0, 1, 2)              # elementary 8x8 faces on each axis
ELAPSED_SECONDS = 16.0                # 50.0 s minus 34.0 s
METER_QUANTIZATION_CODE = 0.5         # +/-0.5 ADC code on each meter reading


@dataclass(frozen=True)
class PostBoard:
    name: str
    column0: float
    row0: float
    feed: tuple[int, int]

    @property
    def cell_origin(self):
        """Native cell (column, row) of the top-left corner of face (0,0)."""
        return int(round(self.column0 - 0.5)), int(round(self.row0 - 0.5))

    def face_roi(self, face_i, face_j):
        """Native ROI [left, top, right, bottom) for one 8x8 post face."""
        c0, r0 = self.cell_origin
        left, top = c0 + STEP_NATIVE * face_i, r0 + STEP_NATIVE * face_j
        return left, top, left + STEP_NATIVE, top + STEP_NATIVE

    def post_native(self, post_i, post_j):
        """Post position as a native half-cell coordinate (column+0.5 form)."""
        c0, r0 = self.cell_origin
        return c0 + STEP_NATIVE * post_i + 0.5, r0 + STEP_NATIVE * post_j + 0.5


LEFT_BOARD = PostBoard("left", 12.5, 18.5, (3, 2))
RIGHT_BOARD = PostBoard("right", 48.5, 18.5, (0, 2))
BOARDS = (LEFT_BOARD, RIGHT_BOARD)

_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _connected(cells):
    pending = {next(iter(cells))}
    seen = set()
    while pending:
        i, j = pending.pop()
        seen.add((i, j))
        for di, dj in _NEIGHBOURS:
            q = (i + di, j + dj)
            if q in cells and q not in seen:
                pending.add(q)
    return seen == cells


def boundary_edges(cells):
    """Directed unit edges (a -> b) on the post lattice that bound the faces.

    Each enclosed face contributes its four CCW edges; shared edges cancel.
    """
    counts = {}
    for i, j in cells:
        for edge in (
            ((i, j), (i + 1, j)),          # bottom, left -> right
            ((i + 1, j), (i + 1, j + 1)),  # right, bottom -> top
            ((i + 1, j + 1), (i, j + 1)),  # top, right -> left
            ((i, j + 1), (i, j)),          # left, top -> bottom
        ):
            key = tuple(sorted(edge))
            counts[key] = counts.get(key, 0) + 1
    undirected = [edge for edge, n in counts.items() if n == 1]
    # Re-orient every surviving edge along the CCW boundary of the face set.
    directed = []
    cell_set = set(cells)
    for (a, b) in undirected:
        if _face_on_left(a, b) in cell_set:
            directed.append((a, b))
        else:
            directed.append((b, a))
    return directed


def _face_on_left(a, b):
    """Face index immediately to the left of directed edge a -> b."""
    (ax, ay), (bx, by) = a, b
    if bx == ax + 1:                       # moving right: face is above
        return ax, ay - 1
    if bx == ax - 1:                       # moving left: face is below
        return bx, by
    if by == ay + 1:                       # moving down: face is to the right
        return ax, ay
    return bx - 1, by - 1                  # moving up: face is to the left


def boundary_cycle(cells, feed):
    """Order the boundary as one directed vertex cycle starting at the feed.

    Traversal direction is CCW in post-index terms (each enclosed face lies to
    the directed edge's left); rows grow downward, so this is the physically
    CCW winding when viewed from the +Bz side with y upward.
    """
    edges = boundary_edges(cells)
    outgoing = {}
    for a, b in edges:
        if a in outgoing:
            raise InputError("The winding boundary touches a post more than once; it is not a simple contour.")
        outgoing[a] = b
    if feed not in outgoing:
        raise InputError("The feed post must lie on the winding boundary.")
    start = feed
    cycle = [start]
    current = outgoing[start]
    while current != start:
        cycle.append(current)
        current = outgoing[current]
    if len(cycle) != len(edges):
        raise InputError("The winding boundary is not one closed simple contour.")
    return cycle


def boundary_vertices(cells):
    vertices = set()
    for i, j in cells:
        vertices.update(((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)))
    return vertices


def validate_face_set(cells, board, supported_faces):
    """Check the work-card contour rules and the complete-support requirement."""
    parsed = set()
    for raw in cells:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            raise InputError("Each enclosed face is [face_column, face_row].")
        i, j = int_value(raw[0], "Face column", 0, 2), int_value(raw[1], "Face row", 0, 2)
        parsed.add((i, j))
    if not parsed:
        raise InputError(f"The {board.name} lobe must enclose at least one post face.")
    if not _connected(parsed):
        raise InputError(f"The {board.name} lobe faces must connect edge-to-edge as one simple contour.")
    unsupported = sorted(parsed - set(supported_faces))
    if unsupported:
        raise InputError(
            f"The {board.name} lobe encloses face(s) {unsupported} with absent or out-of-range native "
            "cells at an endpoint photo. An unmeasured cell is unknown, not zero; choose another contour.")
    vertices = boundary_vertices(parsed)
    if board.feed not in vertices:
        raise InputError(f"The {board.name} lobe contour must pass through its feed post {board.feed}.")
    # A connected face set has a simple cycle boundary iff every boundary
    # vertex has degree two in the boundary graph.
    degree = {}
    for a, b in boundary_edges(parsed):
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    if any(value != 2 for value in degree.values()):
        raise InputError(f"The {board.name} lobe must be one simple closed contour with no pinch.")
    return parsed


def enumerate_supported_lobes(supported_faces, feed):
    """All rule-compliant connected face subsets whose boundary holds the feed."""
    supported = tuple(sorted(supported_faces))
    options = []
    for size in range(1, len(supported) + 1):
        for combo in _combinations(supported, size):
            cells = set(combo)
            if not _connected(cells) or feed not in boundary_vertices(cells):
                continue
            degree = {}
            for a, b in boundary_edges(cells):
                degree[a] = degree.get(a, 0) + 1
                degree[b] = degree.get(b, 0) + 1
            if all(value == 2 for value in degree.values()):
                options.append(cells)
    return options


def _combinations(items, size):
    if size == 0:
        yield ()
        return
    for index in range(len(items) - size + 1):
        for rest in _combinations(items[index + 1:], size - 1):
            yield (items[index],) + rest
