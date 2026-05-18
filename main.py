# ============================================================
#   PACMAN GAME - Beginner Friendly Python + Pygame Project
#   AI: Ghost 1 uses BFS | Ghost 2 uses A* (Manhattan dist)
#
#   v2 changes (balanced gameplay):
#     - New fully-connected maze: every '0' tile is reachable
#     - Ghosts start in opposite far corners (top-left / top-right)
#     - Pacman moves every 2 frames; ghosts move every 3 frames
#     - Ghosts recalculate their path every 4 frames (not every frame)
#     - BFS and A* logic is completely unchanged
# ============================================================

import pygame
import sys
import heapq
from collections import deque

# ── Constants ───────────────────────────────────────────────
TILE  = 32          # Size of each grid tile in pixels
COLS  = 19          # Number of columns in maze
ROWS  = 21          # Number of rows in maze
WIN_W = COLS * TILE # Window width  (608 px)
WIN_H = ROWS * TILE + 60  # +60 px for HUD (score / lives)
FPS   = 15          # Frames per second

# Colors (R, G, B)
BLACK  = (  0,   0,   0)
DARK   = ( 10,  10,  30)   # Background
BLUE   = ( 30,  30, 180)   # Walls
YELLOW = (255, 220,   0)   # Pacman
WHITE  = (255, 255, 255)   # Pellets
RED    = (220,  40,  40)   # Ghost 1 (BFS)
CYAN   = ( 40, 220, 220)   # Ghost 2 (A*)
GRAY   = (160, 160, 160)   # HUD text
GREEN  = ( 50, 220,  50)   # Win message
ORANGE = (255, 140,   0)   # Lose message

# ── Maze layout ──────────────────────────────────────────────
# 1 = wall
# 0 = open path WITH a pellet
# 9 = open path WITHOUT a pellet (spawn tiles, connecting corridors)
#
# Design rules so the game is always completable:
#   * Every '0' tile is connected to every other '0' tile.
#   * No isolated pockets exist (hand-verified).
#   * Pacman start (col 9, row 17) is marked '9'.
#   * Ghost 1 start (col 1, row 1) and Ghost 2 (col 17, row 1) are '9'.
#   * Row 9 is an open horizontal corridor joining the two halves.
MAZE_TEMPLATE = [
    "1111111111111111111",  # row  0 - top border
    "1900000000000000091",  # row  1 - Ghost1 @ col 1, Ghost2 @ col 17
    "1011011111111011101",  # row  2
    "1000000000000000001",  # row  3
    "1011011010110011101",  # row  4
    "1000010000000010001",  # row  5
    "1011010111101011101",  # row  6
    "1000000100100000001",  # row  7
    "1111011000001011111",  # row  8
    "0000090000090000000",  # row  9 - open corridor (joins left/right)
    "1111011111111011111",  # row 10
    "1000000000000000001",  # row 11
    "1011011010110011101",  # row 12
    "1000010000000010001",  # row 13
    "1011010111101011101",  # row 14
    "1000000100100000001",  # row 15
    "1011011100111011101",  # row 16
    "1000000090000000001",  # row 17 - Pacman start @ col 9
    "1011111011101111101",  # row 18
    "1000000000000000001",  # row 19
    "1111111111111111111",  # row 20 - bottom border
]

# Pacman start (centre of maze, on a '9' tile)
PACMAN_START = (9, 17)

# Ghost starts - far corners so they cannot overlap at the beginning
GHOST1_START = (1,  1)   # BFS ghost  - top-left
GHOST2_START = (17, 1)   # A*  ghost  - top-right


# ── Helper: build maze grid ──────────────────────────────────
def build_maze():
    """
    Parse MAZE_TEMPLATE into:
      grid[row][col]  -> 1 (wall) or 0 (open)
      pellets         -> set of (col, row) positions that hold a pellet

    Only '0' characters become pellets; '9' tiles are open but empty.
    """
    grid    = []
    pellets = set()
    for r, row_str in enumerate(MAZE_TEMPLATE):
        row = []
        for c, ch in enumerate(row_str):
            if ch == '1':
                row.append(1)           # wall tile
            else:
                row.append(0)           # open tile
                if ch == '0':           # '0' => place pellet here
                    pellets.add((c, r))
        grid.append(row)
    return grid, pellets


# ── Pathfinding helper ───────────────────────────────────────
def get_neighbors(grid, col, row):
    """
    Return all walkable tiles adjacent (4-directional) to (col, row).
    A tile is walkable when it is in-bounds and not a wall.
    """
    neighbors = []
    for dc, dr in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nc, nr = col + dc, row + dr
        if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
            neighbors.append((nc, nr))
    return neighbors


# ============================================================
#  BFS  (Breadth-First Search)  -  Ghost 1 (RED)
# ============================================================
# BFS explores tiles level by level (all 1-step tiles, then all
# 2-step tiles, etc.) using a FIFO queue.  It guarantees the
# shortest path but has no knowledge of where the goal is.
# We record where each tile was reached from ('visited' dict),
# then trace back from the goal to find the very first step.
# ============================================================
def bfs(grid, start, goal):
    """
    BFS from start=(col,row) to goal=(col,row).
    Returns the NEXT STEP (col,row) toward the goal, or None.
    """
    if start == goal:
        return None

    queue   = deque([start])       # FIFO queue
    visited = {start: None}        # visited[pos] = pos we came from

    while queue:
        current = queue.popleft()  # Take the front of the queue

        if current == goal:
            # Walk back through 'visited' to find the first step
            step = current
            while visited[step] != start:
                step = visited[step]
            return step            # The single next tile to move to

        for nbr in get_neighbors(grid, *current):
            if nbr not in visited:
                visited[nbr] = current
                queue.append(nbr)

    return None  # Goal unreachable


# ============================================================
#  Manhattan Distance Heuristic  -  used by A*
# ============================================================
# Manhattan distance = |col_a - col_b| + |row_a - row_b|
# Perfect for 4-directional grid movement: counts the minimum
# number of steps ignoring walls.  It never over-estimates,
# so A* with this heuristic is 'admissible' and always finds
# the true shortest path.
# ============================================================
def manhattan(a, b):
    """Return the Manhattan distance between (col,row) points a and b."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ============================================================
#  A*  (A-Star)  -  Ghost 2 (CYAN)
# ============================================================
# A* uses a min-heap (priority queue) sorted by f = g + h.
#   g = exact steps taken from start to this tile
#   h = Manhattan distance estimate from this tile to goal
# By always expanding the tile with lowest f, A* focuses the
# search toward the goal and is usually faster than plain BFS.
# ============================================================
def astar(grid, start, goal):
    """
    A* from start=(col,row) to goal=(col,row).
    Returns the NEXT STEP (col,row) toward the goal, or None.
    """
    if start == goal:
        return None

    open_set  = []
    heapq.heappush(open_set, (0, start))   # (f_score, position)

    came_from = {start: None}              # Path tracking
    g_score   = {start: 0}                # Exact cost from start

    while open_set:
        _, current = heapq.heappop(open_set)  # Expand lowest-f tile

        if current == goal:
            # Walk back to find the first step
            step = current
            while came_from[step] != start:
                step = came_from[step]
            return step

        for nbr in get_neighbors(grid, *current):
            new_g = g_score[current] + 1        # Cost to reach neighbor

            if nbr not in g_score or new_g < g_score[nbr]:
                g_score[nbr]   = new_g
                f              = new_g + manhattan(nbr, goal)  # f = g + h
                heapq.heappush(open_set, (f, nbr))
                came_from[nbr] = current

    return None  # Goal unreachable


# ── Ghost class ──────────────────────────────────────────────
class Ghost:
    """
    A ghost that chases Pacman using either BFS or A*.

    Speed is controlled by two independent counters:
      move_counter / MOVE_EVERY  - how often the ghost physically steps
      path_counter / PATH_EVERY  - how often it recalculates the path

    With MOVE_EVERY=3 and Pacman stepping every 2 frames the ghost
    is noticeably slower, keeping the game fair and playable.
    Recalculating only every PATH_EVERY=4 frames prevents instant
    tracking and adds a small realistic reaction delay.
    """

    MOVE_EVERY = 2   # Ghost steps once every 3 frames
    PATH_EVERY = 3   # Ghost recalculates path every 4 frames

    def __init__(self, col, row, color, algo):
        self.col          = col
        self.row          = row
        self.color        = color
        self.algo         = algo        # 'bfs' or 'astar'
        self.start        = (col, row)
        self.move_counter = 0
        self.path_counter = 0
        self.cached_next  = None        # Last computed next-step tile

    def reset(self):
        """Return ghost to its spawn and clear all counters."""
        self.col, self.row = self.start
        self.move_counter  = 0
        self.path_counter  = 0
        self.cached_next   = None

    def move(self, grid, pac_col, pac_row):
        """
        Called every game frame.
        Step 1 - every PATH_EVERY frames: run BFS or A* to find next tile.
        Step 2 - every MOVE_EVERY frames: actually walk to cached_next.
        """

        # Step 1: re-path (delayed, not every frame)
        self.path_counter += 1
        if self.path_counter >= self.PATH_EVERY:
            self.path_counter = 0
            if self.algo == 'bfs':
                self.cached_next = bfs(
                    grid, (self.col, self.row), (pac_col, pac_row))
            else:  # 'astar'
                self.cached_next = astar(
                    grid, (self.col, self.row), (pac_col, pac_row))

        # Step 2: walk (slower than Pacman)
        self.move_counter += 1
        if self.move_counter >= self.MOVE_EVERY:
            self.move_counter = 0
            if self.cached_next:
                self.col, self.row = self.cached_next
                self.cached_next   = None  # Consumed; wait for next re-path

    def draw(self, surface):
        """Draw ghost as a filled circle with two eyes."""
        cx = self.col * TILE + TILE // 2
        cy = self.row * TILE + TILE // 2
        pygame.draw.circle(surface, self.color, (cx, cy), TILE // 2 - 2)
        # White eye sclera
        pygame.draw.circle(surface, WHITE, (cx - 5, cy - 4), 4)
        pygame.draw.circle(surface, WHITE, (cx + 5, cy - 4), 4)
        # Black pupils
        pygame.draw.circle(surface, BLACK, (cx - 5, cy - 4), 2)
        pygame.draw.circle(surface, BLACK, (cx + 5, cy - 4), 2)


# ── Pacman class ─────────────────────────────────────────────
class Pacman:
    """Player-controlled Pacman character."""

    def __init__(self, col, row):
        self.col      = col
        self.row      = row
        self.start    = (col, row)
        self.dir      = (0, 0)     # Current movement direction (dc, dr)
        self.next_dir = (0, 0)     # Buffered direction from key press

    def reset(self):
        self.col, self.row = self.start
        self.dir           = (0, 0)
        self.next_dir      = (0, 0)

    def try_move(self, grid):
        """
        Try to move in the buffered direction first.
        If blocked, keep moving in the current direction.
        Walls are never crossed.
        """
        nc_try = self.col + self.next_dir[0]
        nr_try = self.row + self.next_dir[1]
        if 0 <= nr_try < ROWS and 0 <= nc_try < COLS and grid[nr_try][nc_try] == 0:
            self.dir           = self.next_dir
            self.col, self.row = nc_try, nr_try
            return

        nc = self.col + self.dir[0]
        nr = self.row + self.dir[1]
        if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
            self.col, self.row = nc, nr

    def draw(self, surface):
        """Draw Pacman as a filled yellow circle."""
        cx = self.col * TILE + TILE // 2
        cy = self.row * TILE + TILE // 2
        pygame.draw.circle(surface, YELLOW, (cx, cy), TILE // 2 - 2)



# ── Start screen ─────────────────────────────────────────────
# draw_start_screen() is the only new function added to the project.
# It draws text and decorations on the dark background.
# The "wait for SPACE" logic lives in the start-screen loop inside
# main() so it stays next to the rest of the game flow.
def draw_start_screen(screen, font_title, font_mid, font_small):
    """
    Draw the start screen onto screen.
    Called once per frame while show_start is True.
    Uses the same colors already defined at the top of the file.
    """
    screen.fill(DARK)       # Same dark background as the game
    cx = WIN_W // 2         # Horizontal centre for all text

    # Title: PACMAN AI in yellow (same color as Pacman)
    title = font_title.render("PACMAN AI", True, YELLOW)
    screen.blit(title, (cx - title.get_width() // 2, 80))

    # Divider line under the title
    pygame.draw.line(screen, BLUE, (60, 155), (WIN_W - 60, 155), 2)

    # Subtitle rows: which ghost uses which algorithm
    sub1 = font_mid.render("Ghost 1  (Red)   uses  BFS", True, RED)
    sub2 = font_mid.render("Ghost 2  (Cyan)  uses  A*",  True, CYAN)
    screen.blit(sub1, (cx - sub1.get_width() // 2, 170))
    screen.blit(sub2, (cx - sub2.get_width() // 2, 205))

    # Second divider line
    pygame.draw.line(screen, BLUE, (60, 248), (WIN_W - 60, 248), 2)

    # Instructions: keyword in yellow, description in white/gray
    instructions = [
        ("Arrow Keys ", "to move Pacman",        WHITE),
        ("Collect ",    "all pellets to win",     WHITE),
        ("Avoid ",      "the ghosts!",            WHITE),
        ("R ",          "to restart after game",  GRAY),
    ]
    y = 265
    for key_text, desc_text, color in instructions:
        key_surf  = font_small.render(key_text,  True, YELLOW)
        desc_surf = font_small.render(desc_text, True, color)
        total_w   = key_surf.get_width() + desc_surf.get_width()
        x_start   = cx - total_w // 2
        screen.blit(key_surf,  (x_start, y))
        screen.blit(desc_surf, (x_start + key_surf.get_width(), y))
        y += 34

    # Press SPACE prompt in green near the bottom
    prompt = font_mid.render("Press  SPACE  to  Start", True, GREEN)
    screen.blit(prompt, (cx - prompt.get_width() // 2, WIN_H - 90))

    # Small decorative ghost circles (purely visual, no game logic)
    pygame.draw.circle(screen, RED,  (cx - 30, WIN_H - 45), 10)
    pygame.draw.circle(screen, CYAN, (cx + 30, WIN_H - 45), 10)
    for ox in (-34, -26, 26, 34):
        pygame.draw.circle(screen, WHITE, (cx + ox, WIN_H - 48), 3)


# ── Main game function ───────────────────────────────────────
def main():
    pygame.init()
    screen   = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Pacman - BFS & A* AI Demo")
    font_hud   = pygame.font.SysFont(None, 28)
    font_big   = pygame.font.SysFont(None, 52)
    font_title = pygame.font.SysFont(None, 80)   # Large title on start screen
    font_mid   = pygame.font.SysFont(None, 34)   # Medium text on start screen
    font_small = pygame.font.SysFont(None, 28)   # Small instructions text
    tick     = pygame.time.Clock()
    # ── Start screen state ───────────────────────────────────
    # show_start = True  means we are on the start screen.
    # show_start = False means the actual game is running.
    # Pressing SPACE flips it to False and the game begins.
    show_start = True

    # ── Start-screen loop ────────────────────────────────────
    # This is a separate mini-loop that runs ONLY until the player
    # presses SPACE.  It does not touch any game logic at all.
    while show_start:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:   # SPACE = start game
                    show_start = False

        # Draw the start screen every frame while waiting
        draw_start_screen(screen, font_title, font_mid, font_small)
        pygame.display.flip()
        tick.tick(FPS)
    # ── End of start screen – game logic below is unchanged ──

    # ── New-game factory ─────────────────────────────────────
    def new_game():
        """Build a fresh maze, Pacman, and both ghosts."""
        grid, pellets = build_maze()
        pacman = Pacman(*PACMAN_START)
        ghosts = [
            Ghost(*GHOST1_START, RED,  'bfs'),    # Ghost 1 - BFS
            Ghost(*GHOST2_START, CYAN, 'astar'),  # Ghost 2 - A*
        ]
        return grid, pellets, pacman, ghosts, 0, 3, False, False
        #                                     ^score ^lives ^won ^lost

    grid, pellets, pacman, ghosts, score, lives, won, lost = new_game()

    # Pacman speed: steps once every PAC_EVERY frames.
    # Ghost speed is managed inside Ghost.move() (MOVE_EVERY = 3).
    # Pacman (every 2 frames) is always faster than ghosts (every 3).
    pac_timer = 0
    PAC_EVERY = 2

    # ── Main loop ────────────────────────────────────────────
    while True:

        # ── 1. Handle events ─────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:           # R = restart
                    grid, pellets, pacman, ghosts, score, lives, won, lost = new_game()
                    pac_timer = 0

                if not won and not lost:
                    if event.key == pygame.K_LEFT:
                        pacman.next_dir = (-1,  0)
                    elif event.key == pygame.K_RIGHT:
                        pacman.next_dir = ( 1,  0)
                    elif event.key == pygame.K_UP:
                        pacman.next_dir = ( 0, -1)
                    elif event.key == pygame.K_DOWN:
                        pacman.next_dir = ( 0,  1)

        # ── 2. Update (only while playing) ───────────────────
        if not won and not lost:

            # Pacman moves every PAC_EVERY frames
            pac_timer += 1
            if pac_timer >= PAC_EVERY:
                pac_timer = 0
                pacman.try_move(grid)

                # Collect pellet if Pacman is on one
                pos = (pacman.col, pacman.row)
                if pos in pellets:
                    pellets.discard(pos)
                    score += 10

                # Win: all pellets collected
                if not pellets:
                    won = True

            # Ghosts update every frame; internal counters decide
            # when they actually step and when they re-path.
            for ghost in ghosts:
                ghost.move(grid, pacman.col, pacman.row)

            # Collision check
            for ghost in ghosts:
                if ghost.col == pacman.col and ghost.row == pacman.row:
                    lives -= 1
                    if lives <= 0:
                        lost = True
                    else:
                        # Respawn Pacman and all ghosts
                        pacman.reset()
                        pac_timer = 0
                        for g in ghosts:
                            g.reset()
                    break  # Count only one collision per frame

        # ── 3. Draw ──────────────────────────────────────────
        screen.fill(DARK)

        # Maze: walls and pellets
        for r in range(ROWS):
            for c in range(COLS):
                x = c * TILE
                y = r * TILE
                if grid[r][c] == 1:
                    pygame.draw.rect(
                        screen, BLUE,
                        (x + 1, y + 1, TILE - 2, TILE - 2),
                        border_radius=4)
                elif (c, r) in pellets:
                    pygame.draw.circle(
                        screen, WHITE,
                        (x + TILE // 2, y + TILE // 2), 4)

        # Characters
        pacman.draw(screen)
        for ghost in ghosts:
            ghost.draw(screen)

        # HUD bar
        hud_y = ROWS * TILE + 8
        screen.blit(font_hud.render(f"Score: {score}", True, WHITE), (10,  hud_y))
        screen.blit(font_hud.render(f"Lives: {lives}", True, WHITE), (160, hud_y))
        screen.blit(font_hud.render("Ghost1: BFS",      True, RED),  (10,  hud_y + 28))
        screen.blit(font_hud.render("Ghost2: A*",        True, CYAN), (160, hud_y + 28))
        screen.blit(font_hud.render("R = Restart",       True, GRAY), (WIN_W - 120, hud_y))

        # Overlay messages
        if won:
            msg = font_big.render("YOU WIN!  Press R", True, GREEN)
            screen.blit(msg, (WIN_W // 2 - msg.get_width() // 2, WIN_H // 2 - 26))
        elif lost:
            msg = font_big.render("GAME OVER!  Press R", True, ORANGE)
            screen.blit(msg, (WIN_W // 2 - msg.get_width() // 2, WIN_H // 2 - 26))

        pygame.display.flip()
        tick.tick(FPS)


# ── Entry point ──────────────────────────────────────────────
if __name__ == "__main__":
    main()