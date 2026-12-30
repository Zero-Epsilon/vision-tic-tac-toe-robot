"""Find the printed board from its ArUco markers and read the pieces on it.

Cells are numbered 0 to 8, left to right and top to bottom, with the board
turned so that marker 0 is at the top left.
"""
import cv2
import numpy as np

from game_logic import EMPTY, HUMAN, ROBOT

WARP_SIZE = 450
CELL_SIZE = WARP_SIZE // 3
CELL_MARGIN = 15
MIN_PIXELS = 1200      # out of 14400 pixels checked in each cell
MIN_MARKERS = 2        # the arm often hides one or two of the four

# Top-left corner and size of each marker, and the outer grid corners,
# in pixels of docs/board_aruco.png.
MARKERS = {0: (204, 58), 1: (1611, 64), 2: (203, 1352), 3: (1611, 1354)}
MARKER_SIZE = 170
GRID = np.float32([[438, 282], [1552, 282], [1552, 1296], [438, 1296]])

# HSV ranges (low, high) for each player's pieces. Retune for your lighting.
PIECE_COLORS = {
    "purple-black": {
        ROBOT: ((118, 85, 90), (150, 255, 255)),
        HUMAN: ((0, 0, 0), (180, 255, 75)),
    },
    "blue-orange": {
        ROBOT: ((90, 80, 40), (130, 255, 255)),
        HUMAN: ((5, 80, 80), (25, 255, 255)),
    },
}


class BoardReader:
    def __init__(self, pieces="purple-black"):
        self.colors = PIECE_COLORS[pieces]
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters(),
        )
        size = WARP_SIZE
        self.print_to_warp = cv2.getPerspectiveTransform(
            GRID, np.float32([[0, 0], [size, 0], [size, size], [0, size]])
        )

    def flatten(self, frame):
        """Return a square top-down view of the grid, or None if not found."""
        corners, ids, _ = self.detector.detectMarkers(frame)
        if ids is None:
            return None

        seen = {int(i): c[0] for i, c in zip(ids.flatten(), corners) if int(i) in MARKERS}
        if len(seen) < MIN_MARKERS:
            return None

        s = MARKER_SIZE
        printed = np.concatenate([
            np.float32([[0, 0], [s, 0], [s, s], [0, s]]) + np.float32(MARKERS[i])
            for i in seen
        ])
        image_to_print, _ = cv2.findHomography(
            np.concatenate(list(seen.values())), printed, cv2.RANSAC, 10.0
        )
        if image_to_print is None:
            return None
        return cv2.warpPerspective(
            frame, self.print_to_warp @ image_to_print, (WARP_SIZE, WARP_SIZE)
        )

    def read_cell(self, cell):
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        counts = {
            player: cv2.countNonZero(cv2.medianBlur(cv2.inRange(hsv, low, high), 5))
            for player, (low, high) in self.colors.items()
        }
        player = max(counts, key=counts.get)
        return player if counts[player] > MIN_PIXELS else EMPTY

    def read(self, frame):
        """Return (board, flattened view). Both are None if there is no board."""
        flat = self.flatten(frame)
        if flat is None:
            return None, None
        m = CELL_MARGIN
        board = [
            self.read_cell(flat[r * CELL_SIZE + m:(r + 1) * CELL_SIZE - m,
                                c * CELL_SIZE + m:(c + 1) * CELL_SIZE - m])
            for r in range(3) for c in range(3)
        ]
        return board, flat
