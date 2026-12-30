# tic_tac_toe_vision.py
# Tracks the board, reads the pieces and shows the robot's best move.
# Keys: q = quit, r = reset the board calibration

import cv2
import numpy as np
import os

from game_logic import EMPTY, HUMAN, ROBOT, get_best_move, get_status_text

# -----------------------------
# Low latency camera pipeline
# -----------------------------
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=640, height=480, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false"
)

cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Camera failed to open")
    exit()
else:
    print("Camera opened successfully")

# -----------------------------
# ArUco setup
# -----------------------------
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
aruco_params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

TOP_LEFT = 1
TOP_RIGHT = 3
BOTTOM_LEFT = 0
BOTTOM_RIGHT = 2

required_ids = [TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT]

CALIB_FILE = "board_corners_relative_to_aruco.npy"

REF_SIZE = 800
WARP_SIZE = 450
CELL_SIZE = WARP_SIZE // 3

PREVIEW_SIZE = 240

ARUCO_EVERY_N_FRAMES = 3
PIECE_EVERY_N_FRAMES = 5

# -----------------------------
# Color thresholds
# -----------------------------
BLUE_LOWER = np.array([90, 80, 40])
BLUE_UPPER = np.array([130, 255, 255])

ORANGE_LOWER = np.array([5, 80, 80])
ORANGE_UPPER = np.array([25, 255, 255])

MIN_PIXELS = 900

clicked_points = []
saved_board_pts_ref = None

last_board_pts_img = None
last_board_state = [EMPTY] * 9
last_best_move = None
last_status = "Waiting"

frame_count = 0


def marker_center(marker_corners):
    return np.mean(marker_corners, axis=0)


def get_marker_reference_points(corners, ids):
    tl = corners[np.where(ids == TOP_LEFT)[0][0]][0]
    tr = corners[np.where(ids == TOP_RIGHT)[0][0]][0]
    bl = corners[np.where(ids == BOTTOM_LEFT)[0][0]][0]
    br = corners[np.where(ids == BOTTOM_RIGHT)[0][0]][0]

    return np.array(
        [
            marker_center(tl),
            marker_center(tr),
            marker_center(br),
            marker_center(bl),
        ],
        dtype=np.float32,
    )


# -----------------------------
# Detection
# -----------------------------
def detect_piece_in_cell(cell):
    hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER)
    orange_mask = cv2.inRange(hsv, ORANGE_LOWER, ORANGE_UPPER)

    blue_mask = cv2.medianBlur(blue_mask, 5)
    orange_mask = cv2.medianBlur(orange_mask, 5)

    blue_pixels = cv2.countNonZero(blue_mask)
    orange_pixels = cv2.countNonZero(orange_mask)

    if blue_pixels > orange_pixels and blue_pixels > MIN_PIXELS:
        return ROBOT

    if orange_pixels > blue_pixels and orange_pixels > MIN_PIXELS:
        return HUMAN

    return EMPTY


def detect_board_state(warped):
    board = [EMPTY] * 9

    for row in range(3):
        for col in range(3):
            cell_id = row * 3 + col

            x1 = col * CELL_SIZE
            y1 = row * CELL_SIZE
            x2 = x1 + CELL_SIZE
            y2 = y1 + CELL_SIZE

            margin = 15

            cell = warped[
                y1 + margin:y2 - margin,
                x1 + margin:x2 - margin,
            ]

            board[cell_id] = detect_piece_in_cell(cell)

    return board


# -----------------------------
# Drawing
# -----------------------------
def draw_original_grid(display, board_pts_img):
    tl, tr, br, bl = board_pts_img

    cv2.polylines(
        display,
        [board_pts_img.astype(np.int32)],
        True,
        (0, 255, 0),
        2,
    )

    for i in range(1, 3):
        alpha = i / 3

        top = (1 - alpha) * tl + alpha * tr
        bottom = (1 - alpha) * bl + alpha * br

        left = (1 - alpha) * tl + alpha * bl
        right = (1 - alpha) * tr + alpha * br

        cv2.line(
            display,
            tuple(top.astype(int)),
            tuple(bottom.astype(int)),
            (255, 0, 0),
            2,
        )

        cv2.line(
            display,
            tuple(left.astype(int)),
            tuple(right.astype(int)),
            (255, 0, 0),
            2,
        )


def draw_warped_grid(warped, board, best_move):
    for i in range(1, 3):
        cv2.line(
            warped,
            (i * CELL_SIZE, 0),
            (i * CELL_SIZE, WARP_SIZE),
            (255, 0, 0),
            2,
        )

        cv2.line(
            warped,
            (0, i * CELL_SIZE),
            (WARP_SIZE, i * CELL_SIZE),
            (255, 0, 0),
            2,
        )

    for row in range(3):
        for col in range(3):
            cell_id = row * 3 + col

            cx = col * CELL_SIZE + CELL_SIZE // 2
            cy = row * CELL_SIZE + CELL_SIZE // 2

            piece = board[cell_id]

            if piece == HUMAN:
                text = f"{cell_id}:O"
                color = (0, 100, 255)

            elif piece == ROBOT:
                text = f"{cell_id}:B"
                color = (255, 0, 0)

            else:
                text = f"{cell_id}:."
                color = (0, 0, 255)

            cv2.putText(
                warped,
                text,
                (cx - 35, cy + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

    if best_move is not None:
        row = best_move // 3
        col = best_move % 3

        cx = col * CELL_SIZE + CELL_SIZE // 2
        cy = row * CELL_SIZE + CELL_SIZE // 2

        cv2.circle(
            warped,
            (cx, cy),
            25,
            (0, 255, 255),
            3,
        )

        cv2.putText(
            warped,
            "BLUE",
            (cx - 38, cy - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )


def add_preview(display, warped):
    small = cv2.resize(warped, (PREVIEW_SIZE, PREVIEW_SIZE))

    x1, y1 = 30, 80
    x2, y2 = x1 + PREVIEW_SIZE, y1 + PREVIEW_SIZE

    display[y1:y2, x1:x2] = small

    cv2.rectangle(
        display,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2,
    )

    cv2.putText(
        display,
        "Warped Board",
        (x1 + 8, y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )


def print_board(board, status):
    print()
    print(board[0], board[1], board[2])
    print(board[3], board[4], board[5])
    print(board[6], board[7], board[8])
    print(status)


# -----------------------------
# Mouse calibration
# -----------------------------
def mouse_callback(event, x, y, flags, param):
    global clicked_points

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(clicked_points) < 4:
            clicked_points.append([x, y])
            print(f"Clicked point {len(clicked_points)}: ({x}, {y})")


# -----------------------------
# Load calibration
# -----------------------------
if os.path.exists(CALIB_FILE):
    saved_board_pts_ref = np.load(CALIB_FILE).astype(np.float32)
    print("Loaded saved ArUco-relative board calibration.")
else:
    print("No saved calibration found.")
    print("Click real board corners:")
    print("1 top-left")
    print("2 top-right")
    print("3 bottom-right")
    print("4 bottom-left")


cv2.namedWindow("Original Camera View")
cv2.setMouseCallback("Original Camera View", mouse_callback)


while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame not received")
        break

    frame_count += 1
    display = frame.copy()

    # -----------------------------
    # Detect ArUco only every few frames
    # -----------------------------
    if frame_count % ARUCO_EVERY_N_FRAMES == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:
            ids = ids.flatten()
            cv2.aruco.drawDetectedMarkers(display, corners, ids)

            if all(marker_id in ids for marker_id in required_ids):
                marker_pts_img = get_marker_reference_points(corners, ids)

                marker_pts_ref = np.array(
                    [
                        [0, 0],
                        [REF_SIZE - 1, 0],
                        [REF_SIZE - 1, REF_SIZE - 1],
                        [0, REF_SIZE - 1],
                    ],
                    dtype=np.float32,
                )

                H_img_to_ref = cv2.getPerspectiveTransform(
                    marker_pts_img,
                    marker_pts_ref,
                )

                H_ref_to_img = cv2.getPerspectiveTransform(
                    marker_pts_ref,
                    marker_pts_img,
                )

                if len(clicked_points) == 4 and saved_board_pts_ref is None:
                    clicked_np = np.array(
                        clicked_points,
                        dtype=np.float32,
                    ).reshape(-1, 1, 2)

                    board_pts_ref = cv2.perspectiveTransform(
                        clicked_np,
                        H_img_to_ref,
                    )

                    saved_board_pts_ref = board_pts_ref.reshape(4, 2)

                    np.save(CALIB_FILE, saved_board_pts_ref)

                    clicked_points = []

                    print("Saved board corners relative to ArUco markers.")

                if saved_board_pts_ref is not None:
                    board_ref_np = saved_board_pts_ref.reshape(-1, 1, 2)

                    last_board_pts_img = cv2.perspectiveTransform(
                        board_ref_np,
                        H_ref_to_img,
                    ).reshape(4, 2)

    # -----------------------------
    # Use last known board position
    # -----------------------------
    if last_board_pts_img is not None:
        draw_original_grid(display, last_board_pts_img)

        dst_pts = np.array(
            [
                [0, 0],
                [WARP_SIZE - 1, 0],
                [WARP_SIZE - 1, WARP_SIZE - 1],
                [0, WARP_SIZE - 1],
            ],
            dtype=np.float32,
        )

        H_board = cv2.getPerspectiveTransform(
            last_board_pts_img.astype(np.float32),
            dst_pts,
        )

        warped = cv2.warpPerspective(
            frame,
            H_board,
            (WARP_SIZE, WARP_SIZE),
        )

        # Detect pieces only every few frames
        if frame_count % PIECE_EVERY_N_FRAMES == 0:
            new_board_state = detect_board_state(warped)

            if new_board_state != last_board_state:
                last_board_state = new_board_state.copy()
                last_best_move = get_best_move(last_board_state)
                last_status = get_status_text(last_board_state, last_best_move)

                print_board(last_board_state, last_status)

        draw_warped_grid(warped, last_board_state, last_best_move)
        add_preview(display, warped)

        cv2.putText(
            display,
            last_status,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

        if last_best_move is not None:
            cv2.putText(
                display,
                f"AI suggests BLUE at cell {last_best_move}",
                (30, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

    else:
        cv2.putText(
            display,
            "Waiting for board tracking/calibration",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
        )

    # Show clicked points only during calibration
    if saved_board_pts_ref is None:
        for i, pt in enumerate(clicked_points):
            x, y = pt

            cv2.circle(
                display,
                (x, y),
                6,
                (0, 255, 255),
                -1,
            )

            cv2.putText(
                display,
                str(i + 1),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

    cv2.imshow("Original Camera View", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("r"):
        clicked_points = []
        saved_board_pts_ref = None
        last_board_pts_img = None
        last_board_state = [EMPTY] * 9
        last_best_move = None
        last_status = "Waiting"

        if os.path.exists(CALIB_FILE):
            os.remove(CALIB_FILE)

        print("Reset calibration. Click 4 board corners again.")


cap.release()
cv2.destroyAllWindows()
