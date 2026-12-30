"""Play a full game: watch the board, choose a move, place the piece, repeat.

The version used in the April 2026 demo was lost with the lab's Jetson. This
is a rebuild that joins the original vision, Minimax and arm scripts. The
camera code is tested on the demo video and the game loop on a simulated arm.
It has not been run on the real robot.

    python play_game.py                        camera and SO101 arm
    python play_game.py --dry-run              no arm: place the robot's pieces yourself
    python play_game.py --video game.mp4       only watch a recorded game
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "vision"), str(ROOT / "arm_so101")]

from game_logic import EMPTY, HUMAN, ROBOT, check_winner, get_best_move  # noqa: E402

CAMERA = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=640, height=480, framerate=30/1 ! "
    "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! "
    "video/x-raw, format=BGR ! appsink drop=true max-buffers=1 sync=false"
)

STABLE_READS = 15      # same reading this many times in a row before acting
MISPLACED_READS = 60   # settled readings without the expected piece before warning
PICKUP_SLOTS = 5


class StableBoard:
    """Ignores hands, the moving arm and one-off misreads."""

    def __init__(self, needed=STABLE_READS):
        self.needed = needed
        self.last = None
        self.count = 0

    def update(self, board):
        """Return the board once it has been read the same way enough times."""
        if board is None:
            return None
        self.count = self.count + 1 if board == self.last else 1
        self.last = board
        return board if self.count >= self.needed else None

    def reset(self):
        self.last, self.count = None, 0


def added_piece(old, new):
    """Return (cell, player) if exactly one piece was added, otherwise None."""
    changed = [i for i in range(9) if old[i] != new[i]]
    if len(changed) == 1 and old[changed[0]] == EMPTY:
        return changed[0], new[changed[0]]
    return None


def show(board, message):
    print()
    for r in range(3):
        print(" ".join(board[r * 3:r * 3 + 3]))
    print(message)


def play(read_board, place_piece):
    """Run one game. Returns (result, number of pieces that needed help).

    read_board() returns the current board, or None if it cannot be seen.
    It raises EOFError to stop.
    place_piece(slot, cell) picks from slot 1 to 5 and places in cell 0 to 8.
    """
    board = [EMPTY] * 9
    stable = StableBoard()
    slot = 1
    helped = 0
    show(board, "Your move.")

    while True:
        seen = stable.update(read_board())
        if seen is None or seen == board:
            continue
        change = added_piece(board, seen)
        if change is None or change[1] != HUMAN:
            continue

        board = seen
        if check_winner(board):
            break
        if slot > PICKUP_SLOTS:
            raise RuntimeError("No pieces left in the pickup slots.")

        cell = get_best_move(board)
        show(board, f"You played {change[0]}. Robot plays {cell}.")
        place_piece(slot, cell)
        slot += 1

        # Check with the camera that the piece landed where it should.
        expected = board.copy()
        expected[cell] = ROBOT
        stable.reset()
        waited = 0
        while True:
            seen = stable.update(read_board())
            if seen == expected:
                break
            # A quick player may already have moved: the main loop picks that up.
            early = added_piece(expected, seen) if seen else None
            if early and early[1] == HUMAN:
                break
            if seen is None:
                continue
            waited += 1
            if waited == MISPLACED_READS:
                helped += 1
                print(f"The piece is not in cell {cell}. Please move it there.")

        board = expected
        if check_winner(board):
            break
        show(board, "Your move.")

    result = {ROBOT: "Robot wins", HUMAN: "You win", "DRAW": "Draw"}[check_winner(board)]
    show(board, result)
    return result, helped


def watch(frames, reader):
    """Follow a recorded game and return its moves as (time, player, cell)."""
    board, moves, stable = [EMPTY] * 9, [], StableBoard()
    for seconds, frame in frames:
        seen = stable.update(reader.read(frame)[0])
        change = added_piece(board, seen) if seen else None
        turn = HUMAN if board.count(HUMAN) == board.count(ROBOT) else ROBOT
        if change and change[1] == turn:
            board = seen
            moves.append((seconds, change[1], change[0]))
            name = "Human" if change[1] == HUMAN else "Robot"
            show(board, f"{seconds:.1f} s: {name} played {change[0]}")
            if check_winner(board):
                break
    return moves


def main():
    import cv2
    from board_reader import PIECE_COLORS, BoardReader

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pieces", choices=PIECE_COLORS, default="purple-black")
    parser.add_argument("--dry-run", action="store_true", help="do not use the arm")
    parser.add_argument("--video", help="watch a recorded game instead of playing")
    args = parser.parse_args()
    reader = BoardReader(args.pieces)

    if args.video:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        def frames():
            n = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield n / fps, frame
                n += 1

        watch(frames(), reader)
        return

    cap = cv2.VideoCapture(CAMERA, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        sys.exit("Camera failed to open")

    def read_board():
        ok, frame = cap.read()
        if not ok:
            raise EOFError("Camera frame not received")
        board, flat = reader.read(frame)
        cv2.imshow("Board", frame if flat is None else flat)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise EOFError("Stopped")
        return board

    robot = None
    if args.dry_run:
        def place_piece(slot, cell):
            print(f"Dry run: place the robot's piece in cell {cell}.")
    else:
        import record_and_replay as arm
        arm.load_poses()  # fail now, before the arm moves, if none are recorded
        robot = arm.connect_robot()

        def place_piece(slot, cell):
            # Recorded poses are named cell_1 to cell_9
            arm.pick_and_place(robot, f"pickup_{slot}", f"cell_{cell + 1}")

    try:
        play(read_board, place_piece)
    except EOFError as stop:
        print(stop)
    finally:
        if robot is not None:
            robot.disconnect()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
