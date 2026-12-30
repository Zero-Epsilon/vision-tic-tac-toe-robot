"""Tic-tac-toe rules and Minimax move selection.

The board is a list of 9 cells, numbered left to right, top to bottom.
The human (orange) moves first and the robot (blue) replies.
"""

ROBOT = "B"   # Blue
HUMAN = "O"   # Orange
EMPTY = "."


def check_winner(board):
    wins = [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [0, 3, 6],
        [1, 4, 7],
        [2, 5, 8],
        [0, 4, 8],
        [2, 4, 6],
    ]

    for a, b, c in wins:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]

    if EMPTY not in board:
        return "DRAW"

    return None


def is_robot_turn(board):
    orange_count = board.count(HUMAN)
    blue_count = board.count(ROBOT)

    # Human orange starts first.
    # Robot blue moves only after orange has one extra move.
    return orange_count == blue_count + 1


def is_human_turn(board):
    orange_count = board.count(HUMAN)
    blue_count = board.count(ROBOT)

    return orange_count == blue_count


def board_is_valid(board):
    orange_count = board.count(HUMAN)
    blue_count = board.count(ROBOT)

    if blue_count > orange_count:
        return False

    if orange_count > blue_count + 1:
        return False

    return True


def minimax(board, robot_turn):
    winner = check_winner(board)

    if winner == ROBOT:
        return 10

    if winner == HUMAN:
        return -10

    if winner == "DRAW":
        return 0

    if robot_turn:
        best_score = -999

        for i in range(9):
            if board[i] == EMPTY:
                board[i] = ROBOT
                score = minimax(board, False)
                board[i] = EMPTY

                best_score = max(best_score, score)

        return best_score

    else:
        best_score = 999

        for i in range(9):
            if board[i] == EMPTY:
                board[i] = HUMAN
                score = minimax(board, True)
                board[i] = EMPTY

                best_score = min(best_score, score)

        return best_score


def get_best_move(board):
    if check_winner(board) is not None:
        return None

    if not board_is_valid(board):
        return None

    if not is_robot_turn(board):
        return None

    best_score = -999
    best_move = None

    for i in range(9):
        if board[i] == EMPTY:
            board[i] = ROBOT
            score = minimax(board, False)
            board[i] = EMPTY

            if score > best_score:
                best_score = score
                best_move = i

    return best_move


def get_status_text(board, best_move):
    winner = check_winner(board)

    if winner == ROBOT:
        return "Blue robot wins"

    if winner == HUMAN:
        return "Orange human wins"

    if winner == "DRAW":
        return "Draw"

    if not board_is_valid(board):
        return "Invalid board state"

    if is_human_turn(board):
        return "Human turn: place ORANGE"

    if is_robot_turn(board):
        if best_move is not None:
            return f"Robot turn: place BLUE at cell {best_move}"

        return "Robot turn"

    return "Waiting"
