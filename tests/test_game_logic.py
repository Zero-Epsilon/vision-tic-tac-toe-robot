"""Plays the robot against every possible sequence of human moves."""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from game_logic import EMPTY, HUMAN, ROBOT, check_winner, get_best_move


@lru_cache(maxsize=None)
def robot_move(board):
    return get_best_move(list(board))


def play_all(board=(EMPTY,) * 9):
    """Return the result of every game reachable from this board."""
    results = []
    for i in (i for i in range(9) if board[i] == EMPTY):
        b = list(board)
        b[i] = HUMAN
        if check_winner(b) is None:
            b[robot_move(tuple(b))] = ROBOT
        winner = check_winner(b)
        results += [winner] if winner else play_all(tuple(b))
    return results


def test_robot_never_loses():
    results = play_all()
    assert HUMAN not in results
    print(f"{len(results)} games: {results.count(ROBOT)} robot wins, "
          f"{results.count('DRAW')} draws, 0 losses")


def test_robot_takes_win_and_blocks():
    assert get_best_move(list("BB.OO...O")) == 2
    assert get_best_move(list("OO..B....")) == 2


if __name__ == "__main__":
    test_robot_never_loses()
    test_robot_takes_win_and_blocks()
