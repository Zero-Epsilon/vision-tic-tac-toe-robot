"""Plays whole games with a simulated board, person and arm."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_game import EMPTY, HUMAN, ROBOT, play


class SimulatedTable:
    """A person who plays at random, and an arm that sometimes misses."""

    def __init__(self, seed, miss_rate=0.0):
        self.rng = random.Random(seed)
        self.miss_rate = miss_rate
        self.board = [EMPTY] * 9
        self.humans_turn = True
        self.missed = None
        self.misses = 0
        self.used_slots = []
        self.reads = 0

    def read(self):
        self.reads += 1
        assert self.reads < 50000, "game is stuck"
        if self.reads % 40 == 0:                       # person acts now and then
            if self.missed is not None and self.reads % 200 == 0:
                self.board[self.missed], self.missed = ROBOT, None
                self.humans_turn = True
            elif self.humans_turn and EMPTY in self.board:
                free = [i for i in range(9) if self.board[i] == EMPTY]
                self.board[self.rng.choice(free)] = HUMAN
                self.humans_turn = False
        if self.rng.random() < 0.1:
            return None                                # markers hidden
        seen = self.board.copy()
        if self.rng.random() < 0.05:                   # one-off misread
            seen[self.rng.randrange(9)] = self.rng.choice([HUMAN, ROBOT, EMPTY])
        return seen

    def place(self, slot, cell):
        assert self.board[cell] == EMPTY, "robot chose a full cell"
        self.used_slots.append(slot)
        if self.rng.random() < self.miss_rate:
            self.missed = cell
            self.misses += 1
        else:
            self.board[cell] = ROBOT
            self.humans_turn = True


def test_full_games():
    for seed in range(200):
        table = SimulatedTable(seed)
        result, helped = play(table.read, table.place)
        assert result != "You win"
        assert helped == 0
        assert table.used_slots == list(range(1, len(table.used_slots) + 1))


def test_recovers_from_misplaced_pieces():
    total = 0
    for seed in range(200):
        table = SimulatedTable(seed, miss_rate=0.3)
        result, helped = play(table.read, table.place)
        assert result != "You win"
        assert helped <= table.misses
        total += table.misses
    assert total > 0


if __name__ == "__main__":
    test_full_games()
    test_recovers_from_misplaced_pieces()
    print("400 simulated games finished, robot never lost")
