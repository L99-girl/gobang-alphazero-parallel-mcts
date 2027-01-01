from __future__ import print_function
import sys
sys.path.append('..')
from Game import Game
from .GobangLogic import Board
import numpy as np


class GobangGame(Game):
    def __init__(self, n=15, nir=5, candidate_radius=0):
        self.n = n
        self.n_in_row = nir
        self.candidate_radius = candidate_radius

    def getInitBoard(self):
        b = Board(self.n)
        return np.array(b.pieces)

    def getBoardSize(self):
        return (self.n, self.n)

    def getActionSize(self):
        return self.n * self.n + 1

    def getNextState(self, board, player, action):
        if action == self.n * self.n:
            return (board, -player)
        b = Board(self.n)
        b.pieces = np.copy(board)
        move = (int(action / self.n), action % self.n)
        b.execute_move(move, player)
        return (b.pieces, -player)

    def getValidMoves(self, board, player):
        valids = [0] * self.getActionSize()
        b = Board(self.n)
        b.pieces = np.copy(board)
        legalMoves = b.get_legal_moves(player)

        if len(legalMoves) == 0:
            valids[-1] = 1
            return np.array(valids)

        if self.candidate_radius is not None and self.candidate_radius > 0:
            occupied = np.argwhere(np.asarray(board) != 0)
            if len(occupied) == 0:
                if self.n % 2 == 1:
                    candidates = [(self.n // 2, self.n // 2)]
                else:
                    c1 = self.n // 2 - 1
                    c2 = self.n // 2
                    candidates = [(c1, c1), (c1, c2), (c2, c1), (c2, c2)]
            else:
                r = int(self.candidate_radius)
                candidates_set = set()
                for (ox, oy) in occupied:
                    ox_i, oy_i = int(ox), int(oy)
                    for dx in range(-r, r + 1):
                        for dy in range(-r, r + 1):
                            if dx == 0 and dy == 0:
                                continue
                            nx, ny = ox_i + dx, oy_i + dy
                            if 0 <= nx < self.n and 0 <= ny < self.n and board[nx][ny] == 0:
                                candidates_set.add((nx, ny))
                candidates = list(candidates_set) if candidates_set else legalMoves
        else:
            candidates = legalMoves

        for x, y in candidates:
            valids[self.n * x + y] = 1
        return np.array(valids)

    def getGameEnded(self, board, player):
        b = Board(self.n)
        b.pieces = np.copy(board)
        n = self.n_in_row

        for w in range(self.n):
            for h in range(self.n):
                if (w in range(self.n - n + 1) and board[w][h] != 0 and
                        len(set(board[i][h] for i in range(w, w + n))) == 1):
                    return board[w][h] * player
                if (h in range(self.n - n + 1) and board[w][h] != 0 and
                        len(set(board[w][j] for j in range(h, h + n))) == 1):
                    return board[w][h] * player
                if (w in range(self.n - n + 1) and h in range(self.n - n + 1) and board[w][h] != 0 and
                        len(set(board[w + k][h + k] for k in range(n))) == 1):
                    return board[w][h] * player
                if (w in range(self.n - n + 1) and h in range(n - 1, self.n) and board[w][h] != 0 and
                        len(set(board[w + l][h - l] for l in range(n))) == 1):
                    return board[w][h] * player
        if b.has_legal_moves():
            return 0
        return 1e-4

    def getScore(self, board, player):
        b = np.copy(board)
        r = self.getGameEnded(b, player)
        if r > 0.5:
            return 1e6
        if r < -0.5:
            return -1e6

        n = self.n
        win_n = self.n_in_row
        score = float(np.sum(b == player) - np.sum(b == -player))

        for x in range(n):
            for y in range(n):
                val = b[x][y]
                if val == 0:
                    continue
                sign = 1.0 if val == player else -1.0
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    cnt = 1
                    for k in range(1, win_n):
                        nx, ny = x + dx * k, y + dy * k
                        if 0 <= nx < n and 0 <= ny < n and b[nx][ny] == val:
                            cnt += 1
                        else:
                            break
                    if cnt >= win_n:
                        score += sign * 10000.0
                    else:
                        score += sign * (cnt ** 2)
        return score

    def getCanonicalForm(self, board, player):
        return player * board

    def getSymmetries(self, board, pi):
        assert (len(pi) == self.n ** 2 + 1)
        pi_board = np.reshape(pi[:-1], (self.n, self.n))
        l = []

        for i in range(1, 5):
            for j in [True, False]:
                newB = np.rot90(board, i)
                newPi = np.rot90(pi_board, i)
                if j:
                    newB = np.fliplr(newB)
                    newPi = np.fliplr(newPi)
                l += [(newB, list(newPi.ravel()) + [pi[-1]])]
        return l

    def stringRepresentation(self, board):
        return board.tobytes()

    @staticmethod
    def display(board):
        n = board.shape[0]
        for y in range(n):
            print(y, "|", end="")
        print("")
        print(" -----------------------")
        for y in range(n):
            print(y, "|", end="")
            for x in range(n):
                piece = board[y][x]
                if piece == -1:
                    print("b ", end="")
                elif piece == 1:
                    print("W ", end="")
                else:
                    print("- ", end="")
            print("|")
        print("   -----------------------")