# Inspired by Sebastian Lagues Code

import chess.pgn
import random
import math 
from tqdm import tqdm

positions = []

n_games = 10_000_000

# 10 million games?

with open("data_processing\game_data\lichess_2018jan.pgn") as pgn:
    for i in tqdm(range(n_games)):
        game = chess.pgn.read_game(pgn)
        moves = game.mainline_moves()
        n_moves = len(list(moves))
        board = game.board()

        plyToPlay = random.randint(0, n_moves)

        numPlyPlayed = 0

        for move in moves:
            board.push(move)
            numPlyPlayed += 1

            if numPlyPlayed == plyToPlay:
                fen = board.fen()

                positions.append(fen)
                break

f = open("data_processing/processed_data/lichess_2018jan_fen.txt", "w")

for pos in positions:
    f.write(pos + "\n")

f.close()