import chess
import sys
import random

read_file = "data_processing/processed_data/lichess_2018jan_fen.txt"

if len(sys.argv) > 1:
    read_file = sys.argv[1]


f = open(read_file, "r")
fen_data = f.read().split("\n")
f.close()
data_length = len(fen_data)

print("Press q to quit")
while True:
    v = input()
    if v == "q":
        break

    board_i = random.randint(0, data_length)

    board = chess.Board(fen_data[board_i])
    print(f"Board i: {board_i}")
    print(board)







    