import numpy as np
import chess
import sys
from tqdm import tqdm
import struct
from stockfish import Stockfish
from helpers.chess_helpers import *

read_file = "data_processing/processed_data/lichess_2018jan_fen.txt"

if len(sys.argv) > 1:
    read_file = sys.argv[1]


f = open(read_file, "r")
fen_data = f.read().split("\n")
f.close()

stockfish = Stockfish(path="data_processing/stockfish/stockfish-windows-x86-64-avx2.exe") # Example for Windows


def write_data_value(f, board, eval):
    bbs = get_bitboards(board)

    castling_number = get_castling_number(board)
    en_passant_square = get_enpassant_square(board)

    board_info = castling_number << 4 | en_passant_square

    color = board.turn

    f.write(struct.pack(">16Q", *bbs))
    
    f.write(struct.pack("B", board_info))
    f.write(struct.pack("B", color))

    f.write(struct.pack(">h", eval))

    




"""

file format

(HEADER)
magic number  dataset size  feature size(130bytes)  label bytes (2 bytes)
[4 bytes]     [4 bytes]     [4 bytes]               [4 bytes]

(BODY) [130 bytes] + [2 bytes]
16 bitboards    white castle + black castle  en passant   board color  centipawn eval
[8 bytes] x 16  [4 bits]                     [4 bits]     [1 bit]      [2 bytes]



"""

# stockfish.set_fen_position("1r3rk1/1p3ppp/2pbpn2/pqPpN3/1P6/P1B1P2P/3P1PP1/R2Q1RK1 w - - 0 1")

# evaluation = stockfish.get_evaluation(1)["value"]
# print(type(evaluation))
# exit()

data = []

FEATURE_SIZE = 130
LABEL_SIZE = 2


with open("data_processing/processed_data/temp_data.ubyte", "wb") as f:
    n_data = len(fen_data)

    f.write(struct.pack(">I", 0x43485353))   # magic (idk what this means)
    f.write(struct.pack(">I", n_data))
    f.write(struct.pack(">I", FEATURE_SIZE))           # feature bytes
    f.write(struct.pack(">I", LABEL_SIZE))

    for fen in tqdm(fen_data):
        # get evaluation
        stockfish.set_fen_position(fen)
        evaluation = stockfish.get_evaluation(1)["value"]

        # get bitboards
        board = chess.Board(fen)

        evaluation -= get_material_eval(board)


        write_data_value(f, board, evaluation)