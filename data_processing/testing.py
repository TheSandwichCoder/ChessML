import numpy as np
import struct
import chess

def print_bitboard(bitboard):
    for rank in range(7, -1, -1):
        row = ""
        for file in range(8):
            square = chess.square(file, rank)
            if (bitboard >> square) & 1:
                row += "X "
            else:
                row += ". "
        print(row)
    print("\n")

with open("data_processing/processed_data/temp_data.ubyte", "rb") as f:
    magic = struct.unpack(">I", f.read(4))[0]
    n = struct.unpack(">I", f.read(4))[0]
    feature_bytes = struct.unpack(">I", f.read(4))[0]
    label_bytes = struct.unpack(">I", f.read(4))[0]

    print(magic,    n,    feature_bytes,    label_bytes,)
    for i in range(5):
        # features = np.frombuffer(f.read(feature_bytes), dtype=np.uint8)
        bitboards = struct.unpack(">16Q", f.read(128))

        board_info = struct.unpack("B", f.read(1))[0]
        color = struct.unpack("B", f.read(1))[0]

        eval_cp = struct.unpack(">h", f.read(label_bytes))[0]
        print(eval_cp)
        print(color)
        
        

