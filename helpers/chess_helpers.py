from helpers.general_helpers import *
import chess

def get_pin_squares(board):
    bb = invert_bits(0)
    for sq_i in range(64):
        inv_bb = invert_bits(int(board.pin(not board.turn, sq_i)))

        if inv_bb != 0:
            bb &= inv_bb

    return invert_bits(bb)


def get_color_pieces_squares(board, col):
    all_white_squares = []

    for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]:
        all_white_squares.extend(list(board.pieces(piece_type, col)))

    return all_white_squares

def get_attack_squares(board, color):
    bb = 0
    for sq_i in get_color_pieces_squares(board, color):
        bb |= board.attacks_mask(sq_i)

    return bb

def get_check_squares(board):
    return int(board.checkers())
    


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
    print("/n")

def get_bitboards(board):
    bitboards = []

    # piece bitboards
    for p_i in range(12):
        p_color = p_i // 6
        p_type = p_i % 6 + 1
    
        bb = board.pieces(p_type, p_color)
        bitboards.append(bb)

    # additional info
    bitboards.append(get_pin_squares(board))
    bitboards.append(get_check_squares(board))    
    bitboards.append(get_attack_squares(board, chess.WHITE))    
    bitboards.append(get_attack_squares(board, chess.BLACK))

    return bitboards

def get_enpassant_square(board):
    if board.ep_square is None:
        return 0
    return board.ep_square % 8

def get_castling_rights(board):
    wks = board.has_kingside_castling_rights(chess.WHITE)
    wqs = board.has_queenside_castling_rights(chess.WHITE)
    bks = board.has_kingside_castling_rights(chess.BLACK)
    bqs = board.has_queenside_castling_rights(chess.BLACK)

    return wks, wqs, bks, bqs
    

def get_castling_number(board):
    wks, wqs, bks, bqs = get_castling_rights(board)

    return wks << 3 | wqs << 2 | bks << 1 | bqs


def get_material_eval(board):
    # Standard piece values in centipawns
    piece_values = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900
    }
    
    score = 0
    for piece_type in piece_values:
        # Add value for white pieces, subtract for black pieces
        score += len(board.pieces(piece_type, chess.WHITE)) * piece_values[piece_type]
        score -= len(board.pieces(piece_type, chess.BLACK)) * piece_values[piece_type]
        
    return score

PIECE_MAP = {
    6: "P",
    7: "N",
    8: "B",
    9: "R",
    10: "Q",
    11: "K",
    0: "p",
    1: "n",
    2: "b",
    3: "r",
    4: "q",
    5: "k",
}

def tensor_to_board(board_tensor: torch.Tensor):
    """
    board_tensor: shape [12, 8, 8]
    returns: 8x8 list of piece chars / '.'
    """
    if board_tensor.shape != (12, 8, 8):
        raise ValueError(f"Expected tensor shape (12, 8, 8), got {tuple(board_tensor.shape)}")

    board = [["." for _ in range(8)] for _ in range(8)]

    for plane in range(12):
        for row in range(8):
            for col in range(8):
                if board_tensor[plane, 7-row, col].item() != 0:
                    if board[row][col] != ".":
                        raise ValueError(f"Multiple pieces on square ({row}, {col})")
                    board[row][col] = PIECE_MAP[plane]

    return board

def print_board(board):
    print("  a b c d e f g h")
    for row in range(8):
        rank = 8 - row
        print(f"{rank} " + " ".join(board[row]))
    print()

def print_tensor_as_board(board_tensor: torch.Tensor):
    board = tensor_to_board(board_tensor)
    print_board(board)

def board_to_fen_placement(board):
    """
    Converts an 8x8 board of piece chars / '.' into the piece-placement part of FEN.
    """
    ranks = []

    for row in range(8):
        empty_count = 0
        fen_rank = ""

        for col in range(8):
            piece = board[row][col]
            if piece == ".":
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_rank += str(empty_count)
                    empty_count = 0
                fen_rank += piece

        if empty_count > 0:
            fen_rank += str(empty_count)

        ranks.append(fen_rank)

    return "/".join(ranks)


def tensor_to_fen(
    board_tensor: torch.Tensor,
    side_to_move: int = 0,
    castling_rights: str = "-",
    en_passant: str = "-",
    halfmove_clock: int = 0,
    fullmove_number: int = 1,
):
    """
    Converts a [12, 8, 8] tensor into a full FEN string.

    side_to_move:
        0 -> white
        1 -> black

    castling_rights:
        e.g. "KQkq", "Kq", or "-"

    en_passant:
        e.g. "e3" or "-"
    """
    board = tensor_to_board(board_tensor)
    placement = board_to_fen_placement(board)
    stm = "w" if side_to_move == 0 else "b"

    return f"{placement} {stm} {castling_rights} {en_passant} {halfmove_clock} {fullmove_number}"
