
from helpers.chess_helpers import *
from helpers.general_helpers import *
from helpers.model_constructors import get_nn_model
import time


def board_to_tensor(board):
    bbs = get_bitboards(board)

    castling_number = get_castling_number(board)
    en_passant_square = get_enpassant_square(board)

    board_info = castling_number << 4 | en_passant_square

    color = board.turn

    bb_tensor = bitboards_to_tensor(bbs)
    extra_tensor = torch.cat([extra_info_to_tensor(board_info), color_to_tensor(color)], dim=0)

    features = torch.cat([bb_tensor.flatten(), extra_tensor], dim=0)

    return features

class Bot:
    def __init__(self, model):
        self.model = model
        self.time_alloc = 1000 # in ms
        self.nodes_visited = 0
        self.timer = None

    def get_static_eval(self, board):
        pass
        # bbs = get_bitboards(board)

        # castling_number = get_castling_number(board)
        # en_passant_square = get_enpassant_square(board)

        # board_info = castling_number << 4 | en_passant_square

        # color = board.turn

    def get_rel_static_eval(self, board):
        eval = self.get_static_eval(board)

        if board.turn:
            return eval

        else:
            return -eval
        
    def get_unrel_eval(self, board, eval):
        if board.turn:
            return eval
        else:
            return -eval

    def get_best_move(self, board):
        self.timer = time.perf_counter()
        self.nodes_visited = 0

        best_mv = None
        best_eval = -10000

        for depth in range(1, 30):
            board_eval, mv = self.negamax(board, depth, -10000, 10000)


            if mv != None:
                print(f"depth {depth}: [{mv}] {board_eval}")
                best_eval = board_eval
                best_mv = mv

            break

            

        return best_mv, self.get_unrel_eval(board, best_eval)

    def perft(self, board, depth):
        if depth <= 0:
            return 1
        
        total_nodes = 0

        for mv in board.legal_moves:
            board.push(mv)

            total_nodes += self.perft(board, depth - 1)

            board.pop()

        return total_nodes


    def negamax(self, board, depth, a, b):
        self.nodes_visited += 1

        if depth == 0:
            return self.get_rel_static_eval(board), None

        
        max_val = -100000
        best_mv = None


        for mv in board.legal_moves:
            if self.nodes_visited % 10 == 0:
                ms_since = (time.perf_counter() - self.timer) * 1000

                if ms_since > self.time_alloc:
                    return -max_val, None

            # make move
            board.push(mv)

            value, _ = self.negamax(board, depth - 1, -b, -a)
            value = -value

            if value > max_val:
                max_val = max(max_val, value)
                best_mv = mv

            a = max(a, value)

            # unmake move
            board.pop()

            if a > b:
                break

        return max_val, best_mv
    
class DummyBot(Bot):
    def __init__(self):
        super().__init__(None)

    # base eval function
    def get_static_eval(self, board):
        return get_material_eval(board)
        

class NNBot(Bot):
    def __init__(self):
        self.device = torch.device("cpu")
        model = get_nn_model()

        super().__init__(model)

    def get_static_eval(self, board):
        feat_tens = board_to_tensor(board).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred = self.model(feat_tens)
            return pred
