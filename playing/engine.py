import random
from helpers.chess_helpers import *
from helpers.general_helpers import *
from ml.architectures import *
import time


def board_to_tensor(board, type="nn"):
    bbs = get_bitboards(board)

    castling_number = get_castling_number(board)
    en_passant_square = get_enpassant_square(board)

    board_info = castling_number << 4 | en_passant_square

    color = board.turn

    bb_tensor = bitboards_to_tensor(bbs)
    extra_tensor = torch.cat([extra_info_to_tensor(board_info), color_to_tensor(color)], dim=0)

    if type == "nn":
        features = torch.cat([bb_tensor.flatten(), extra_tensor], dim=0)

        return features
    elif type == "cnn":
        return bb_tensor.reshape((16, 8, 8)), extra_tensor

    elif type == "transformer":
        return tokenize_tensor(bb_tensor, extra_tensor)

    else:
        print("INVALID TENSOR TYPE")
        return None


class Bot:
    def __init__(self, model):
        self.model = model
        self.time_alloc = 1000 # in ms
        self.nodes_visited = 0
        self.timer = None
        self.do_quiescence = True

    def __str__(self):
        return "DEFAULT"

    def disable_quiescence(self):
        self.do_quiescence = False

    def disable_time_limit(self):
        self.time_alloc = 10000000
        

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

            ms_since = (time.perf_counter() - self.timer) * 1000
            search_completed = ms_since <= self.time_alloc

            # cannot trust uncompleted search
            if search_completed:
                print(f"depth {depth}: [{mv}] {self.get_unrel_eval(board, board_eval)}")
                best_eval = board_eval
                best_mv = mv

            else:
                # already have previous best
                if best_mv != None:
                    break
                
                if mv != None:
                    best_mv = mv
                    break
                
                best_mv = random.choice(list(board.legal_moves))

            break

        print(f"{self.nodes_visited} nodes searched")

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

    def quiescence(self, board, depth, a, b):
        self.nodes_visited += 1

        if board.is_checkmate():
            return -10000, None

        stand_pat = self.get_rel_static_eval(board)

        if stand_pat >= b:
            return b, None
        

        if a < stand_pat:
            a = stand_pat

        max_val = stand_pat
        best_mv = None

        if depth == 0 or not self.do_quiescence:
            return stand_pat, None

        for mv in board.generate_legal_captures():
            if self.nodes_visited % 10 == 0:
                ms_since = (time.perf_counter() - self.timer) * 1000

                if ms_since > self.time_alloc:
                    return -max_val, None

            # make move
            board.push(mv)

            value, _ = self.quiescence(board, depth - 1, -b, -a)
            value = -value

            if value > max_val:
                max_val = value
                best_mv = mv

            a = max(a, value)

            # unmake move
            board.pop()

            if a > b:
                break

        return max_val, best_mv

    def negamax(self, board, depth, a, b):
        self.nodes_visited += 1

        outcome = board.outcome()

        if outcome:
            if outcome.winner == chess.WHITE:
                return self.get_unrel_eval(board, 10000 + depth), None
            elif outcome.winner == chess.BLACK:
                return self.get_unrel_eval(board, -10000 - depth), None
            else:
                return -1, None

            


        if depth == 0:
            return self.quiescence(board, 20, a, b)

        
        max_val = -100000
        best_mv = None

        for mv in board.legal_moves:

            # make move
            board.push(mv)

            value, _ = self.negamax(board, depth - 1, -b, -a)
            value = -value
            board.pop()

            if self.nodes_visited % 10 == 0:
                ms_since = (time.perf_counter() - self.timer) * 1000

                if ms_since > self.time_alloc:
                    best_mv = None
                    break

            if value > max_val:
                max_val = value
                best_mv = mv

            a = max(a, value)

            # unmake move

            if a > b:
                break

        return max_val, best_mv
    
device = torch.device("cuda")
    
class DummyBot(Bot):
    def __init__(self):
        super().__init__(None)

    
    def __str__(self):
        return "DUMMY"

    # base eval function
    def get_static_eval(self, board):
        return get_material_eval(board)
        

class NNBot(Bot):
    def __init__(self):
        device = torch.device("cuda")
        model = get_nn_model().to(device)

        super().__init__(model)

    
    def __str__(self):
        return "NN"

    def get_static_eval(self, board):
        feat_tens = board_to_tensor(board).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = self.model(feat_tens)
            return pred

class CNNBot(Bot):
    def __init__(self):
        device = torch.device("cuda")
        model = get_cnn_model().to(device)

        super().__init__(model)

    
    def __str__(self):
        return "CNN"

    def get_static_eval(self, board):  
        conv_tensor, sub_tensor = board_to_tensor(board, type="cnn")

        conv_tensor = conv_tensor.unsqueeze(0).to(device)
        sub_tensor = sub_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = self.model(conv_tensor, sub_tensor).squeeze(1)

            return pred

class TransformerBot(Bot):
    def __init__(self):
        model = get_transformer_model().to(device)
        super().__init__(model)

    
    def __str__(self):
        return "TRANSFORMER"

    def get_static_eval(self, board):  
        tokens = board_to_tensor(board, type="transformer")

        tokens = tokens.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = self.model(tokens).squeeze(1)

            return pred

   
def select_bot():
    bot_type = input("bot type (dummy, nn, cnn, transformer) >> ")

    bot = None
    if bot_type == "dummy":
        bot = DummyBot()
    elif bot_type == "nn":
        bot = NNBot()
    elif bot_type == "cnn":
        bot = CNNBot()
    elif bot_type == "transformer":
        bot = TransformerBot()
    else:
        print("INVALID BOT TYPE")

    return bot