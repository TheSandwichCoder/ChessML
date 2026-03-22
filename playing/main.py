from playing.engine import *
import chess
from chess import Board


def cli(bot):
    main_board = Board()

    while True:
        print()
        print(main_board)

        input_str = input(">>")

        if input_str == "show moves":
            for mv in main_board.legal_moves:
                print(mv)

        elif input_str == "move":
            mv_str = input("mv >>")

            found_mv = False
            for mv in main_board.legal_moves:
                if str(mv) == mv_str:
                    main_board.push(mv)
                    found_mv = True
                    break

            if not found_mv:
                print("NOT LEGAL MOVE")                


        elif input_str == "set think time":
            think_time = int(input("think time(ms) >>"))

            bot.time_alloc = think_time

        elif input_str == "fen":
            fen = input("fen >>")

            if fen == "":
                main_board = Board()
            else:
                main_board = Board(fen)

        elif input_str == "static eval":
            eval = bot.get_static_eval(main_board)
            print(f"eval: {eval}")

        elif input_str == "best move":
            mv, eval = bot.get_best_move(main_board)
            print(f"best move: [{mv}] {eval}")

        elif input_str == "show fen":
            print(f"fen: {main_board.fen}")

        elif input_str == "quit":
            return
        
        elif input_str == "perft":
            depth = int(input("depth >>"))
            st = time.perf_counter()
            nds = bot.perft(main_board, depth)
            et = time.perf_counter()

            print(nds, f"{round((et-st) * 1000)}ms")
        
        else:
            print("unrecognized command")
    
if __name__ == "__main__":
    bot = select_bot()

    bot.disable_quiescence()
    cli(bot)

    