import pygame
import chess
from playing.engine import *

# ----------------------------
# Config
# ----------------------------
WIDTH = 640
HEIGHT = 640
BOARD_SIZE = 8
SQ_SIZE = WIDTH // BOARD_SIZE

LIGHT = (240, 217, 181)
DARK = (181, 136, 99)
HIGHLIGHT = (246, 246, 105)
LAST_MOVE = (186, 202, 68)
TEXT_COLOR_WHITE = (245, 245, 245)
TEXT_COLOR_BLACK = (20, 20, 20)

# Replace this with your actual bot class / instance.
# Example:
# from my_bot_file import MyBot
# bot = MyBot()
# bot = NNBot()
bot = select_bot()
bot.disable_time_limit()
# bot.disable_quiescence()

# ----------------------------
# Helpers
# ----------------------------
PIECE_TO_CHAR = {
    "P": "P", "N": "N", "B": "B", "R": "R", "Q": "Q", "K": "K",
    "p": "p", "n": "n", "b": "b", "r": "r", "q": "q", "k": "k",
}


PIECE_TO_IMG = {
    "p": pygame.image.load("playing/assets/black_pawn.png"), 
    "n": pygame.image.load("playing/assets/black_knight.png"), 
    "b": pygame.image.load("playing/assets/black_bishop.png"), 
    "r": pygame.image.load("playing/assets/black_rook.png"), 
    "q": pygame.image.load("playing/assets/black_queen.png"), 
    "k": pygame.image.load("playing/assets/black_king.png"),
    "P": pygame.image.load("playing/assets/white_pawn.png"), 
    "N": pygame.image.load("playing/assets/white_knight.png"), 
    "B": pygame.image.load("playing/assets/white_bishop.png"), 
    "R": pygame.image.load("playing/assets/white_rook.png"), 
    "Q": pygame.image.load("playing/assets/white_queen.png"), 
    "K": pygame.image.load("playing/assets/white_king.png"),
}

piece_images = {pygame.image.load("playing/assets/black_bishop.png")}

def square_to_screen(square: int):
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    x = file * SQ_SIZE
    y = (7 - rank) * SQ_SIZE
    return x, y

def screen_to_square(pos):
    x, y = pos
    file = x // SQ_SIZE
    rank = 7 - (y // SQ_SIZE)
    if 0 <= file < 8 and 0 <= rank < 8:
        return chess.square(file, rank)
    return None

def draw_board(screen, board, font, selected_square=None, legal_targets=None, last_move=None):
    if legal_targets is None:
        legal_targets = []

    for rank in range(8):
        for file in range(8):
            square = chess.square(file, 7 - rank)
            rect = pygame.Rect(file * SQ_SIZE, rank * SQ_SIZE, SQ_SIZE, SQ_SIZE)

            color = LIGHT if (rank + file) % 2 == 0 else DARK
            pygame.draw.rect(screen, color, rect)

            if last_move and square in (last_move.from_square, last_move.to_square):
                pygame.draw.rect(screen, LAST_MOVE, rect)

            if selected_square == square:
                pygame.draw.rect(screen, HIGHLIGHT, rect)

            if square in legal_targets:
                center = rect.center
                pygame.draw.circle(screen, (50, 50, 50), center, 10)

            piece = board.piece_at(square)
            if piece:
                # symbol = PIECE_TO_CHAR[piece.symbol()]
                # text_color = TEXT_COLOR_WHITE if piece.color == chess.WHITE else TEXT_COLOR_BLACK
                # text_surface = font.render(symbol, True, text_color)
                # text_rect = text_surface.get_rect(center=rect.center)
                # screen.blit(text_surface, text_rect)
                img = PIECE_TO_IMG[piece.symbol()]
                img_rect = img.get_rect(center = rect.center)

                screen.blit(img, img_rect)

def try_make_human_move(board, from_sq, to_sq):
    piece = board.piece_at(from_sq)
    if piece is None or piece.color != chess.WHITE:
        return None

    # Handle promotion automatically to queen for simplicity.
    move = chess.Move(from_sq, to_sq)
    if move in board.legal_moves:
        return move

    promo_move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
    if promo_move in board.legal_moves:
        return promo_move

    return None

def get_legal_targets(board, from_sq):
    targets = []
    for move in board.legal_moves:
        if move.from_square == from_sq:
            targets.append(move.to_square)
    return targets

def get_bot_move(board, bot):
    """
    Expects bot.get_best_move() to return either:
      - chess.Move
      - UCI string like 'e7e5'
    """
    best, eval = bot.get_best_move(board)

    if isinstance(best, chess.Move):
        move = best
    elif isinstance(best, str):
        move = chess.Move.from_uci(best)
    else:
        raise TypeError("bot.get_best_move() must return a chess.Move or UCI string")

    if move not in board.legal_moves:
        raise ValueError(f"Bot returned illegal move: {move}")

    return move

# ----------------------------
# Main
# ----------------------------
def main():
    global bot

    if bot is None:
        raise RuntimeError("Set `bot` to your bot instance before running.")

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Basic Chess vs Bot")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 36, bold=True)

    board = chess.Board()
    selected_square = None
    legal_targets = []
    last_move = None
    running = True

    while running:
        # Bot plays black
        if not board.is_game_over() and board.turn == chess.BLACK:
            try:
                bot_move = get_bot_move(board, bot)
                board.push(bot_move)
                last_move = bot_move
            except Exception as e:
                print("Bot move error:", e)
                running = False

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and not board.is_game_over()
                and board.turn == chess.WHITE
            ):
                clicked_square = screen_to_square(event.pos)
                if clicked_square is None:
                    continue

                piece = board.piece_at(clicked_square)

                if selected_square is None:
                    # First click: select a white piece
                    if piece is not None and piece.color == chess.WHITE:
                        selected_square = clicked_square
                        legal_targets = get_legal_targets(board, selected_square)
                else:
                    # Second click: try to move
                    move = try_make_human_move(board, selected_square, clicked_square)

                    if move is not None:
                        board.push(move)
                        last_move = move
                        selected_square = None
                        legal_targets = []
                    else:
                        # Reselect if another white piece was clicked
                        if piece is not None and piece.color == chess.WHITE:
                            selected_square = clicked_square
                            legal_targets = get_legal_targets(board, selected_square)
                        else:
                            selected_square = None
                            legal_targets = []

        draw_board(
            screen,
            board,
            font,
            selected_square=selected_square,
            legal_targets=legal_targets,
            last_move=last_move,
        )

        if board.is_game_over():
            result_font = pygame.font.SysFont("arial", 28, bold=True)
            msg = f"Game over: {board.result()}"
            text = result_font.render(msg, True, (200, 30, 30))
            screen.blit(text, (10, 10))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()