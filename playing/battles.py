from playing.engine import *
import random
import pygame
import chess
from chess import Board

bot1 = select_bot()
bot2 = select_bot()
n_games = int(input("n games >> "))
think_time = int(input("think time (ms) >> "))
bot1.time_alloc = think_time
bot2.time_alloc = think_time


def conduct_game(board, white_b, black_b):
    n_moves = 0

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Basic Chess vs Bot")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 36, bold=True)
    
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            
        if board.outcome() != None:
            break

        if n_moves > 100:
            break

        move = None
        if board.turn:
            move, _ = white_b.get_best_move(board)
        else:
            move, _ = black_b.get_best_move(board)

        board.push(move)

        draw_board(
            screen,
            board,
            last_move=move,
        )
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()

    return board.outcome()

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



def draw_board(screen, board, selected_square=None, legal_targets=None, last_move=None):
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

with open("datasets/equal_game_positions.txt") as f:
    positions = f.read().split("\n")

def main():
    w1, w2 = 0, 0

    for game_i in range(n_games):
        random_pos = random.choice(positions)
        print(f"Game {game_i}: {random_pos}")

        board = Board(random_pos)

        winner = None

        if random.randint(0,1):
            o = conduct_game(board, bot1, bot2)
            if o.winner == chess.WHITE:
                w1 += 1
                winner = bot1

            elif o.winner == chess.BLACK:
                w2 += 1
                winner = bot2
            else:
                w1 += 0.5
                w2 += 0.5

        else:
            o = conduct_game(board, bot2, bot1)

            if o.winner == chess.WHITE:
                w2 += 1
                winner = bot2

            elif o.winner == chess.BLACK:
                w1 += 1
                winner = bot1

            else:
                w1 += 0.5
                w2 += 0.5

        print(f"Game {game_i} [Winner {winner}] [{w1} {w2}]")



if __name__ == "__main__":
    main()
    