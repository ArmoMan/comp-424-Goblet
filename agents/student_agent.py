"""Student agent: edit ONLY this file."""
from shutil import move

from agents.agent import Agent

from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner, check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        
        # Clean the lines where there is an obstacle. That way we make our algo faster
        self.CLEANED_LINES_INDEX = []

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        
        """
        start = time.perf_counter()
                # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
                # helpers.get_valid_moves / check_winner already respect them; your own
                # move generator and evaluation function must too.
                # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
                # 
        
        score, move = minimax(board, reserves, player, opponent, 2, True)
        return move




    
WIN_SCORE = 1000
LINE_POINTS = [0, 1, 5, 25]   

def evaluate(board, reserves, player, opponent):
    owners, sizes = top_view(board)
    total = 0
    for line in LINES[WIN_LENGTH]:
        mine = 0
        theirs = 0
        blocked = False
        for (r, c) in line:
            if owners[r][c] == player:
                mine += 1
            elif owners[r][c] == opponent:
                theirs += 1
            elif owners[r][c] == 3:
                blocked = True
        if blocked:
            continue
        if theirs == 0:
            total += LINE_POINTS[min(mine, 3)]
        elif mine == 0:
            total -= LINE_POINTS[min(theirs, 3)]
    return total

def after(board, reserves, player, move):
     """Return the position after `player` plays `move`. The original arrays are not changed.
        Takes:   board, reserves - the position before the move.
                 player          - the player who moves, 1 or 2.
                 move            - a legal Move for that player.
        Returns: (board, reserves), new arrays with the move played.
        Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
        """
     b, r = copy_state(board, reserves)
     execute_move(b, r, player, move)       
     return b, r



def minimax(board, reserves, player, opponent, depth, maximizing_player):
    """Minimax algorithm with alpha-beta pruning to find the best move for the current player."""
    if depth == 0:
        score = evaluate(board, reserves, player, opponent)
        return (score if maximizing_player else -score), None

    valid_moves = get_valid_moves(board, reserves, player)
    best_move = None

    if maximizing_player:
        max_eval = float('-inf')
        for move in valid_moves:
            new_board, new_reserves = after(board, reserves, player, move)
            w = check_winner(new_board, player)
            if w == player:
                eval_score = WIN_SCORE + depth         # the opponent wins now
            elif w == opponent:
                eval_score = -WIN_SCORE - depth  
            else:  
                eval_score, _ = minimax(new_board, new_reserves, opponent, player, depth - 1, False)
            if eval_score >= max_eval:
                max_eval = eval_score
                best_move = move
        return max_eval, best_move
    else:
        min_eval = float('inf')
        for move in valid_moves:
            new_board, new_reserves = after(board, reserves, player, move)
            w = check_winner(new_board, player)
            if w == player:
                eval_score = -WIN_SCORE - depth         # the opponent wins now
            elif w == opponent:
                eval_score = WIN_SCORE + depth    
            else:
                eval_score, _ = minimax(new_board, new_reserves, opponent, player, depth - 1, True)
            
            if eval_score <= min_eval:
                min_eval = eval_score
                best_move = move
        return min_eval, best_move
    
   
