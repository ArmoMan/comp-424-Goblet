"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view ,LINES)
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
        
        # Step 1 of the ppt -> Take a win when you have one, block the opponent's immediate
        moves  = get_valid_moves(board, reserves, player)
        for mv in moves:
            b, r = copy_state(board, reserves)
            execute_move(b,r, player, mv)
            w = check_winner(b, player)
            if w == player:
                return mv     
            
        # Clean the lines where there is an obstacle. That way we make our algo faster
        if not self.CLEANED_LINES_INDEX:
            owners, size = top_view(board)
            for index,line in enumerate(LINES[WIN_LENGTH]): 
                for row, column in line:
                    if owners[row, column] == 3:
                        self.CLEANED_LINES_INDEX.append(index)
                    
        alpha_beta = AlphaBetaAlgo(board, reserves, player, opponent, start, self.CLEANED_LINES_INDEX)
        
        return alpha_beta.startAlgo()
        #return random_move(board, reserves, player)



class AlphaBetaAlgo:
    def __init__(self, board, reserves, player, opponent, start, CLEANED_LINES_INDEX):
        self.board = board
        self.reserves = reserves
        self.player = player
        self.opponent = opponent
        self.start = start
        self.CLEANED_LINES_INDEX = CLEANED_LINES_INDEX
    
    
        
    def startAlgo(self):

        # Iterative deepening (step 3 in ppt)
        max_depth = 1
        moves = get_valid_moves(self.board, self.reserves, self.player)
        best_move = moves[0]
        
        
        # run alpha beta
        while True: 
            if (time.perf_counter() - self.start) >= STEP_TIME_LIMIT - STEP_TIME_LIMIT * 0.15: break
            (alpha, beta) = (float('-inf'), float("inf"))
            best_current_move = best_move
            time_finsihed = False
            
            for mv in moves:
            
                # we take a move
                b, r = copy_state(self.board, self.reserves)
                execute_move(b,r, self.player, mv)
                
                # opponent takes a move and simulate
                opponent_points = self.MinValue(b,r,alpha, beta, 1, max_depth  )
                
                # if time limit finsihed, then don't take in count the result
                if (time.perf_counter() - self.start) >= STEP_TIME_LIMIT * 0.85: 
                    time_finsihed = True
                    break
                                
                # pick like the best senario out of the worsts
                if opponent_points > alpha:
                    best_current_move = mv
                    alpha = opponent_points
             
            
            if not time_finsihed:
                best_move = best_current_move
                max_depth = max_depth + 1
            
        return best_move
    
    
    
    def MaxValue(self,board, reserves, alpha, beta, depth, maxium_depth):
        
        if self.cutoff(board, reserves, maxium_depth,depth, self.opponent):
            return self.Evaluation(board, reserves, self.opponent)
                
        for mv in get_valid_moves(board, reserves, self.player):
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board,child_reserves,self.player,mv)
            alpha = max(alpha, self.MinValue(child_board, child_reserves, alpha, beta, depth + 1, maxium_depth))
            if alpha >= beta: return beta
            
        return alpha
    
     
    def MinValue(self,board, reserves, alpha, beta, depth, maxium_depth):
        if self.cutoff(board, reserves, maxium_depth,depth, self.player):
                    return self.Evaluation(board, reserves, self.player)
        
        for mv in get_valid_moves(board, reserves, self.opponent):
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board,child_reserves,self.opponent,mv)
            beta = min(beta, self.MaxValue(child_board, child_reserves, alpha, beta, depth + 1, maxium_depth))
            if alpha >= beta: return alpha
            
        return beta
    
        
    def cutoff(self,board, reserve, maxium_depth, depth, last_player):
        # if on limit or time out, then stop
        if depth >= maxium_depth or (time.perf_counter() - self.start) >= STEP_TIME_LIMIT * 0.85: 
            return True
        
        # if someone won, then return
        winner = check_winner(board, last_player)
        if winner == 1 or winner == 2:
            return True
        return False
               
               
    
    def Evaluation(self, board, reserve, last_player):
            points = 0
            
            # if winner
            winner = check_winner(board, last_player)
            if winner == self.player:
                return 70000
            elif winner == self.opponent:
                return -70000        
                
                
            # Idea: 
            # more there are player pieces in a line, the higher is his chance of winning
            # more there are the opponent's pieces in a line, the lower is our/player chance of winning
            # so count_player - count_opponent for each line
            owners, size = top_view(board)
            for index, line in  enumerate(LINES[WIN_LENGTH]): 
                if index in self.CLEANED_LINES_INDEX:
                    continue
                count_player = 0
                count_opponent = 0
                for row, column in line: 
                    owner = owners[row, column]
                    if owner == self.player: 
                        count_player+=1
                    if owner == self.opponent:
                        count_opponent+=1
                points += (count_player - count_opponent)
                
            return points
        
  
    
                
           
       