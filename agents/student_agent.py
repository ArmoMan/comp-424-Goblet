"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view ,LINES, state_key)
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
        
        # My cache to keep the evaluation scores 
        self.score_cache = {} 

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
        
        # Shortcut -> Take a win when you have one, block the opponent's immediate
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
                        
        # To not go over the limit of 500 mb, we clean the cache
        if len(self.score_cache) > 1206256:
            self.score_cache.clear()
            
        alpha_beta = AlphaBetaAlgo(board, reserves, player, opponent, start, self.CLEANED_LINES_INDEX, self.score_cache)
        move = alpha_beta.startAlgo()
        
        return move
        #return random_move(board, reserves, player)


class SafeTimeReached(Exception): 
    pass
        
class AlphaBetaAlgo:
    def __init__(self, board, reserves, player, opponent, start, CLEANED_LINES_INDEX, score_cache):
        self.board = board
        self.reserves = reserves
        self.player = player
        self.opponent = opponent
        self.start = start
        self.CLEANED_LINES_INDEX = CLEANED_LINES_INDEX
        self.score_cache = score_cache
        self.best_positions = self.calculate_best_winning_lines_matrix()
    
    def startAlgo(self):

        # Iterative deepening (step 3 in ppt)
        max_depth = 1
        moves = get_valid_moves(self.board, self.reserves, self.player)
        moves = self.sort_moves(moves, self.player, self.opponent, self.board)
        best_move = moves[0]
        best_index = 0
        
        # run alpha beta
        while True: 
            if (time.perf_counter() - self.start) >= STEP_TIME_LIMIT - STEP_TIME_LIMIT * 0.15: break
            (alpha, beta) = (float('-inf'), float("inf"))
            best_current_move = best_move
            best_current_index = 0
            time_finsihed = False
            
            try:
                for index, mv in enumerate(moves):
                    
                    # we take a move
                    b, r = copy_state(self.board, self.reserves)
                    execute_move(b,r, self.player, mv)
                    
                    # opponent takes a move and simulate
                    opponent_points = self.MinValue(b,r,alpha, beta, 1, max_depth  )
                                    
                    # pick like the best senario out of the worsts
                    if opponent_points > alpha:
                        best_current_move = mv
                        best_current_index = index
                        alpha = opponent_points
            except SafeTimeReached:
                # if the time finished before this iteration (max_depth) searched all the moves, then don't take its result
                time_finsihed = True
            
            if not time_finsihed:
                best_move = best_current_move
                best_index = best_current_index
                max_depth = max_depth + 1
                if alpha >= 70000:
                    break
                # Reorder the moves and put the best one first
                # So that in the next iteration the coming moves might get pruned earlier
                best = moves.pop(best_index)
                moves.insert(0, best)

            
        return best_move
    
    
    
    def MaxValue(self,board, reserves, alpha, beta, depth, maxium_depth):
        
        if self.cutoff(board, reserves, maxium_depth,depth, self.opponent):
            return self.Evaluation(board, reserves, self.opponent)
                
        valid_moves = get_valid_moves(board, reserves, self.player)
        
        for mv in self.sort_moves(valid_moves, self.player, self.opponent, board):
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board,child_reserves,self.player,mv)
            alpha = max(alpha, self.MinValue(child_board, child_reserves, alpha, beta, depth + 1, maxium_depth))
            if alpha >= beta: return beta
            
        return alpha
    
     
    def MinValue(self,board, reserves, alpha, beta, depth, maxium_depth):
        if self.cutoff(board, reserves, maxium_depth,depth, self.player):
                    return self.Evaluation(board, reserves, self.player)
                
        valid_moves = get_valid_moves(board, reserves, self.opponent)
    
        for mv in self.sort_moves(valid_moves, self.opponent, self.player, board):
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board,child_reserves,self.opponent,mv)
            beta = min(beta, self.MaxValue(child_board, child_reserves, alpha, beta, depth + 1, maxium_depth))
            if alpha >= beta: return alpha
            
        return beta
    
        
    def cutoff(self,board, reserve, maxium_depth, depth, last_player):
        # if time out, stop the whole search right away
        if (time.perf_counter() - self.start) >= STEP_TIME_LIMIT * 0.85: 
            raise SafeTimeReached()
        
        # if on limit, then stop
        if depth >= maxium_depth:
            return True
        
        # if someone won, then return
        winner = check_winner(board, last_player)
        if winner == 1 or winner == 2:
            return True
        return False
               
               
    
    def Evaluation(self, board, reserve, last_player):
        
        # If already calculated for current board then return:
        current_player = 3 - last_player # same as "next_player" just after the block of code. Just don't want to modify my teamate's logic
        current_state_key = state_key(board, reserve, current_player) 
        if current_state_key in self.score_cache:
            return self.score_cache[current_state_key]
        
        winner = check_winner(board, last_player)
        if winner == self.player:
            self.score_cache[current_state_key] = 70000
            return 70000
        if winner == self.opponent:
            self.score_cache[current_state_key] = -70000
            return -70000
        

        owners_array, sizes_array = top_view(board)
        owners = owners_array.tolist()
        sizes = sizes_array.tolist()
        player = self.player
        opponent = self.opponent
        next_player = 3 - last_player

        # Available movable pieces by owner and size, including reserve pieces.
        # A board piece currently in the target line cannot be moved to complete
        # that same line without first vacating another square of the line.
        available = [[0, 0, 0] for _ in range(3)]
        for p in (player, opponent):
            for size in (SMALL, MEDIUM, LARGE):
                available[p][size] = int(reserve[p, size])
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                p = owners[r][c]
                if p == player or p == opponent:
                    available[p][sizes[r][c]] += 1

        def can_fill(p, target_size, line):
            """Can p reach target via placement or piece outside this line?"""
            for size in range(target_size + 1, NUM_SIZES):
                if reserve[p, size] > 0:
                    return True
                # Subtract pieces already occupying the line.
                n_outside = available[p][size] - int(reserve[p, size])
                for r, c in line:
                    if owners[r][c] == p and sizes[r][c] == size:
                        n_outside -= 1
                if n_outside > 0:
                    return True
            return False

        # One and two pieces earn modest value. 3 in a row is a real threat.
        line_weights = (0.0, 2.0, 14.0, 85.0, 0.0)
        score = 0.0
        threats = [0, 0, 0]
        
        # Hayk updates:  ####
        # Positions where we or the opponent can win in 1 move.
        # I use a set because we go over all the lines and two lines can be completed by the same position.
        # A set keeps only unique positions.
        my_win_positions = set()
        opponent_win_positions = set()
        ##### end update ####
        
        for index, line in enumerate(LINES[WIN_LENGTH]):
            if index in self.CLEANED_LINES_INDEX:
                continue

            mine = 0
            theirs = 0
            my_strength = 0.0
            enemy_strength = 0.0
            empty = []
            my_cells = []
            enemy_cells = []
            for r, c in line:
                p = owners[r][c]
                if p == player:
                    mine += 1
                    my_strength += (0.0, 0.7, 2.0)[sizes[r][c]]
                    my_cells.append((r,c))
                elif p == opponent:
                    theirs += 1
                    enemy_strength += (0.0, 0.7, 2.0)[sizes[r][c]]
                    enemy_cells.append((r,c))
                else:
                    empty.append((r,c))

            if theirs == 0:
                score += line_weights[mine] + my_strength
            if mine == 0:
                score -= 1.08 * (line_weights[theirs] + enemy_strength)

            # A 3-piece line is an immediate winning threat only if its final
            # square is legally reachable in one move.
            if mine == WIN_LENGTH - 1:
                if empty and can_fill(player, -1, line):
                    threats[player] += 1
                    my_win_positions.add(empty[0])
                elif len(enemy_cells) == 1:
                    r, c = enemy_cells[0]
                    if can_fill(player, sizes[r][c], line):
                        threats[player] += 1
                        score += 45.0
                        my_win_positions.add((r, c))
            if theirs == WIN_LENGTH - 1:
                if empty and can_fill(opponent, -1, line):
                    threats[opponent] += 1
                    opponent_win_positions.add(empty[0])
                elif len(my_cells) == 1:
                    r, c = my_cells[0]
                    if can_fill(opponent, sizes[r][c], line):
                        threats[opponent] += 1
                        score -= 48.0
                        opponent_win_positions.add((r, c))

            # Contested lines with 2 pieces and 1 coverable blocker still
            # have some potential; do not value completely blocked lines.
            if mine == 2 and theirs == 1:
                r, c = enemy_cells[0]
                if can_fill(player, sizes[r][c], line):
                    score += 7.0
            elif theirs == 2 and mine == 1:
                r, c = my_cells[0]
                if can_fill(opponent, sizes[r][c], line):
                    score -= 7.5

        # The most dangerous positions are those where the player who moves
        # NEXT has a legal one-move winning line. This is more important than
        # accumulating pieces, but less important than a finished game.
        if threats[player]:
            score += threats[player] * (520.0 if next_player == player else 95.0)
        if threats[opponent]:
            score -= threats[opponent] * (620.0 if next_player == opponent else 105.0)

        # Secure large pieces exert lasting control; a medium piece is useful
        # but may be covered. Prefer positional value over simply hoarding.
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                p = owners[r][c]
                if p == player:
                    score += (0.3, 0.7, 1.5)[sizes[r][c]]
                elif p == opponent:
                    score -= (0.3, 0.7, 1.5)[sizes[r][c]]

        # Small flexibility bonus for pieces still in reserve.
        # Get a bonus for having more pieces in reserve than the opponent.
        # Small pieces are less important than medium, which are less important than large.
        for size in range(NUM_SIZES):
            importance_level = (0.2, 0.5, 0.8)[size]
            score += importance_level * (int(reserve[player, size]) - int(reserve[opponent, size]))
            

        # Hayk: update -> If the player who moves next has a position where he can win in 1 move,
        # he just wins on his move, so the rest doesn't matter
        if next_player == player and len(my_win_positions) >= 1:
            score += 5000
        elif next_player == opponent and len(opponent_win_positions) >= 1:
            score -= 5000
        # Else, look at the board for how many different positions we can fill to win next. If there
        # are 2 or more, it means that even if the opponent blocks one of them in the next move, we can still win with the other one after.
        # Same for the opponent: if the opponent puts us in a bad position where whatever position we block and
        # he can still win next, then it's also bad
        else:
            if len(my_win_positions) >= 2:
                score += 1000
            if len(opponent_win_positions) >= 2:
                score -= 1000
            
        
        # Save the score. This makes the algo faster, so it can go deeper.
        self.score_cache[current_state_key] = score
        
        return score
    
    
    
    def sort_moves(self, moves, player_playing, opponent_player, current_board):
        """
        Takes a list of moves, looks at the board to see if our move has a potential to win or block the opponent.
        
        Note: It returns a list of moves sorted from best to worst.
        """
        
        owners, sizes = top_view(current_board)
        squares_with_next_win = {}
        square_with_lose_risk = set()
        
        # Those are to save the lines where a player has 2 pieces and the other player has 0
        player_2lines = {}
        opponent_2lines ={}
        
        for index, line in enumerate(LINES[WIN_LENGTH]):
            # skip lines that have an obstacle
            if index in self.CLEANED_LINES_INDEX:
                continue
        
            
            # Count how many squares of each player is in the line
            nmb_square_player = 0
            nmb_square_opponent = 0
            
            for row, col in line:
                square_owner = owners[row, col]
                if square_owner == player_playing:
                    nmb_square_player += 1
                elif square_owner == opponent_player:
                    nmb_square_opponent += 1
                
            # If we can win this line, then add the square for later checkup
            if nmb_square_player == WIN_LENGTH - 1:
                # add the empty square or the square with an enemy piece, so that we can potentially fill it
                for row, col in line:
                    if owners[row, col] != player_playing:
                        if (row, col) not in squares_with_next_win:
                            squares_with_next_win[(row, col)] = []
                        squares_with_next_win[(row, col)].append(line)
                        
            #  If we can block the opponent's winning line, then add the square for later checkup
            if nmb_square_opponent == WIN_LENGTH - 1:
                #  add all the squares of the line. Note: Covering any of them, blocks the risk
                # (fill missing square or cover one of their pieces or our own small piece )
                for row, col in line:
                    square_with_lose_risk.add((row, col))
                    
            
            # Save the empty positions of the lines where the player (or the opponent) has 2 pieces
            # and the other one has 0. We have the chance of making that line a 3 piece line.
            if nmb_square_player == 2 and nmb_square_opponent == 0:
                for row, col in line:
                    if owners[row, col] != player_playing:
                        if (row, col) not in player_2lines:
                            player_2lines[(row, col)] = []
                        player_2lines[(row, col)].append(line)
                
            if nmb_square_opponent == 2 and nmb_square_player == 0:
                for row, col in line:
                    if owners[row, col] != opponent_player:
                        if (row, col) in opponent_2lines:
                            opponent_2lines[(row, col)] += 1
                        else:
                            opponent_2lines[(row, col)] = 1
        
        
        def check_single_move_score(mv):
            score = 0
            
            if mv.dest in squares_with_next_win:
                for line in squares_with_next_win[mv.dest]:
                    if mv.src is None or mv.src not in line:
                        score += 10000
                        break
            
            if mv.dest in square_with_lose_risk:
                additional_power = (1, 10, 20)[mv.size]
                score += 100 * additional_power
                
            # Also give more points to moves going to squares that are part of more lines we can still win (lines without the obstacle)
            row, col = mv.dest
            score += 5 * self.best_positions[row][col]
            
            # Get how many of the current player's and the opponent's 2 piece lines go through this square (0 if none does)
            player_couple_amplifier = 0
            if mv.dest in player_2lines:
                for line in player_2lines[mv.dest]:
                    if mv.src is None or mv.src not in line:
                        player_couple_amplifier += 1
            
            if mv.dest in opponent_2lines:
                opponent_couple_amplifier = opponent_2lines[mv.dest]
            else:
                opponent_couple_amplifier = 0
                
                
            # If this move makes 2 or more lines get 3 pieces, we have 2 ways to win at the same time.
            # So next move if the opponent blocks 1 spot, we take the other one and win.
            if player_couple_amplifier >= 2:
                score += 55
            
            # Same idea, but this time we check if we can stop the opponent from making such a move.
            # We give less points, because making such a move ourselves is better
            if opponent_couple_amplifier >= 2: 
                score += 40
            
            
            return score
                
        return sorted(moves, key=check_single_move_score, reverse=True)
    
    def calculate_best_winning_lines_matrix(self):
        # positions that offer more chances of winning, so more opportunities to fill more lines. So val = number of lines that go through it
        best_positions = [[3, 2, 2, 3], [2, 3, 3, 2], [2, 3, 3, 2], [3, 2, 2, 3]]
        
        # bring down the score of positions that are on a line with an obstacle
        for index in self.CLEANED_LINES_INDEX:
                for row, col in LINES[WIN_LENGTH][index]:
                    best_positions[row][col] -= 1
                    
        return best_positions