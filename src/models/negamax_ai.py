from src.models.model import Model



class NegamaxAI(Model):
    """
    AI using the Negamax algorithm with alpha-beta pruning.
    """

    def __init__(self, game, depth=3):
        """
        Initialize the AI with the game state and search depth.

        Args:
            game (Tron): The current game state.
            depth (int): The search depth for the Negamax algorithm.
        """

        # Initialize parent class
        super().__init__(type="negamax")

        self.game = game.copy()
        self.depth = depth
    
    def _evaluate(self, player):
        """
        Evaluate the position for a player.
        
        Args:
            player (int): The player number to evaluate for.
        """
        
        if self.game.is_eliminated(player):
            return -1000
        
        # Use Voronoi scores from Tron
        voronoi_mask = self.game.compute_voronoi_areas()
        scores = self.game.get_score(voronoi_mask)
        return scores[player - 1] * 100
    
    def _negamax_auxiliary(self, depth, alpha, beta, player):
        """
        Negamax with alpha-beta pruning.
        
        Args:
            depth (int): Current depth in the search tree.
            alpha (float): Alpha value for pruning.
            beta (float): Beta value for pruning.
            player (int): The current player number.
        """
        
        # Terminal state or max depth reached
        if depth == 0 or self.game.is_over():
            return self._evaluate(player), None
        
        # Player eliminated
        if self.game.is_eliminated(player):
            return self._negamax_auxiliary(depth, alpha, beta, self.game.get_next_player())
        
        # Possible actions
        valid_actions = self.game.get_valid_actions()
        if not valid_actions:
            return -1000, None
        
        best_score = float('-inf')
        best_action = valid_actions[0]
        
        # Explore each action
        for action in valid_actions:
            elimination = self.game.play_next_action(action, valid_actions)
            score, _ = self._negamax_auxiliary(depth - 1, -beta, -alpha, self.game.player)
            score = -score
            
            # Restore
            if elimination:
                self.game.cancel_last_action(action, *elimination)
            else:
                self.game.cancel_last_action(action)
            
            if score > best_score:
                best_score = score
                best_action = action
            
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        
        return best_score, best_action
    
    def get_action(self):
        """
        Return the best action.

        Returns:
            action (str): The selected action.
        """

        valid_actions = self.game.get_valid_actions()
        if not valid_actions:
            return None
        if len(valid_actions) == 1:
            return valid_actions[0]
        
        _, action = self._negamax_auxiliary(
            self.depth, float('-inf'), float('+inf'), self.game.player)
        return action
