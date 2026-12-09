import random
import numpy as np

from src.utils.colors import Colors
from src.utils.displayer import time_display


class Tron:

    dico_actions = {
            "UP"   : (-1,  0),
            "DOWN" : ( 1,  0),
            "LEFT" : ( 0, -1),
            "RIGHT": ( 0,  1)
        }
    
    def label_actions(self, action_index):
        """
        Get the list of action labels.

        Args:
            action_index (int): Index of the action.

        Returns:
            str: Action label ("UP", "DOWN", "LEFT", "RIGHT").
        """

        return list(Tron.dico_actions.keys())[action_index]

    def __init__(self, map_size=(20, 30), nb_players=2):
        """
        Instantiate the Tron game environment.

        Args:
            map_size (tuple[int, int]): Size of the game map as (rows, columns).
            nb_players (int): Number of players (between 2 and 5).
        """
        if not (
            isinstance(map_size, tuple) 
            and len(map_size) == 2
            and isinstance(map_size[0], int)
            and isinstance(map_size[1], int)
            and isinstance(nb_players, int) 
            and 2 <= nb_players <= 5
            and nb_players <= map_size[0] * map_size[1]
        ):
            raise ValueError("Invalid parameters for Tron game initialization!")
        
        self.map_size = map_size
        self.nb_players = nb_players
        self.players_list = list(range(1, nb_players + 1))
        self.initialise()

        # Maximum duration for a player in the game for reward calculation
        self.maximum_player_duration = (self.map_size[0] * self.map_size[1]) // self.nb_players
    
    def initialise(self):
        """
        Initialise the game state.
        """

        self.state = np.zeros(self.map_size, dtype=np.uint8)
        self.player = self.players_list[0] # Player 1 starts first
        self.info = np.zeros((2* self.nb_players,), dtype=np.int64)
        """
        info[0] & info[1] : position of player 1 and (-1, -1) if eliminated
        info[2] & info[3] : position of player 2 and (-1, -1) if eliminated
        ...
        info[2*nb_players-2] & info[2*nb_players-1] : position of player nb_players and (-1, -1) if eliminated
        """
        for p in self.players_list:
            while True:
                row = random.randint(0, self.map_size[0]-1)
                col = random.randint(0, self.map_size[1]-1)
                position = (row, col)
                if self.state[position] == 0:
                    self.state[position] = p
                    self.info[2*p-2] = position[0]
                    self.info[2*p-1] = position[1]
                    break
    
    def change_configuration(self, state, player, info):
        """
        Change the game configuration.

        Args:
            state (np.ndarray): The game state map.
            player (int): The current player.
            info (np.ndarray): The info array.
        """

        self.state = np.copy(state)
        self.player = player
        self.info = np.copy(info)

    def copy(self):
        """
        Create a copy of the current game instance.

        Returns:
            Tron: A copy of the current game instance.
        """

        tron_copy = Tron(map_size=self.map_size, nb_players=self.nb_players)
        tron_copy.change_configuration(self.state, self.player, self.info)
        return tron_copy

    def get_next_player(self):
        """
        Get the next player in turn.

        Returns:
            int: The next player's number.
        """

        return 1 if self.player == self.players_list[-1] else self.player + 1
    
    def get_previous_player(self):
        """
        Get the previous player in turn.

        Returns:
            int: The previous player's number.
        """

        return self.players_list[-1] if self.player == 1 else self.player - 1
    
    def is_eliminated(self, player=None):
        """
        Check if a player is eliminated.

        Args:
            player (int): The player's number.
        
        Returns:
            bool: True if the player is eliminated, False otherwise.
        """

        if player is None:
            player = self.player
        player_index = player - 1
        return self.info[2*player_index] == -1 and self.info[2*player_index + 1] == -1
    
    def get_valid_actions(self):
        """
        Get the list of valid actions for the current player.

        Returns:
            list[str]: List of valid actions ("UP", "DOWN", "LEFT", "RIGHT").
        """

        valid_actions = []
        player_index = self.player - 1
        player_row = self.info[2*player_index]
        player_col = self.info[2*player_index + 1]

        if player_row == -1 and player_col == -1:
            return valid_actions  # Player is eliminated

        for action, (d_row, d_col) in Tron.dico_actions.items():
            new_row = player_row + d_row
            new_col = player_col + d_col
            if 0 <= new_row < self.map_size[0] and 0 <= new_col < self.map_size[1]:
                if self.state[new_row, new_col] == 0:
                    valid_actions.append(action)
        return valid_actions
    
    def play_next_action(self, action, valid_actions):
        """
        Play the next action for the current player.

        Args:
            action (str): The action to play ("UP", "DOWN", "LEFT", "RIGHT").
        """

        player_index = self.player - 1
        player_row = self.info[2*player_index]
        player_col = self.info[2*player_index + 1]

        if player_row == -1 and player_col == -1:
            # Player is eliminated, skip turn
            self.player = self.get_next_player()
            return None
        elif action in valid_actions:
            d_row, d_col = Tron.dico_actions[action]
            new_row = player_row + d_row
            new_col = player_col + d_col
            self.state[new_row, new_col] = self.player
            self.info[2*player_index] = new_row
            self.info[2*player_index + 1] = new_col
            self.player = self.get_next_player()
            return None
        else: # Invalid move, eliminate player
            state_copy = np.copy(self.state)
            player_copy = self.player
            info_copy = np.copy(self.info)

            self.state = np.where(self.state != self.player, self.state, 0)
            self.info[2*player_index] = -1
            self.info[2*player_index + 1] = -1

            self.player = self.get_next_player()

            return state_copy, player_copy, info_copy
    
    def cancel_last_action(self, last_action, last_state=None, last_player=None, last_info=None):
        """
        Cancel the last action played by the current player except if eliminated.

        Args:
            last_action (str): The last action played ("UP", "DOWN", "LEFT", "RIGHT").
            last_state (np.ndarray): The game state before the last action if eliminated.
            last_player (int): The player who played the last action if eliminated.
            last_info (np.ndarray): The info array before the last action if eliminated.
        """

        self.player = self.get_previous_player()
        player_index = self.player - 1
        player_row = self.info[2*player_index]
        player_col = self.info[2*player_index + 1]

        if player_row == -1 and player_col == -1:
            # Player was eliminated, cannot cancel
            if last_state is None or last_player is None or last_info is None:
                raise ValueError("Last state, player, and info must be provided to restore eliminated player!")
            self.state = last_state
            self.player = last_player
            self.info = last_info
            return

        d_row, d_col = Tron.dico_actions[last_action]
        prev_row = player_row - d_row
        prev_col = player_col - d_col

        self.state[player_row, player_col] = 0
        self.info[2*player_index] = prev_row
        self.info[2*player_index + 1] = prev_col

    def is_over(self):
        """
        Check if the game is over.

        Returns:
            bool: True if the game is over, False otherwise.
        """

        return self.info.reshape(-1, 2).tolist().count([-1, -1]) >= self.nb_players - 1
    
    def get_winner(self):
        """
        Get the winner of the game.

        Returns:
            int: The winning player's number or None if the game is not over yet.
        """

        alive_players = [
            i + 1 for i, (player_row, player_col) in enumerate(self.info.reshape(-1, 2).tolist())
            if not (player_row == -1 and player_col == -1)
        ]
        if self.is_over():
            if len(alive_players) == 1:
                return alive_players[0]
            else:
                raise ValueError("Draw case!")
        else:
            return None  # Game is not over yet
    
    def _compute_voronoi_areas_auxiliary(self, current_level, distance_map, players_mask):
        """
        Auxiliary recursive function to compute Voronoi areas using Breadth-First Search (BFS).

        Args:
            current_level (list[tuple[int, int, int, int]]): List of tuples (row, col, distance, player) for the current BFS level.
            distance_map (np.ndarray(dtype=np.int32)): Map of distances from players.
            players_mask (np.ndarray(dtype=np.float64)): Mask of Voronoi areas for each player.
        """
        
        # Base case :
        if not current_level:
            return
        
        # Explore the next level with BFS :
        next_level = []
        for row, col, dist, player in current_level:
            player_index = player - 1
            new_dist = dist + 1 # Calculate the new distance of Manhattan
            
            # Explore in each valid direction :
            for d_row, d_col in Tron.dico_actions.values():
                new_row = row + d_row
                new_col = col + d_col
                if 0 <= new_row < self.map_size[0] and 0 <= new_col < self.map_size[1]:
                    if self.state[new_row, new_col] == 0:
                        
                        # Color the player_mask and update distance_map if closer :
                        current_dist = distance_map[new_row, new_col]
                        if current_dist == -1:
                            distance_map[new_row, new_col] = new_dist
                            players_mask[player_index, new_row, new_col] = 1
                            next_level.append((new_row, new_col, new_dist, player))
                        elif current_dist == new_dist:
                            players_mask[player_index, new_row, new_col] = 1
        
        # Recursive call for the next level :
        self._compute_voronoi_areas_auxiliary(next_level, distance_map, players_mask)

    def compute_voronoi_areas(self):
        """
        Compute the Voronoi areas for each player.

        Returns:
            np.ndarray: Mask of Voronoi areas for each player.
        """
        
        # Initialize distance_map and players_mask :
        distance_map = np.full(self.map_size, -1, dtype=np.int32)
        players_mask = np.zeros((self.nb_players, self.map_size[0], self.map_size[1]), dtype=np.float64)
        initial_level = []
        for p in self.players_list:
            player_index = p - 1
            player_row = self.info[2 * player_index]
            player_col = self.info[2 * player_index + 1]
            
            if not (player_row == -1 and player_col == -1):
                distance_map[player_row, player_col] = 0
                players_mask[player_index, player_row, player_col] = 1
                initial_level.append((player_row, player_col, 0, p))
        
        # Start the BFS to compute Voronoi areas :
        self._compute_voronoi_areas_auxiliary(initial_level, distance_map, players_mask)

        return players_mask

    def get_score(self, players_mask):
        """
        Get the score for the players based on Voronoi areas.

        Args:
            players_mask (np.ndarray): Mask of Voronoi areas for each player.

        Returns:
            float: The score for the current player (between 0 and 1).
        """

        # Compute areas proportions :
        sum_mask = players_mask.sum(axis=0, keepdims=True)
        sum_mask = np.where(sum_mask == 0, 1, sum_mask)
        weighted_players_mask = players_mask / sum_mask
        areas = np.sum(weighted_players_mask, axis=(1, 2))
        total = np.sum(areas)
        if total > 0: areas = areas / total

        return areas

    def render(self, visualising_territories=False):
        """
        Render the current game state.
        
        Args:
            visualising_territories (bool): if True, visualize Voronoi territories.
        """

        # Define colors :
        players_colors = [
            (0, 255, 255),   # Player 1 - Cyan
            (255, 100, 0),   # Player 2 - Orange
            (255, 255, 0),   # Player 3 - Yellow
            (50, 255, 50),   # Player 4 - Green
            (255, 50, 255)   # Player 5 - Magenta
        ]
        empty_color = (50, 50, 50)  # Dark gray for empty cells
        border_color = (150, 150, 150)  # Light gray for borders
        
        # Compute Voronoi territories if requested
        if visualising_territories:
            voronoi_mask = self.compute_voronoi_areas()
            scores = self.get_score(voronoi_mask)
        else:
            voronoi_mask = None
            scores = None
        
        # Get current positions of alive players
        alive_players = [
            (i+1, player_row, player_col)
            for i, (player_row, player_col) in enumerate(self.info.reshape(-1, 2).tolist()) 
            if not (player_row == -1 and player_col == -1)
        ]
        
        # Print the game title
        print('=' * (self.map_size[1]*2 + 2))
        print(' ' * ((self.map_size[1]*2 - 7)//2) + "TRON GAME")
        print('=' * (self.map_size[1]*2 + 2))

        # Display the top border
        Colors.print_with_rgb("╔", border_color, end='')
        for col in range(self.map_size[1]*2):
            Colors.print_with_rgb("═", border_color, end='')
        Colors.print_with_rgb("╗", border_color)
        
        # Display each row of the grid
        for row in range(self.map_size[0]):
            Colors.print_with_rgb("║", border_color, end='')
            
            for col in range(self.map_size[1]):
                cell_value = self.state[row, col]
                
                if cell_value <= 0: # Empty cell
                    # Territory visualization mode :
                    if visualising_territories and voronoi_mask is not None:
                        # Find which player(s) can claim this cell
                        claiming_players_index = [
                            player_index
                            for player_index, cell_mask in enumerate(voronoi_mask[:, row, col])
                            if cell_mask > 0
                        ]
                        if len(claiming_players_index) == 1:
                            # Display with the color of the claiming player
                            p_color = players_colors[claiming_players_index[0]]
                            # Utiliser un caractère semi-plein pour le territoire
                            Colors.print_with_rgb("░░", p_color, end='')
                        elif len(claiming_players_index) > 1:
                            # Multiple players claim this cell, use multi-player color
                            palette = [players_colors[p] for p in claiming_players_index]
                            mixed_color = Colors.mix_colors(palette)
                            Colors.print_with_rgb("▒▒", mixed_color, end='')
                        else:
                            # Empty cell (no territory)
                            Colors.print_with_rgb("╶╴", empty_color, end='')
                    # Normal mode: display empty cell
                    else:
                        Colors.print_with_rgb("╶╴", empty_color, end='')
                
                elif cell_value > 0: # Cell occupied by a player
                    p = cell_value
                    p_color = players_colors[p-1]

                    if (p, row, col) in alive_players:
                        # Display the bike with θ
                        motorcycle = "⋐⋑"
                        Colors.print_with_rgb(motorcycle, p_color, with_bolt=True, end='')
                    else:
                        # Display the trail with a full block
                        Colors.print_with_rgb("██", p_color, end='')
            
            Colors.print_with_rgb("║", border_color)
        
        # Display the bottom border
        Colors.print_with_rgb("╚", border_color, end='')
        for col in range(self.map_size[1]*2):
            Colors.print_with_rgb("═", border_color, end='')
        Colors.print_with_rgb("╝", border_color)

        # Display the players legend
        print('=' * (self.map_size[1]*2 + 2))
        for player in self.players_list:
            player_index = player - 1
            player_row = self.info[2 * player_index]
            player_col = self.info[2 * player_index + 1]
            player_color = players_colors[player_index]
            Colors.print_with_rgb(f"\tPlayer 0{player}", player_color, end=' ')
            if player_row == -1 and player_col == -1:
                print("- [ELIMINATED]")
            else:
                if player == self.player:
                    if visualising_territories and scores is not None:
                        score = scores[player_index]*100
                        printable_score = time_display(score, width=2, precision=3)
                        print(f"- Score {printable_score}/100 - [CURRENT_TOUR]")
                    else:
                        print("- [CURRENT_TOUR]")
                else:
                    if visualising_territories and scores is not None:
                        score = scores[player_index]*100
                        printable_score = time_display(score, width=2, precision=3)
                        print(f"- Score {printable_score}/100")
                    else:
                        print()
        print('=' * (self.map_size[1]*2 + 2))

    def encode_board_state(self, perspective_player=None):
        """
        Encode the game state for neural network input.
    
        Structure (nb_players + 2 channels):
            - Channel 0: Player perspective's trail
            - Channel 1: Players' currents positions
            - Channel 2: Empty cells
            - Channel 3-N: Other players' trails
        
        Returns:
            np.ndarray(dtype=np.uint8): Encoded game state.
        """

        # Default to current player if not specified :
        if perspective_player is None:
            perspective_player = self.player

        # Get alive and dead players' positions :
        traited_info = self.info.reshape(-1, 2).tolist()
        alive_players = [
            (i+1, player_row, player_col)
            for i, (player_row, player_col) in enumerate(traited_info) 
            if not (player_row == -1 and player_col == -1)
        ]
        dead_players = [
            (i+1) for i, (player_row, player_col) in enumerate(traited_info)
            if (player_row == -1 and player_col == -1)
        ]

        # Initialize the encoded state :
        nb_channels = self.nb_players + 2
        encoded_state = np.zeros((nb_channels, self.map_size[0], self.map_size[1]), dtype=np.uint8)
        
        # Encode empty cells :
        encoded_state[2] = ((self.state == 0) | np.isin(self.state, dead_players)).astype(np.uint8) 

        index = 3
        for player, player_row, player_col in alive_players:
            # Encode players' positions :
            encoded_state[1, player_row, player_col] = 1
            # Encode the current player's position :
            if player == perspective_player:
                encoded_state[0] = (self.state == perspective_player).astype(np.uint8)
            # Encode other players' positions :
            else:
                encoded_state[index] = (self.state == player).astype(np.uint8)
                index += 1
        
        return encoded_state

    def vectorize_valid_actions(self, valid_actions):
        """
        Vectorize the list of valid actions.

        Args:
            valid_actions (list[str]): List of valid actions.

        Returns:
            np.ndarray(dtype=np.uint8): Vectorized valid actions.
        """

        vectorized_action = np.zeros((len(Tron.dico_actions),), dtype=np.uint8)
        for i, action in enumerate(Tron.dico_actions.keys()):
            if action in valid_actions:
                vectorized_action[i] = 1
        return vectorized_action
    
    def vectorize_action(self, action):
        """
        Vectorize a single action.

        Args:
            action (str): The action to vectorize.

        Returns:
            np.ndarray(dtype=np.uint8): Vectorized action.
        """

        vectorized_action = np.zeros((len(Tron.dico_actions),), dtype=np.uint8)
        if action in Tron.dico_actions:
            index = list(Tron.dico_actions.keys()).index(action)
            vectorized_action[index] = 1
        return vectorized_action
