import os
import numpy as np
from sklearn.model_selection import train_test_split

from src.game.tron import Tron
from src.models.negamax_ai import NegamaxAI


class DataGenerator:

    @staticmethod
    def generate(
        map_size, nb_players, nb_games=200, negamax_depth=3, display_frequency=50
    ):
        """
        Generates a supervised training dataset from games played by NegaMax.

        Args:
            map_size: Grid size
            nb_players: Number of players
            nb_games: Number of games to play
            negamax_depth: Depth for NegaMax search
            display_frequency: Frequency of displaying progress
        
        Returns:
            X: Encoded states
            y: Corresponding actions (labels provided by NegaMax)
        """

        print('='*70)
        print(' '*14 + "GENERATING SUPERVISED DATASET WITH NEGAMAX")
        print('='*70 + '\n')
        
        game = Tron(map_size, nb_players)
        X = []  # States
        y = []  # Actions
        
        for game_num in range(nb_games):
            game.initialise()
            X_game = [[] for _ in range(nb_players)]
            Y_game = [[] for _ in range(nb_players)]
            
            while not game.is_over():
                current_player = game.player
                
                if game.is_eliminated(current_player):
                    game.player = game.get_next_player()
                    continue
                
                # Get valid actions
                valid_actions = game.get_valid_actions()
                # Encode state
                encoded_state = game.encode_board_state(perspective_player=current_player)
                # Get optimal action via NegaMax
                negamax = NegamaxAI(game, depth=negamax_depth)
                action = negamax.get_action()
                
                # If NegaMax does not find an action, use a random valid action
                if action is None:
                    action = np.random.choice(valid_actions) if valid_actions else "UP"
                
                # Convert action to one-hot vector
                vectorized_actions = game.vectorize_action(action)
                
                # Record state and action
                X_game[current_player -1].append(encoded_state)
                Y_game[current_player -1].append(vectorized_actions)
                
                # Play the action
                game.play_next_action(action, valid_actions)
            
            winner = game.get_winner()
            if winner is not None and winner > 0:
                X.extend(X_game[winner - 1])
                y.extend(Y_game[winner - 1])

            if (game_num + 1) % display_frequency == 0 or game_num +1 == nb_games:
                print(f"Games played: {game_num + 1}/{nb_games}")
        
        X = np.array(X)
        y = np.array(y)

        print('\n' + '='*70 )
        
        return X, y

    @staticmethod
    def save(X, y, save_path="./data/supervised_tron_negamax_dataset.npz"):
        """
        Saves the dataset to .npy files.

        Args:
            X: Encoded states
            y: Corresponding actions
            filename_prefix: Prefix for the saved files
        """

        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        np.savez_compressed(save_path, X=X, y=y)
        print(f"Dataset saved as {save_path}")
    
    @staticmethod
    def load(load_path="./data/database/supervised_tron_negamax_dataset.npz"):
        """
        Loads the dataset from .npy files.

        Args:
            filename_prefix: Prefix for the saved files
        
        Returns:
            X: Encoded states
            y: Corresponding actions
        """

        data = np.load(load_path)
        X = data['X']
        y = data['y']
        return X, y
    
    @staticmethod
    def split(X_data, y_data, test_ratio=0.2):
        """
        Splits the dataset into training and testing sets.

        Args:
            X_data (np.ndarray): Encoded states
            y_data (np.ndarray): Corresponding actions
            test_ratio (float): Proportion of the dataset to include in the test split
        
        Returns:
            X_train, X_test, y_train, y_test: Split datasets
        """

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_data, y_data, test_size=test_ratio,
                random_state=42, stratify=y_data
            )
        except ValueError:
            print("[ERROR]: Dataset splitting failed due to insufficient samples in some classes.")

        return X_train, X_test, y_train, y_test
