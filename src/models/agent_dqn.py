import time
import numpy as np

from src.game.tron import Tron
from src.models.model import Model
from src.models.dqn import DQN
from src.utils.displayer import time_display


class AgentDQN(Model):

    def __init__(self, map_size, nb_players, model_name="agent_dqn_model"):
        """
        Initialize the Agent with a DQN model.

        Args:
            map_size (tuple): Size of the Tron game map (height, width).
            nb_players (int): Number of players in the game (2-5).
            model_name (str): Name of the model for saving/loading.
        """
        if not(
            isinstance(map_size, tuple) 
            and len(map_size) == 2
            and isinstance(map_size[0], int)
            and isinstance(map_size[1], int)
            and isinstance(nb_players, int) 
            and 2 <= nb_players <= 5
            and nb_players <= map_size[0] * map_size[1]
            and isinstance(model_name, str)
        ):
            raise ValueError("Invalid arguments for Agent initialization.")

        # Initialize parent class
        super().__init__(type="agent_dqn")
        
        self.game = Tron(map_size, nb_players)
        self.dqn = DQN(
            input_shape=self.game.encode_board_state().shape,
            output_shape=len(Tron.dico_actions), 
            model_name=model_name
        )

        # Model saving path :
        self.model_name = model_name
        self.save_path = self.dqn.save_path
    
    def __str__(self):
        """
        String representation of the DQN agent.
        
        Returns:
            str: Description of the DQN agent.
        """

        return (
              f"Tron Game:\n"
            + f"   - Map size: {self.game.map_size}\n"
            + f"   - Number of players: {self.game.nb_players}\n\n"
            + f"Deep Q Network:\n"
            + f"   - Input shape: {self.dqn.input_shape}\n"
            + f"   - Output shape: {self.dqn.output_shape}\n"
            + f"   - Learning rate: {self.dqn.learning_rate}\n"
            + f"   - Discount factor (gamma): {self.dqn.gamma}\n"
            + f"   - Epsilon: {self.dqn.epsilon}\n"
            + f"   - Epsilon decay: {self.dqn.epsilon_decay}\n"
            + f"   - Epsilon min: {self.dqn.epsilon_min}\n"
            + f"   - Batch size: {self.dqn.batch_size}\n"
            + f"   - Replay memory size: {self.dqn.memory_maxlen}\n"
            + f"   - Model save path: {self.dqn.save_path}\n"
        )
    
    def save(self):
        """
        Save the DQN model weights.
        """

        self.dqn.save()
    
    def load(self, model_name="agent_dqn_model"):
        """
        Load the DQN model weights.

        Args:
            model_name (str): Name of the model to load.
        """

        self.dqn.load(model_name=model_name)

    def compute_reward(self, perspective_player, is_eliminated, game_step):
        """
        Compute the reward for the given player.

        Args:
            perspective_player (int): The player number for whom the reward is computed.
            is_eliminated (bool): Whether the player has been eliminated.
            game_step (int): The current step number in the game.
        
        Returns:
            float: The computed reward.
        """

        survival_reward = 0.1 * game_step / self.game.maximum_player_duration

        if is_eliminated:
            return survival_reward - 10
        
        winner = self.game.get_winner()
        if winner == perspective_player:
            return 10 - survival_reward
        elif winner == 0:
            return survival_reward # Draw
        else:
            voronoi_mask = self.game.compute_voronoi_areas()
            territories = self.game.get_score(voronoi_mask)
            player_territory = territories[perspective_player - 1]
            return player_territory + survival_reward
    
    def train(self, nb_games=1000, display_frequency=10, target_model_update_frequency=100):
        """
        Train the DQN agent by playing multiple games.

        Args:
            nb_games (int): Number of games to play for training.
            display_frequency (int): Frequency (in games) to display training progress.
            target_model_update_frequency (int): Frequency (in games) to update the target network.
        
        Returns:
            dict: Training statistics (average_training_time, game_rewards, losses).
        """

        print('='*70)
        print(' '*24 + "TRAINING THE DQN MODEL")
        print('='*70 + '\n')

        # Start the global training timer
        trainning_start = time.time()

        # Statistics tracking
        episode_time = 0
        games_rewards = []
        losses = []

        for game_num in range(nb_games):
            # Start timer for the episode
            game_start = time.time()

            # Reset the game
            self.game.initialise()
            
            # Track episode data
            game_step = 0
            game_rewards = []
            
            # Play the game until it's over
            while not self.game.is_over():
                game_step += 1
                current_player = self.game.player
                
                # Skip eliminated players
                if self.game.is_eliminated(current_player):
                    self.game.player = self.game.get_next_player()
                    continue
                
                # Encode the state
                encoded_state = self.game.encode_board_state(perspective_player=current_player)
                
                # Get valid actions and select one
                valid_actions = self.game.get_valid_actions()
                valid_actions_mask = self.game.vectorize_valid_actions(valid_actions)
                action_index = self.dqn.select_actions(encoded_state, valid_actions_mask)
                action = self.game.label_actions(action_index)
                
                # Play the action
                elimination_data = self.game.play_next_action(action, valid_actions)
                is_eliminated = (elimination_data is not None)
                
                # Get next state and reward
                next_encoded_state = self.game.encode_board_state(perspective_player=current_player)
                reward = self.compute_reward(current_player, is_eliminated, game_step)
                game_rewards.append(reward)
                
                # Store transition and train
                self.dqn.remember(
                    encoded_state, 
                    action_index, 
                    reward, 
                    next_encoded_state, 
                    is_eliminated or self.game.is_over()
                )
                loss = self.dqn.train()
                if loss is not None:
                    losses.append(loss)
                else:
                    losses.append(np.nan)
            
            # Update statistics
            games_rewards.append(sum(game_rewards))
            
            # Decay epsilon
            self.dqn.decay_epsilon()
            
            # End timer for the episode
            game_end = time.time()
            episode_time += game_end - game_start

            # Update target network
            if (game_num + 1) % target_model_update_frequency == 0 or (game_num + 1) == nb_games:
                self.dqn.update_target_network()
                self.dqn.save()
            
            # Print progress every turn
            if (game_num + 1) % display_frequency == 0 or (game_num + 1) == nb_games:
                episode_time /= display_frequency if (game_num + 1) % display_frequency == 0 else (nb_games % display_frequency)
                avg_reward = np.mean(games_rewards[-display_frequency:])
                avg_loss = np.mean(losses[-display_frequency:])
                print(
                    f"Game {game_num+1}/{nb_games}" +
                    f" - Time Duration {time_display(episode_time, 3, 2)}s" +
                    f" - Avg Reward: {time_display(avg_reward, 3, 2)}" +
                    f" - Avg Loss: {time_display(avg_loss, 1, 4)}" +
                    f" - Epsilon: {time_display(self.dqn.epsilon, 1, 3)}"
                )
                episode_time = 0
        
        print('\n' + '='*70 + '\n')
        training_end = time.time()
        training_time = training_end - trainning_start
        print(f"Training completed in {int(training_time//3600)}h {int((training_time%3600)//60)}m {round(training_time%60)}s")
        print(f"Average time per episode: {round(training_time/nb_games, 3)}s")
        print('\n' + '='*70)

        return {
            "nb_games": nb_games,
            "average_training_time": training_time/nb_games,
            "games_rewards": games_rewards,
            "losses": losses
        }
