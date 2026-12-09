import os
import random
import numpy as np
import tensorflow as tf
from collections import deque


class DQN:

    def __init__(self, input_shape, output_shape, model_name="dqn_model"):
        """
        Initialize the DQN agent for Tron game.
        
        Args:
            map_size (tuple): Size of the Tron game map (height, width).
            nb_players (int): Number of players in the game (2-5).
        """
        if not(
            isinstance(input_shape, tuple)
            and len(input_shape) == 3
            and all(isinstance(dim, int) for dim in input_shape)
            and isinstance(output_shape, int)
            and isinstance(model_name, str)
            and len(model_name) > 0
        ):
            raise ValueError("Invalid arguments for DQN initialization.")
        
        # DQN discount factor :
        self.gamma = 0.99

        # Model parameters :
        self.input_shape = input_shape # Shape of the encoded state
        self.output_shape = output_shape  # Number of possible actions
        self.learning_rate = 0.0001
        self.batch_size = 64
        
        # Greedy parameters :
        self.epsilon = 1.0 
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

        # Build policy and target networks :
        self.policy_net = self._build_network()
        self.target_net = self._build_network()
        self.update_target_network()

        # Replay memory :
        self.memory_maxlen = 3000
        self.memory = deque(maxlen=self.memory_maxlen)
        
        # Training statistics :
        self.training_steps = 0

        # Model saving path :
        self.model_name = model_name
        self.save_path = f"./data/models/{model_name}"
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

    def _build_network(self):
        """
        Build the Deep Q-Network with Dueling architecture.

        Returns:
            tf.keras.Model: Compiled DQN model.
        """

        # Model inputs :
        inputs = tf.keras.layers.Input(shape=self.input_shape)
        
        # Model body :
        x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same",
                         data_format="channels_first")(inputs)
        x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same",
                         data_format="channels_first")(x)
        x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same",
                         data_format="channels_first")(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(512, activation="relu")(x)
        
        # Dueling: Value + Advantage - Avantage_mean :
        # Value stream (évalue la qualité de l'état)
        value = tf.keras.layers.Dense(256, activation="relu")(x)
        value = tf.keras.layers.Dense(1, name="value")(value)
        # Advantage stream (évalue l'intérêt relatif de chaque action)
        advantage = tf.keras.layers.Dense(256, activation="relu")(x)
        advantage = tf.keras.layers.Dense(self.output_shape, name="advantage")(advantage)
        
        # Combine Value and Advantage into Q-values (méthode de centrage pour stabilité) :
        advantage_mean = tf.keras.layers.Lambda(
            lambda x: tf.keras.ops.mean(x, axis=1, keepdims=True)
        )(advantage)
        advantage_centered = tf.keras.layers.Subtract()([advantage, advantage_mean])
        q_values = tf.keras.layers.Add(name="q_values")([value, advantage_centered])
        
        # Model compilation :
        model = tf.keras.Model(inputs=inputs, outputs=q_values)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        
        return model
    
    def update_target_network(self):
        """
        Copy the weights from the policy network to the target network.
        """
        
        self.target_net.set_weights(self.policy_net.get_weights())
    
    def select_actions(self, encoded_state, valid_actions_mask):
        """
        Epsilon-greedy action selection.

        Args:
            encoded_state: Current encoded state.
            valid_actions_mask: Valid actions mask.
        
        Returns:
            int: Selected action index.
        """

        if random.random() < self.epsilon:
            valid = np.where(valid_actions_mask)[0]
            return np.random.choice(valid) if len(valid) > 0 else 0
        else:
            q_values = self.policy_net.predict(
                np.expand_dims(encoded_state, 0), verbose=0)[0]
            q_values = np.where(valid_actions_mask, q_values, -np.inf)
            return np.argmax(q_values)

    def remember(self, encoded_state, action_index, reward, next_encoded_state, is_done):
        """
        Store a transition in the replay memory.

        Args:
            encoded_state: Current encoded state.
            action_index: Action taken.
            reward: Reward received.
            next_encoded_state: Next encoded state.
            is_done: If the player has finished.
        """

        self.memory.append((encoded_state, action_index, reward, next_encoded_state, is_done))

    def decay_epsilon(self):
        """
        Decay epsilon after each episode.
        """

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def train(self):
        """
        Train the DQN using experience replay with Double DQN technique.
        
        Returns:
            float: The mean loss for this training step, or None if not enough samples.
        """

        # Check if enough samples are available
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample a batch of transitions
        batch = random.sample(self.memory, self.batch_size)
        encoded_states, actions_index, rewards, next_encoded_states, dones = zip(*batch)
        encoded_states = np.array(encoded_states)
        actions_index = np.array(actions_index)
        rewards = np.array(rewards)
        next_encoded_states = np.array(next_encoded_states)
        dones = np.array(dones).astype(int)
        
        # Predict Q-values for current states
        current_q_values_policy = self.policy_net.predict(encoded_states, verbose=0)
        
        # Compute Q-values for next states using Double DQN
        # Double DQN: use policy_net to select the action, target_net to evaluate it
        if not dones.all():
            next_q_values_policy = self.policy_net.predict(next_encoded_states, verbose=0)
            next_q_values_target = self.target_net.predict(next_encoded_states, verbose=0)
        
        # Build the targets
        targets = current_q_values_policy.copy()
        if not dones.all():
            best_actions = np.argmax(next_q_values_policy, axis=1)
            targets[np.arange(self.batch_size), actions_index
                    ] = rewards + (1 - dones) * self.gamma * next_q_values_target[np.arange(self.batch_size), best_actions]
        else:
            targets[np.arange(self.batch_size), actions_index] = rewards

        # Train the policy network
        history = self.policy_net.fit(
            encoded_states, 
            targets, 
            batch_size=self.batch_size,
            epochs=1, 
            verbose=0
        )
        
        self.training_steps += 1
        
        return history.history['loss'][0]
    
    def save(self):
        """
        Save the policy network weights.
        """

        self.policy_net.save_weights(f"{self.save_path}/{self.model_name}.weights.h5")
    
    def load(self, model_name="dqn_model"):
        """
        Load the policy network weights and update target network.

        Args:
            model_name (str): Name of the model file.
        """

        try:
            self.model_name = model_name
            self.policy_net.load_weights(f"{self.save_path}/{model_name}.weights.h5")
            self.update_target_network()
        except Exception as e:
            print(f"Error loading model weights: {e}")

    def predict(self, encoded_state, valid_actions_mask):
        """
        Predict the next best action index.

        Args:
            encoded_state: Current encoded state.
            valid_actions_mask: Valid actions mask.
        
        Returns:
            int: The target_net's predicted action index.
        """

        q_values = self.target_net.predict(
            np.expand_dims(encoded_state, 0), verbose=0)[0]
        q_values = np.where(valid_actions_mask, q_values, -np.inf)
        return np.argmax(q_values)
