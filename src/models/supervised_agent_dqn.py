import os
import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score

from src.game.tron import Tron
from src.models.model import Model


class SupervisedAgentDQN(Model):
    
    @staticmethod
    def _build_supervised_model(input_shape, output_shape):
        """
        Builds and compiles a CNN model for supervised learning.

        Args:
            input_shape: Shape of the input (channels, height, width)
            output_shape: Number of classes (actions)
        
        Returns:
            model: Compiled TensorFlow/Keras model
        """

        # Input layer
        inputs = tf.keras.layers.Input(shape=input_shape)
        
        # CConvolutional layers
        x = tf.keras.layers.Conv2D(8, 3, activation="relu", padding="same",
                        data_format="channels_first")(inputs)
        x = tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same",
                        data_format="channels_first")(x)
        x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same",
                        data_format="channels_first")(x)
        
        # Flatten and dense layers
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        x = tf.keras.layers.Dense(128, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        
        # Output layer (classification)
        outputs = tf.keras.layers.Dense(output_shape, activation="softmax")(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def __init__(self, map_size, nb_players, model_name="supervised_agent_dqn_model"):
        """
        Initialize the SupervisedAgentDQN.

        Args:
            map_size (tuple): Size of the Tron map.
            nb_players (int): Number of players in the game.
            model_name (str): Name of the model.
        """

        # Initialize parent class
        super().__init__(type="supervised_agent_dqn")
        
        self.model_name = model_name
        self.save_path = f"./data/models/{model_name}"
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        game = Tron(map_size, nb_players)
        input_shape = game.encode_board_state().shape
        output_shape = len(Tron.dico_actions)
        self.supervised_model = SupervisedAgentDQN._build_supervised_model(
            input_shape, output_shape)

    def train(
            self,X_train, y_train, 
            validation_ratio=0.2, epochs=30, batch_size=64
    ):
        """
        Train the supervised model using the provided training data.

        Args:
            X_train: Training input data
            y_train: Training labels (one-hot encoded)
        
        Returns:
            tensorflow.keras.Model.history: Training history object
        """

        # Train the supervised model
        print('='*70)
        print(' '*20 + "TRAINING THE SUPERVISED MODEL")
        print('='*70 + '\n')

        start_time = time.time()

        history = self.supervised_model.fit(
            X_train, y_train,
            validation_split=validation_ratio,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )

        print('\n' + '='*70 + '\n')

        training_time_supervised = time.time() - start_time
        print(f"\nTraining time: {training_time_supervised:.2f} seconds")

        print('\n' + '='*70)
        return history

    def predict(self, encoded_state, valid_actions_mask):
        """
        Predict the next best action index.

        Args:
            encoded_state: Current encoded state.
            valid_actions_mask: Valid actions mask.
        
        Returns:
            int: The supervised_model's predicted action index.
        """

        outputs = self.supervised_model.predict(
            np.expand_dims(encoded_state, 0), verbose=0)[0]
        outputs = np.where(valid_actions_mask, outputs, -np.inf)
        return np.argmax(outputs)

    def save(self):
        """
        Save the policy network weights.
        """

        self.supervised_model.save_weights(f"{self.save_path}/{self.model_name}.weights.h5")
    
    def load(self, model_name="dqn_model"):
        """
        Load the policy network weights and update target network.

        Args:
            model_name (str): Name of the model file.
        """
        
        try:
            self.model_name = model_name
            self.supervised_model.load_weights(f"{self.save_path}/{self.model_name}.weights.h5")
        except Exception as e:
            print(f"Error loading model weights: {e}")
    
    def test(self, X_test, y_test):
        """
        Test the supervised model using the provided test data.

        Args:
            X_test: Test input data
            y_test: Test labels (one-hot encoded)
        
        Returns:
            tuple[np.ndarray, np.ndarray, float]: (y_test_labels, y_pred, accuracy)
        """

        print("\n" + "="*70)
        print(" "*15 + "SUPERVISED MODEL PERFORMANCE ON TEST SET")
        print("="*70 + "\n")
        # Predictions on the test set
        y_pred_proba = self.supervised_model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        # Convert y_test from one-hot to categorical labels
        y_test_labels = np.argmax(y_test, axis=1)
        # Computation of accuracy
        accuracy = accuracy_score(y_test_labels, y_pred)
        print(f"\nAccuracy: {accuracy*100:.2f}%")
        print('\n' + '='*70)

        return y_test_labels, y_pred, accuracy
