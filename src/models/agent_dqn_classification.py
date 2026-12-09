import time
import numpy as np
from sklearn.metrics import accuracy_score

from src.models.agent_dqn import AgentDQN
from src.utils.displayer import time_display


class AgentDQNClassification(AgentDQN):
    """
    DQN adapted for classification rather than reinforcement learning.
    """
    
    def __init__(self, map_size, nb_players, model_name="agent_dqn_classification_model"):
        """
        Initializes the ClassificationDQN upon AgentDQN class.

        Args:
            map_size (tuple): Size of the Tron game map (height, width).
            nb_players (int): Number of players in the game (2-5).
            model_name (str): Name of the model for saving/loading.
        """

        # Initialize parent class
        super().__init__(map_size=map_size, nb_players=nb_players, model_name=model_name)

        # Set exploration parameters for classification
        self.dqn.epsilon = 0.3
        self.dqn.epsilon_decay = 0.99

    def predict_action(self, encoded_state):
        """
        Predict the best action for a given state (greedy, no exploration).
        
        Args:
            encoded_state: Encoded game state.
        
        Returns:
            int: Predicted action index.
        """

        q_values = self.dqn.policy_net.predict(np.expand_dims(encoded_state, 0), verbose=0)[0]
        return np.argmax(q_values)

    def train(
            self, X_train, y_train, X_val, y_val, 
            epochs=50, target_update_frequency=5,
            get_evaluation_metrics=False
        ):
        """
        Train the DQN on a supervised dataset for classification.
        
        Adapts the DQN for supervised learning by treating each example
        as a single-step episode with reward +1 for correct prediction
        and -1 for incorrect prediction.
        
        Args:
            X_train: Training states (encoded boards).
            y_train: Training labels (one-hot actions).
            X_val: Validation states.
            y_val: Validation labels.
            epochs: Number of training epochs.
            target_update_frequency: Frequency for updating the target network.
            get_evaluation_metrics: Whether to compute accuracy metrics.
        
        Returns:
            dict: History of training metrics.
        """
        print('='*70)
        print(' '*16 + "TRAINING THE CLASSIFICATION DQN MODEL")
        print('='*70 + '\n')
        
        trainning_start = time.time()
        
        # History
        if get_evaluation_metrics:
            history = {
                "train_loss": [], 
                "train_acc": [], 
                "val_acc": [], 
                "epsilon": []
            }
        else:
            history = {
                "train_loss": [], 
                "epsilon": []
            }
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Shuffle the data
            indices = np.random.permutation(len(X_train))
            losses = []
            
            # Iterate over batches
            for i in range(0, len(X_train), self.dqn.batch_size):
                
                batch_indices = indices[i:i+self.dqn.batch_size]
                if len(batch_indices) < self.dqn.batch_size:
                    continue
                
                # Create experiences
                for idx in batch_indices:
                    state = X_train[idx]
                    correct_action = np.argmax(y_train[idx])
                    
                    # Epsilon-greedy
                    if np.random.random() < self.dqn.epsilon:
                        action = np.random.randint(0, self.dqn.output_shape)
                    else:
                        action = self.predict_action(state)
                    
                    # Reward
                    reward = 1.0 if action == correct_action else -1.0
                    
                    # Store (no real transition)
                    self.dqn.remember(state, action, reward, np.zeros_like(state), True)
                
                # Train
                loss = self.dqn.train()
                if loss is not None:
                    losses.append(loss)
                else:
                    losses.append(np.nan)
            
            # Epsilon decay
            self.dqn.decay_epsilon()

            # Epoch duration
            epoch_end = time.time()
            epoch_duration = epoch_end - epoch_start
            
            # Update target network
            if (epoch + 1) % target_update_frequency == 0 or epoch +1 == epochs:
                self.dqn.update_target_network()
                self.dqn.save()
            
            # Evaluation
            if get_evaluation_metrics:
                train_pred = np.array([self.predict_action(x) for x in X_train])
                train_acc = np.mean(train_pred == np.argmax(y_train, axis=1))
                val_pred = np.array([self.predict_action(x) for x in X_val])
                val_acc = np.mean(val_pred == np.argmax(y_val, axis=1))
            
            # History
            avg_loss = np.mean(losses) if losses else 0
            history["train_loss"].append(avg_loss)
            history["epsilon"].append(self.dqn.epsilon)
            if get_evaluation_metrics:
                history["train_acc"].append(train_acc)
                history["val_acc"].append(val_acc)
            
            # Training display
            print(
                f"Epoch {time_display(epoch+1, 3, 0)}/{epochs} - " +
                f"Time: {time_display(epoch_duration, 3, 0)}s - " +
                f"Loss: {time_display(avg_loss, 1, 4)} - " +
                f"Train_acc: {time_display(train_acc*100, 3, 0)}% - " if get_evaluation_metrics else "" +
                f"Val_acc: {time_display(val_acc*100, 3, 0)}% - " if get_evaluation_metrics else "" +
                f"Epsilon: {time_display(self.dqn.epsilon, 1, 3)}"
            )
        
        print('\n' + '='*70 + '\n')
        trainning_end = time.time()
        training_time = trainning_end - trainning_start
        print(f"Training completed in {int(training_time//3600)}h {int((training_time%3600)//60)}m {round(training_time%60)}s")
        print(f"Average time per epoch: {round(training_time/epochs, 3)}s")
        print('\n' + '='*70)
        
        return history
    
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
        print(" "*15 + "CLASSIFICATION MODEL PERFORMANCE ON TEST SET")
        print("="*70 + "\n")
        # Predictions on the test set
        y_pred_proba = self.dqn.target_net.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        # Convert y_test from one-hot to categorical labels
        y_test_labels = np.argmax(y_test, axis=1)
        # Computation of accuracy
        accuracy = accuracy_score(y_test_labels, y_pred)
        print(f"\nAccuracy: {accuracy*100:.2f}%")
        print('\n' + '='*70)

        return y_test_labels, y_pred, accuracy
