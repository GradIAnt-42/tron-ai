from src.game.tron import Tron
from src.models.model import Model
from src.models.negamax_ai import NegamaxAI
from src.models.agent_dqn import AgentDQN
from src.models.data_generator import DataGenerator
from src.models.agent_dqn_classification import AgentDQNClassification
from src.models.supervised_agent_dqn import SupervisedAgentDQN
from src.analyses.graphics import (
    analyse_agent_dqn_training,
    analyse_agent_dqn_classification_training,
    analyse_supervised_agent_dqn_training,
    analyse_neural_network_tests
)



def run_dqn_agent(
        map_size = (20, 30),
        nb_players = 2,
        model_name="agent_dqn_model",
        nb_games = 1000,
        display_frequency = 10,
        target_model_update_frequency = 100
    
):
    """
    Initialize, train, analyze, and save a DQN agent.

    Args:
        map_size (tuple): Size of the Tron map.
        nb_players (int): Number of players in the game.
        nb_games (int): Number of games to train the agent.
        display_frequency (int): Frequency of displaying training progress.
        target_model_update_frequency (int): Frequency of updating the target model.
        model_name (str): Name of the model to save.
    
    Returns:
        dict: Training statistics (average_training_time, game_rewards, losses).
    """

    # Initialize the DQN agent
    agent = AgentDQN(map_size=map_size, nb_players=nb_players, model_name=model_name)
    
    # Train the agent
    training_stats = agent.train(
        nb_games=nb_games,
        display_frequency=display_frequency,
        target_model_update_frequency=target_model_update_frequency
    )

    # Analyze training results
    analyse_agent_dqn_training(
        training_stats,
        save_path=agent.dqn.save_path
    )

    # Save the trained model
    agent.save()

    return training_stats

def build_database(
        map_size = (20, 30),
        nb_players = 2,
        nb_games = 2000,
        negamax_depth = 3,
        display_frequency = 50,
        save_path = "./data/database/supervised_tron_negamax_dataset.npz"
):
    """
    Generate and save a supervised training dataset using NegaMax.

    Args:
        map_size (tuple): Size of the Tron map.
        nb_players (int): Number of players in the game.
        nb_games (int): Number of games to generate data from.
        negamax_depth (int): Depth for the NegaMax model.
        display_frequency (int): Frequency of displaying progress.
        save_path (str): Path to save the generated dataset.
    """
    
    # Generate dataset using DataGenerator
    X, y = DataGenerator.generate(
        map_size=map_size,
        nb_players=nb_players,
        nb_games=nb_games,
        negamax_depth=negamax_depth,
        display_frequency=display_frequency
    )
    
    # Save dataset
    DataGenerator.save(X, y, save_path)

def run_dqn_agent_classification(
        map_size = (20, 30),
        nb_players = 2,
        model_name="agent_dqn_classification_model",
        dataset_path="./data/database/supervised_tron_negamax_dataset.npz",
        validation_ratio = 0.2,
        test_ratio = 0.1,
        epochs = 50,
        target_update_frequency = 5,
        get_evaluation_metrics = False
):
    """
    Initialize, train, analyze, and save a DQN classification agent.

    Args:
        map_size (tuple): Size of the Tron map.
        nb_players (int): Number of players in the game.
        model_name (str): Name of the model to save.
        dataset_path (str): Path to the supervised training dataset.
        validation_ratio (float): Proportion of the dataset for validation.
        test_ratio (float): Proportion of the dataset for testing.
        epochs (int): Number of training epochs.
        target_update_frequency (int): Frequency of updating the target model.
        get_evaluation_metrics (bool): Whether to compute evaluation metrics during training.
    
    Returns:
        tuple[dict, float]: History of training metrics and accuracy.
    """
    
    # Initialize the DQN agent with classification
    agent = AgentDQNClassification(map_size=map_size, nb_players=nb_players, model_name=model_name)

    # Load dataset
    X, y = DataGenerator.load(dataset_path)
    X_train, X_test, y_train, y_test = DataGenerator.split(
        X, y, test_ratio=test_ratio)
    X_train, X_val, y_train, y_val = DataGenerator.split(
        X_train, y_train, test_ratio=validation_ratio / (1 - test_ratio))

    # Train the agent
    history = agent.train(
        X_train, y_train, X_val, y_val,
        epochs=epochs, 
        target_update_frequency=target_update_frequency,
        get_evaluation_metrics=get_evaluation_metrics
    )

    # Analyse training results
    if get_evaluation_metrics:
        analyse_agent_dqn_classification_training(
            history,
            save_path=agent.dqn.save_path
        )

    # Save the trained model
    agent.save()

    # Test Agent
    y_test_labels, y_pred, accuracy = agent.test(X_test, y_test)

    # Save the test results
    analyse_neural_network_tests(
        y_test_labels,
        y_pred,
        action_names=list(Tron.dico_actions.values()),
        save_path=agent.save_path,
        save_name="agent_dqn_classification_test_results"
    )

    return history, accuracy

def run_supervised_agent_dqn(
        map_size = (20, 30),
        nb_players = 2,
        model_name="supervised_agent_dqn_model",
        dataset_path="./data/database/supervised_tron_negamax_dataset.npz",
        validation_ratio = 0.2,
        test_ratio = 0.1,
        epochs=30, 
        batch_size=64
):
    """
    Initialize, train, analyze, and save a supervised DQN agent.

    Args:
        map_size (tuple): Size of the Tron map.
        nb_players (int): Number of players in the game.
        model_name (str): Name of the model to save.
        dataset_path (str): Path to the supervised training dataset.
        validation_ratio (float): Proportion of the dataset for validation.
        test_ratio (float): Proportion of the dataset for testing.
        epochs (int): Number of training epochs.
        batch_size (int): Size of training batches.
    
    Returns:
        tuple: (tensorflow.keras.Model.history, float): 
            Training history object, accuracy on test set.
    """
    
    # Initialize the Supervised DQN agent
    agent = SupervisedAgentDQN(map_size=map_size, nb_players=nb_players, model_name=model_name)

    # Load dataset
    X, y = DataGenerator.load(dataset_path)
    X_train, X_test, y_train, y_test = DataGenerator.split(
        X, y, test_ratio=test_ratio)
    
    # Train the agent
    history = agent.train(
        X_train, y_train,
        validation_ratio=validation_ratio / (1 - test_ratio), 
        epochs=epochs, batch_size=batch_size
    )

    # Analyse training results
    analyse_supervised_agent_dqn_training(
        history,
        save_path=agent.save_path
    )

    # Save the trained model
    agent.save()

    # Test Agent
    y_test_labels, y_pred, accuracy = agent.test(X_test, y_test)

    # Save the test results
    analyse_neural_network_tests(
        y_test_labels,
        y_pred,
        action_names=list(Tron.dico_actions.values()),
        save_path=agent.save_path,
        save_name="supervised_agent_dqn_test_results"
    )

    return history, accuracy

def load_models(
        map_size = (20, 30),
        nb_players = 2,
        negamax_depth = 5,
        agent_dqn_model_name = "agent_dqn_model",
        agent_dqn_classification_model_name = "agent_dqn_classification_model",
        supervised_agent_dqn_model_name = "supervised_agent_dqn_model"
):
    """
    Load different models in the Tron environment.

    Args:
        map_size (tuple): Size of the Tron map.
        nb_players (int): Number of players in the game.
        negamax_depth (int): Depth for the Negamax model.
        agent_dqn_model_name (str): Name of the Agent DQN model to load.
        agent_dqn_classification_model_name (str): Name of the Agent DQN Classification model to load.
        supervised_agent_dqn_model_name (str): Name of the Supervised Agent DQN model to load.
        
    Returns:
        list[Model]: A list containing the loaded models 
            (random, negamax, agent_dqn, agent_dqn_classification, supervised_agent_dqn).
    """
    
    # Initial Tron Game :
    game = Tron(map_size=map_size, nb_players=nb_players)

    # Initialize models :
    # 1. Random model
    random_model = Model(type="random") 
    # 2. Negamax model
    negamax_model = NegamaxAI(game, depth=negamax_depth)
    # 3. Agent DQN model
    agent_dqn = AgentDQN(
        map_size=map_size, nb_players=nb_players, model_name=agent_dqn_model_name)
    try:
        agent_dqn.load()
    except Exception as e:
        print(f"Error loading AgentDQN model: {e}")
    # 4. Agent DQN Classification model
    agent_dqn_classification = AgentDQNClassification(
        map_size=map_size, nb_players=nb_players, model_name=agent_dqn_classification_model_name)
    try:
        agent_dqn_classification.load()
    except Exception as e:
        print(f"Error loading AgentDQNClassification model: {e}")
    # 5. Supervised Agent DQN model
    supervised_agent_dqn = SupervisedAgentDQN(
        map_size=map_size, nb_players=nb_players, model_name=supervised_agent_dqn_model_name)
    try:
        supervised_agent_dqn.load()
    except Exception as e:
        print(f"Error loading SupervisedAgentDQN model: {e}")
    
    return [
        random_model, 
        negamax_model, 
        agent_dqn, 
        agent_dqn_classification, 
        supervised_agent_dqn
    ]
