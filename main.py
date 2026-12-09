from src.game.tron import Tron
from src.analyses.arena import analyse_models
from src.global_functions import (
    build_database,
    run_dqn_agent,
    run_dqn_agent_classification,
    run_supervised_agent_dqn,
    load_models
)


# Define parameters
MAP_SIZE = (20, 30)
NB_PLAYERS = 2
NEGAMAX_DEPTH = 5
AGENT_DQN_MODEL_NAME = "agent_dqn_model"
AGENT_DQN_CLASSIFICATION_MODEL_NAME = "agent_dqn_classification_model"
SUPERVISED_AGENT_DQN_MODEL_NAME = "supervised_agent_dqn_model"


# Build dataset for supervised learning
build_database(
    map_size=MAP_SIZE,
    nb_players=NB_PLAYERS,
    nb_games=2000,
    negamax_depth=NEGAMAX_DEPTH,
    display_frequency=50,
    save_path="./data/database/supervised_tron_negamax_dataset.npz"
)

# Run models :
training_stats = run_dqn_agent(
    map_size=MAP_SIZE,
    nb_players=NB_PLAYERS,
    model_name=AGENT_DQN_MODEL_NAME,
    nb_games=1000,
    display_frequency=10,
    target_model_update_frequency=100
)

history_dqn_agent_classification, accuracy_dqn_agent_classification = run_dqn_agent_classification(
    map_size=MAP_SIZE,
    nb_players=NB_PLAYERS,
    model_name=AGENT_DQN_CLASSIFICATION_MODEL_NAME,
    dataset_path="./data/database/supervised_tron_negamax_dataset.npz",
    validation_ratio = 0.2,
    test_ratio = 0.1,
    epochs = 10,
    target_update_frequency = 1,
    get_evaluation_metrics = True
)

history_supervised_agent_dqn, accuracy_supervised_agent_dqn = run_supervised_agent_dqn(
    map_size=MAP_SIZE,
    nb_players=NB_PLAYERS,
    model_name=SUPERVISED_AGENT_DQN_MODEL_NAME,
    dataset_path="./data/database/supervised_tron_negamax_dataset.npz",
    validation_ratio = 0.2,
    test_ratio = 0.1,
    epochs=10, 
    batch_size=64
)

# Load models
models = load_models(
    map_size=MAP_SIZE,
    nb_players=NB_PLAYERS,
    negamax_depth=NEGAMAX_DEPTH,
    agent_dqn_model_name=AGENT_DQN_MODEL_NAME,
    agent_dqn_classification_model_name=AGENT_DQN_CLASSIFICATION_MODEL_NAME,
    supervised_agent_dqn_model_name=SUPERVISED_AGENT_DQN_MODEL_NAME
)

# Analyze models
game = Tron(map_size=MAP_SIZE, nb_players=NB_PLAYERS)
analyse_models(
    game,
    models,
    nb_eval_games = 20,
    save_path = "./data/results"
)
