import os
import numpy as np

from src.game.tron import Tron
from src.models.model import Model
from src.models.negamax_ai import NegamaxAI
from src.analyses.graphics import analyse_matrix_score



def fight_models(game, defender_model, attacker_model, nb_eval_games=100):
    """
    Evaluates a model against an other model 
    among "random", "negamax", agent_dqn, agent_dqn_classification, supervised_agent_dqn.
    
    Args:
        game (Tron): A Tron game environment 
        defender_model (Model): The defender model to analys.
        attacker_model (Model): The attacker model to analys.
        nb_eval_games (int): Number of evaluation games to play.
    
    Returns:
        dict: A dictionary containing evaluation statistics.
    """
    if not(
        isinstance(game, Tron)
        and isinstance(defender_model, Model)
        and (defender_model.game.map_size == game.map_size and defender_model.game.nb_players == game.nb_players
             ) if defender_model.type == "agent_dqn" else True
        and isinstance(attacker_model, Model)
        and (attacker_model.game.map_size == game.map_size and attacker_model.game.nb_players == game.nb_players
             ) if attacker_model.type == "agent_dqn" else True
        and isinstance(nb_eval_games, int)
        and nb_eval_games >= 1
    ):
        raise ValueError("Invalid parameters for evaluate_agent function!")
    
    wins = losses = 0
    survival_times = []
    
    if defender_model != attacker_model:
        for _ in range(nb_eval_games):
            game_step = 0
            game.initialise()
            if defender_model.type == "agent_dqn":
                defender_model.game = game.copy()
            if attacker_model.type == "agent_dqn":
                attacker_model.game = game.copy()
            
            while not game.is_over() and not game.is_eliminated(player=1):
                current_player = game.player
                if current_player == 1:
                    game_step += 1
                
                if game.is_eliminated(current_player):
                    game.player = game.get_next_player()
                    if defender_model.type == "agent_dqn":
                        defender_model.game.player = game.player
                    if attacker_model.type == "agent_dqn":
                        attacker_model.game.player = game.player
                    continue
                
                valid_actions = game.get_valid_actions()
                
                if current_player == 1:
                    match defender_model.type:
                        case "supervised_agent_dqn":
                            encoded_state = game.encode_board_state(perspective_player=1)
                            valid_actions_mask = game.vectorize_valid_actions(valid_actions)
                            action_idenx = defender_model.predict(encoded_state, valid_actions_mask)
                            action = game.label_actions(action_idenx)
                        case "agent_dqn":
                            encoded_state = game.encode_board_state(perspective_player=1)
                            valid_actions_mask = game.vectorize_valid_actions(valid_actions)
                            action_idenx = defender_model.dqn.predict(encoded_state, valid_actions_mask)
                            action = game.label_actions(action_idenx)
                        case "negamax":
                            negamax = NegamaxAI(game, depth=defender_model.depth)
                            action = negamax.get_action()
                            if action is None:
                                action = np.random.choice(valid_actions) if valid_actions else "UP"
                        case "random":
                            action = np.random.choice(valid_actions) if valid_actions else "UP"
                        case _:
                            raise ValueError(f"Unknown defender model type name {defender_model.type}!")
                else:
                    match attacker_model.type:
                        case "supervised_agent_dqn":
                            encoded_state = game.encode_board_state(perspective_player=1)
                            valid_actions_mask = game.vectorize_valid_actions(valid_actions)
                            action_idenx = attacker_model.predict(encoded_state, valid_actions_mask)
                            action = game.label_actions(action_idenx)
                        case "agent_dqn":
                            encoded_state = game.encode_board_state(perspective_player=1)
                            valid_actions_mask = game.vectorize_valid_actions(valid_actions)
                            action_idenx = attacker_model.dqn.predict(encoded_state, valid_actions_mask)
                            action = game.label_actions(action_idenx)
                        case "negamax":
                            negamax = NegamaxAI(game, depth=attacker_model.depth)
                            action = negamax.get_action()
                            if action is None:
                                action = np.random.choice(valid_actions) if valid_actions else "UP"
                        case "random":
                            action = np.random.choice(valid_actions) if valid_actions else "UP"
                        case _:
                            raise ValueError(f"Unknown attacker model type name {attacker_model.type}!")
                
                game.play_next_action(action, valid_actions)
                if defender_model.type == "agent_dqn":
                    defender_model.game.play_next_action(action, valid_actions)
                if attacker_model.type == "agent_dqn":
                    attacker_model.game.play_next_action(action, valid_actions)

                if (
                    defender_model.type == "agent_dqn"
                    and not np.equal(game.state, defender_model.game.state).all() 
                ):
                    raise ValueError("Game state mismatch between main game and defender model game instances!") 
                if (
                    attacker_model.type == "agent_dqn"
                    and not np.equal(game.state, attacker_model.game.state).all() 
                ):
                    raise ValueError("Game state mismatch between main game and attacker model game instances!")
            
            survival_times.append(game_step)

            # Final results
            if not game.is_eliminated(player=1):
                winner = game.get_winner()
                if winner == 1:
                    wins += 1
                else:
                    losses += 1
            else:
                losses += 1

    else:
        for _ in range(nb_eval_games):
            game_step = 0
            game.initialise()
            if defender_model.type == "agent_dqn":
                defender_model.game = game.copy()
            
            while not game.is_over() and not game.is_eliminated(player=1):
                current_player = game.player
                if current_player == 1:
                    game_step += 1
                
                if game.is_eliminated(current_player):
                    game.player = game.get_next_player()
                    if defender_model.type == "agent_dqn":
                        defender_model.game.player = game.player
                    continue
                
                valid_actions = game.get_valid_actions()
                
                match defender_model.type:
                    case "supervised_agent_dqn":
                        encoded_state = game.encode_board_state(perspective_player=1)
                        valid_actions_mask = game.vectorize_valid_actions(valid_actions)
                        action_idenx = defender_model.predict(encoded_state, valid_actions_mask)
                        action = game.label_actions(action_idenx)
                    case "agent_dqn":
                        encoded_state = game.encode_board_state(perspective_player=1)
                        valid_actions_mask = game.vectorize_valid_actions(valid_actions)
                        action_idenx = defender_model.dqn.predict(encoded_state, valid_actions_mask)
                        action = game.label_actions(action_idenx)
                    case "negamax":
                        negamax = NegamaxAI(game, depth=defender_model.depth)
                        action = negamax.get_action()
                        if action is None:
                            action = np.random.choice(valid_actions) if valid_actions else "UP"
                    case "random":
                        action = np.random.choice(valid_actions) if valid_actions else "UP"
                    case _:
                        raise ValueError(f"Unknown defender model type name {defender_model.type}!")
                
                game.play_next_action(action, valid_actions)
                if defender_model.type == "agent_dqn":
                    defender_model.game.play_next_action(action, valid_actions)
                
                if (
                    defender_model.type == "agent_dqn"
                    and not np.equal(game.state, defender_model.game.state).all() 
                ):
                    raise ValueError("Game state mismatch between main game and defender model game instances!") 
            
            survival_times.append(game_step)

            # Final results
            if not game.is_eliminated(player=1):
                winner = game.get_winner()
                if winner == 1:
                    wins += 1
                else:
                    losses += 1
            else:
                losses += 1
    
    # Compute statistics
    avg_survival = np.mean(survival_times)
    std_survival = np.std(survival_times)
    
    return {
        'nb_games': nb_eval_games,
        'wins': wins,
        'losses': losses,
        'avg_survival': avg_survival,
        'std_survival': std_survival,
    }

def analyse_models(
        game,
        models,
        nb_eval_games = 10,
        save_path = "./data/results"
):
    """
    Analyse and compare different models in the Tron environment.

    Args:
        game (Tron): The Tron game environment.
        models (list[Model]): List of models to evaluate.
        nb_eval_games (int): Number of evaluation games to play for each model matchup.
        save_path (str): Path to save graphics analysis results.
    
    Returns:
        np.ndarray: A matrix containing win ratios between different models 
            (random, negamax, agent_dqn, agent_dqn_classification, supervised_agent_dqn).
    """
    
    # Evaluate models against each other :
    matrix_score = np.zeros((5, 5))
    for i, defender_model in enumerate(models):
        for j, attacker_model in enumerate(models):

            print('\n' + '='*70)
            print(' '*((70-len(defender_model.type)-len(attacker_model.type)-4)//2), end='')
            print(f"{defender_model.type.upper()} VS {attacker_model.type.upper()}")
            print('='*70 + '\n')

            eval_dico = fight_models(
                game, defender_model, attacker_model, nb_eval_games=nb_eval_games)
            win_ratio = eval_dico["wins"] / eval_dico["nb_games"] * 100
            lose_ratio = eval_dico["losses"] / eval_dico["nb_games"] * 100
            matrix_score[i, j] = win_ratio
            
            print(f"Victories: {eval_dico['wins']}/{eval_dico['nb_games']} ({win_ratio:.2f}%)")
            print(f"Defeats: {eval_dico['losses']}/{eval_dico['nb_games']} ({lose_ratio:.2f}%)")
            print(f"Average survival time: {eval_dico['avg_survival']:.2f} ± {eval_dico['std_survival']:.2f} steps")
            print('\n' + '='*70)

            # Save matrix score graphics analysis :
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            model_names = [model.type for model in models]
            analyse_matrix_score(matrix_score, model_names, save_path)
    
    return matrix_score
