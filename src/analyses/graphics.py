import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix



def analyse_matrix_score(
    matrix_score, model_names, save_path="./data/results"
):
    """
    Analyze and visualize the matrix score of model evaluations.

    Args:
        matrix_score (np.ndarray): A matrix containing win ratios between different models.
        model_names (list[str]): List of model names corresponding to the matrix indices.
        save_path (str): Path to save the matrix score heatmap.
    """
    
    plt.figure(figsize=(12, 10))
    ax = sns.heatmap(matrix_score, annot=True, fmt='.1f', cmap='RdYlGn', 
                     xticklabels=model_names, yticklabels=model_names,
                     cbar_kws={'label': 'Win Ratio (%)'})
    
    plt.title('Model Win Ratio Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Attacker Model', fontsize=12, fontweight='bold')
    plt.ylabel('Defender Model', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_path}/model_performance_matrix.png")
    plt.close()

def analyse_agent_dqn_training(
    training_stats,
    save_path="./data/results"
):
    """
    Analyze the training statistics of a DQN agent.

    Args:
        training_stats (dict): Training statistics 
            containing average_training_time, game_rewards and losses.
    """
    
    # Simplified visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('DQN Agent Performance', fontsize=16, fontweight='bold')

    rewards = np.array(training_stats['games_rewards'])
    losses = np.array(training_stats['losses'])

    # 1. Rewards evolution
    axes[0].plot(rewards, linewidth=1.5, color='#3498db')
    axes[0].axhline(0, color='gray', linestyle='--', alpha=0.3)
    axes[0].set_xlabel('Number of Games', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Reward', fontsize=11, fontweight='bold')
    axes[0].set_title('Rewards Evolution', fontsize=12, fontweight='bold')
    axes[0].grid(alpha=0.3)

    # 2. Loss evolution
    axes[1].plot(losses[::max(1, len(losses)//1000)], linewidth=1.5, color='#e74c3c')
    axes[1].set_xlabel('Training Steps', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Loss (MSE)', fontsize=11, fontweight='bold')
    axes[1].set_title('Loss Evolution', fontsize=12, fontweight='bold')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_path}/dqn_agent_performance.png")
    plt.close()

def analyse_agent_dqn_classification_training(
    history,
    save_path="./data/results"
):
    """
    Analyze the training history of a DQN classification agent.

    Args:
        history (dict): Training history containing 'train_loss', 'train_acc', 'val_acc', and 'epsilon'.
        save_path (str): Path to save the performance plots.
    """
    
    # Visualisations
    fig, axes = plt.subplots(1, 3, figsize=(16, 10))

    # Loss
    axes[0].plot(history['train_loss'], color='#2E86AB', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title('Training Loss', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history['train_acc'], label='Train', color='#06A77D', linewidth=2)
    axes[1].plot(history['val_acc'], label='Validation', color='#D741A7', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy', fontsize=11)
    axes[1].set_title('Accuracy Evolution', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    # Epsilon
    axes[2].plot(history['epsilon'], color='#F77F00', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=11)
    axes[2].set_ylabel('Epsilon', fontsize=11)
    axes[2].set_title('Epsilon Decay', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_path}/dqn_classification_agent_performance.png")
    plt.close()

def analyse_supervised_agent_dqn_training(
    history,
    save_path="./data/results"
):
    """
    Analyze the training history of a supervised DQN agent.

    Args:
        history (tf.keras.callbacks.History): Training history object.
        save_path (str): Path to save the performance plots.
    """
    
    # Visualisations
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))

    # 1. Loss 
    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Evolution")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Accuracy
    axes[1].plot(history.history["accuracy"], label="Train Accuracy")
    axes[1].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Evolution")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{save_path}/supervised_dqn_agent_performance.png")
    plt.close()

def analyse_neural_network_tests(
    y_test_labels,
    y_pred,
    action_names,
    save_path="./data/results",
    save_name="confusion_matrix"
):
    """
    Analyze the performance of a neural network classification model.

    Args:
        y_test_labels (np.ndarray): True labels from the test set.
        y_pred (np.ndarray): Predicted labels from the model.
        action_names (list[str]): List of action names corresponding to label indices.
    """
    
    fig, axes = plt.subplots()
    cm = confusion_matrix(y_test_labels, y_pred)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap="Blues", ax=axes,
        xticklabels=action_names, yticklabels=action_names
    )
    axes.set_xlabel("Prediction")
    axes.set_ylabel("Ground Truth (NegaMax)")
    axes.set_title("Confusion Matrix")

    plt.tight_layout()
    plt.savefig(f"{save_path}/{save_name}.png")
    plt.close()
