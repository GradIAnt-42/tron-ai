# Tron-AI

Implémentation d'un agent intelligent pour le jeu Tron utilisant le Deep Q-Network (DQN)

## Table des matières

- [Présentation](#présentation)
- [Installation](#installation)
- [Structure du projet](#structure-du-projet)
- [Documentation](#documentation)
- [Licence](#licence)

## Présentation

Tron-AI est un projet d'intelligence artificielle qui implémente un agent capable d'apprendre à jouer au jeu Tron de manière autonome. Le projet utilise l'apprentissage par renforcement profond (Deep Reinforcement Learning) avec l'algorithme **Deep Q-Network (DQN)** et ses améliorations modernes.

Tron-AI est un projet d'intelligence artificielle qui implémente un agent capable d'apprendre à jouer au jeu Tron de manière autonome. Le projet utilise l'apprentissage par renforcement profond avec l'algorithme Deep Q-Network (DQN) et ses améliorations modernes.

Dans ce jeu, les joueurs contrôlent des motos qui laissent une traînée lumineuse derrière elles. L'objectif est de survivre le plus longtemps possible sans entrer en collision avec les murs, les traînées ou les autres joueurs.

Caractéristiques du jeu :
- Grille de jeu configurable (par défaut 20×30)
- Support de 2 à 5 joueurs
- 4 actions possibles : HAUT, BAS, GAUCHE, DROITE
- Élimination instantanée en cas de collision

## Installation

### Prérequis

- Python 3.9 ou supérieur
- pip (gestionnaire de paquets Python)

### Installation des dépendances

```bash
# Cloner le dépôt
git clone https://github.com/GradIAnt42/Tron-AI.git
cd Tron-AI

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate 

# Installer les dépendances
pip install -r requirements.txt
```

## Structure du projet

```
Tron-AI/
│
├── src/                         # Code source principal
│   ├── agent_dqn.py             # Agent DQN avec méthodes d'entraînement
│   ├── dqn.py                   # Implémentation du réseau DQN
│   ├── tron.py                  # Logique du jeu Tron
│   ├── negamax_ai.py            # IA Negamax pour comparaison
│   ├── colors.py                # Constantes de couleurs
│   ├── main.ipynb               # Notebook principal d'entraînement
│   └── __init__.py
│
├── datas/                       # Données et modèles
│   └── models/                  # Modèles sauvegardés
│       ├── dqn_model/
│       ├── dqn_classifier/
│       └── tron_dqn_model/
│
├── docs/                        # Documentation
│   ├── dqn_state_of_the_art.md  # État de l'art DQN
│   └── References/              # Articles scientifiques
│       ├── Playing_Atari_with_Deep_Reinforcement_Learning.pdf
│       ├── Deep_Reinforcement_Learning_with_Double_Q-learning.pdf
│       ├── Dueling_Network_Architectures_for_Deep_Reinforcement_Learning.pdf
│       └── Rainbow_Combining_Improvements_in_Deep_Reinforcement_Learning.pdf
│
├── requirements.txt             # Dépendances Python
├── mini_projet.pdf              # Énoncé du projet
├── LICENSE                      # Licence MIT
└── README.md                    # Ce fichier
```

## Documentation

### Articles de référence

Le projet s'appuie sur les travaux suivants :

1. Playing Atari with Deep Reinforcement Learning (Mnih et al., 2013)
2. Deep Reinforcement Learning with Double Q-learning (van Hasselt et al., 2015)
3. Dueling Network Architectures for Deep Reinforcement Learning (Wang et al., 2016)
4. Rainbow: Combining Improvements in Deep Reinforcement Learning (Hessel et al., 2017)

Tous les PDFs sont disponibles dans le dossier `docs/References/`.

### Documentation technique

- État de l'art DQN : `docs/dqn_state_of_the_art.md`

## Licence

Ce projet est sous licence MIT. Voir le fichier LICENSE pour plus de détails.
