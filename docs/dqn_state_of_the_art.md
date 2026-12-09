# Synthèse de l’algorithme Deep Q-Network (DQN)

## 1. Introduction
L’Apprentissage par Renforcement (AR) vise à apprendre une politique de décision optimale par interaction avec un environnement, sans disposer d’un jeu de données annoté a priori. Historiquement, les DQN ont été appliqués sur les jeux Atari et se sont révélés très puissants, capables d’apprendre directement à partir d’images brutes.

Cette synthèse présente :
- Le principe fondamental du DQN,
- Les problèmes auxquels il répond et ses mécanismes clés,
- Ses principales améliorations : **Double DQN**, **Dueling DQN** et **Rainbow DQN**.

---

## 2. Rappels sur le Q-learning

Dans un cadre d’un Processus de Décision Markovien (MDP), le Q-learning cherche à approximer la fonction de valeur d’action optimale :

\[ Q^*(s,a) = \mathbb{E}[r + \gamma \max_{a'} Q^*(s',a')] \]

où :  
- **s** : l’état courant de l’agent dans l’environnement
- **a** : l’action choisie par l’agent dans l’état **s**
- **s'** : l’état suivant obtenu après avoir effectué l’action **a**
- **a'** : une action possible dans l’état **s'**  
- **r** : la récompense immédiate reçue après avoir pris l’action **a** dans l’état **s**  
- **γ** : le facteur d’actualisation (\(0 \leq \gamma \leq 1\)) qui détermine l’importance des récompenses futures

L’agent choisit l’action maximisant la valeur Q estimée et met à jour cette estimation à partir de l’erreur de Bellman.

Limites du Q-learning tabulaire :
- Impossibilité de gérer de grands espaces d’états,
- Absence de généralisation,
- Difficulté de gestion des espaces continus

---

## 3. Deep Q-Network (DQN)

### 3.1 Principe général
Le DQN remplace la table Q par un **réseau de neurones profond** paramétré par \(\theta\), qui approxime :

\[ Q(s,a;\theta) \approx Q^*(s,a) \]

Le réseau prend l’état en entrée (par ex. une pile d’images) et produit une valeur Q pour chaque action possible.

```mermaid
graph LR
Env[Environnement] -->|"état s"| Agent[Agent DQN]
Agent -->|"action a"| Env
Env -->|"récompense r, état s'"| Agent
```

### 3.2 Exemple d'architecture (Tron, 2 à 5 joueurs)

#### Encodage de l’état
- **Plateau** : Grille discrète de 30×20
- **Entrée réseau** : Représentation multi-canaux (type image)

Pour un jeu Tron à **K joueurs (2 ≤ K ≤ 5)**, l’état est encodé sous la forme de **K + 2 canaux** :

- **Canal 1** : La trainé laissé par la moto du joueur actuel
- **Canal 2** : Les positions de chaque joueur
- **Canal 3** : Cases libres (en comptant les joueur éliminé)
- **Canaux 4 à (K + 2)** : La trainé laissé par la moto de chacun des autres joueurs

Exemple :
- 2 joueurs → 4 canaux
- 5 joueurs → 7 canaux

Cette représentation :
- Distingue clairement menaces actives et obstacles statiques,
- Permet une extension directe au multi-joueur,
- Est bien adaptée aux réseaux convolutifs.


```mermaid
graph LR
A["Plateau encodé de dimension  (N + 3)x20x30"] --> B[Conv 1]
B --> C[...]
C --> D[Conv N]
D --> E[Applanissement]
E --> F[Dense 1]
F --> G[...]
G --> H[Dense M]
H --> I["Q(s, haut)<br>Q(s, bas)<br>Q(s, gauche)<br>Q(s, droite)"]
```

### 3.3 Mécanismes clés de stabilité

#### a) Experience Replay
Les transitions \((s,a,r,s')\) sont stockées dans une mémoire et échantillonnées aléatoirement.

Avantages :
- Réduction des corrélations temporelles,
- Meilleure efficacité des données,
- Stabilisation de l’apprentissage.

#### b) Réseau cible (Target Network)
Un second réseau \(Q_{\theta^-}\) est utilisé pour calculer la cible :

\[ y = r + \gamma \max_{a'} Q(s',a';\theta^-) \]

Les paramètres \(\theta^-\) sont mis à jour périodiquement.

```mermaid
graph TB
    ENV[Environnement<br/>État, Action, Récompense]

    subgraph "Réseau Principal"
        QN[Q-Network θ<br/>Apprentissage continu]
    end

    subgraph "Réseau Cible"
        QT[Q-Target θ'<br/>Stable]
    end

    RB[(Replay Buffer<br/>Mémoire)]

    LOSS[Calcul de la perte<br/>L = Q-actuel - Q-cible²]

    ENV -->|Expérience| RB
    RB -->|Batch aléatoire| QN
    RB -->|Batch aléatoire| QT

    QN --> LOSS
    QT -->|Cible stable| LOSS

    LOSS -->|Gradient| QN

    QN -.->|Copie périodique<br/>tous les C steps| QT

    QN -->|Sélection action| ENV

    style QN fill:#4CAF50,stroke:#2E7D32,stroke-width:3px,color:#fff
    style QT fill:#2196F3,stroke:#1565C0,stroke-width:3px,color:#fff
    style LOSS fill:#FF9800,stroke:#E65100,stroke-width:2px
```

## 3.4 Exploration et compromis exploration / exploitation

### 3.4.1 Exploration ε-greedy
La stratégie ε-greedy consiste à sélectionner :
- Une action aléatoire avec une probabilité ε,
- L’action maximisant Q(s,a) avec une probabilité 1 − ε.

En pratique, ε décroît progressivement au cours de l’entraînement (ε-decay) :
- Exploration importante au début,
- Exploitation croissante à mesure que l’agent apprend.

Dans un jeu comme Tron, où une erreur entraîne souvent une élimination immédiate, une exploration insuffisante peut conduire l’agent à se figer dans des stratégies sous-optimales.

### 3.4.2 Limites de l’exploration ε-greedy
- Exploration non dirigée,
- Actions aléatoires parfois incohérentes,
- Difficulté à explorer efficacement dans un environnement multi-agents compétitif.

---

### 3.4.3 Noisy Networks
Les Noisy Networks remplacent l’exploration explicite par l’injection de bruit directement dans les paramètres du réseau :

\[
w = \mu + \sigma \cdot \varepsilon
\]

où ε est une variable aléatoire.

Avantages :
- Exploration dépendante de l’état,
- Suppression du paramètre ε,
- Meilleure adaptation aux environnements compétitifs comme Tron.

Les Noisy Networks constituent un composant clé de Rainbow DQN.

---

## 4. Limites du DQN standard
- **Surestimation des valeurs Q** (biais du max)
- Apprentissage inefficace de certains états
- Difficulté à distinguer la valeur d’un état de l’intérêt d’une action

Ces limites ont conduit à plusieurs extensions.

### 4.1. Double DQN

#### Idée principale
Décorréler la **sélection** de l’action et son **évaluation**.

- Réseau principal : sélection de l’action
- Réseau cible : évaluation de l’action

\[ y = r + \gamma Q(s', \arg\max_a Q(s',a;\theta); \theta^-) \]

Effet :
- Réduction significative du biais de surestimation,
- Apprentissage plus stable.

### 4.2. Dueling DQN

#### Principe
Décomposer la fonction Q en :

\[ Q(s,a) = V(s) + A(s,a) \]

- **V(s)** : valeur intrinsèque de l’état
- **A(s,a)** : avantage relatif de l’action

Architecture à deux branches :

```mermaid
graph LR
A[Features] --> B["V(s)"]
A --> C["A(s,a)"]
B --> D[Aggregation]
C --> D
D --> E["Q(s,a)"]
```

Avantages :
- Meilleure généralisation,
- Apprentissage plus rapide dans les états où l’action importe peu.

#### Méthodes d'agrégation :
Cette méthode force la moyenne des avantages à être nulle :
\[ Q(s,a) = V(s) + \left(A(s,a) - \frac{1}{|\mathcal{A}|} \sum_{a'} A(s,a')\right) \]

Avantages :
- Plus grande stabilité pendant l'entraînement
- Meilleure convergence

### 4.3. Rainbow DQN

Rainbow combine plusieurs améliorations majeures du DQN :

- **Double DQN** : Sépare la sélection et l’évaluation des actions pour réduire le biais de sur-estimation des valeurs Q.
- **Dueling DQN** : Estime séparément la valeur d’un état et l’avantage des actions pour mieux évaluer les actions non critiques.
- **Experience Replay Prioritisé** : Donne plus de poids aux transitions avec forte erreur TD pour un apprentissage plus efficace.
- **Multi-step learning** : Utilise des récompenses cumulées sur plusieurs étapes pour accélérer et stabiliser l’apprentissage.
- **Distributional RL** : Modélise la distribution entière des récompenses futures plutôt que leur moyenne pour capturer l’incertitude.
- **Noisy Networks** : Injecte du bruit dans les poids du réseau pour favoriser une exploration plus intelligente.

```mermaid
graph TB
R[Rainbow DQN]
R --> D[Double DQN]
R --> U[Dueling]
R --> P[Prioritized Replay]
R --> M[Multi-step]
R --> Dist[Distributional RL]
R --> N[Noisy Nets]
```

Résultat :
- Performances état de l’art sur les benchmarks Atari,
- Agent plus robuste et plus efficace.

---

## 5. Considérations pratiques pour Tron

### Hyperparamètres clés
Le choix des hyperparamètres a un impact majeur sur la stabilité de l’apprentissage, en particulier dans un jeu à épisodes courts et à sanction immédiate comme Tron.

- **Taille du replay buffer** :
  - Trop petit : sur-apprentissage, faible diversité
  - Trop grand : apprentissage plus lent

- **Batch size** :
  - Petit batch : forte variance
  - Grand batch : apprentissage plus stable mais plus coûteux

- **Learning rate** :
  - Trop élevé : divergence
  - Trop faible : convergence lente

- **Fréquence de mise à jour du target network** :
  - Mises à jour trop fréquentes : instabilité
  - Mises à jour trop rares : apprentissage lent

- **Facteur d’actualisation γ** :
  - Généralement élevé malgré des épisodes courts,
  - Permet d’anticiper les conséquences spatiales à long terme.

Ces paramètres doivent être ajustés empiriquement en fonction du nombre de joueurs et de la dynamique de l’environnement.

---

## 6. Conclusion
Le DQN constitue une avancée fondamentale en apprentissage par renforcement profond, rendant possible l’apprentissage end-to-end à partir de données complexes. Ses extensions (Double, Dueling, Rainbow) corrigent progressivement ses faiblesses et améliorent stabilité, efficacité et performances.

Dans un contexte applicatif (jeux, santé, finance, marketing), le choix entre DQN et ses variantes dépend :
- De la complexité de l’environnement,
- Des contraintes de calcul,
- De la stabilité recherchée.

Rainbow DQN représente aujourd’hui une synthèse mature et performante de cette famille d’algorithmes.

---

## 7. Références
- Mnih et al., *Playing Atari with Deep Reinforcement Learning*, Nature, 2013
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015
- Van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*
- Wang et al., *Dueling Network Architectures for Deep Reinforcement Learning*
- Hessel et al., *Rainbow: Combining Improvements in Deep Reinforcement Learning*
