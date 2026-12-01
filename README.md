# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium
`Taxi-v4` environment and learn an optimal action-value function that
enables the agent to select suitable actions for reaching the goal state while
avoiding holes.

---

## Problem Statement

Implement a **model-free Q-Learning control algorithm** using the
Gymnasium `Taxi-v4` environment.

The objective is to train an agent that learns the optimal action-value
function `Q(s,a)` through repeated interaction with the environment.

The agent should:

- Observe the current state.
- Select an action using an epsilon-greedy strategy.
- Receive a reward from the environment.
- Observe the next state.
- Update the Q-table using the Q-Learning update rule.
- Gradually reduce exploration during training.
- Learn a policy that attempts to reach the goal while avoiding holes.
- Display the final Q-table.
- Display the estimated state-value function.
- Display the learned policy.
- Plot the learning curve.
- Calculate the average reward obtained over the last 1000 episodes.

---

## Software Requirements

### Programming Language

- Python 3

### Libraries

The following Python libraries are required:

```text
gymnasium
numpy
matplotlib
````

Install the required packages using:

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

The experiment uses the **Taxi-v4** environment provided by
Gymnasium.

FrozenLake is a grid-world reinforcement learning environment in which the
agent moves across a frozen lake.

The environment contains:

* **Start state (S)** – The initial position of the agent.
* **Frozen states (F)** – Safe states where the agent can move.
* **Hole states (H)** – Dangerous states that terminate the episode.
* **Goal state (G)** – The destination the agent attempts to reach.

The environment uses a **500 x 6 Grid**, giving a total of:

```text
500 states
```

There are four possible actions:

| Action | Meaning |
| ------ | ------- |
| `0`    | South    |
| `1`    | North    |
| `2`    | East   |
| `3`    | West      |

The environment is created using:

```python
env = gym.make("Taxi-v4")

```


This makes the learning problem more challenging and allows Q-Learning to
learn from interaction with a stochastic environment.

---

## Theory

### Q-Learning

Q-Learning is a **model-free reinforcement learning control algorithm** that
learns the optimal action-value function directly.

The action-value function `Q(s,a)` represents the expected return obtained
when the agent takes action `a` in state `s` and subsequently follows the
best possible policy.

The Q-Learning update rule is:

```math
Q(S_t,A_t) \leftarrow Q(S_t,A_t) +
\alpha [R_{t+1} + \gamma \max_a Q(S_{t+1},a) - Q(S_t,A_t)]
```

Where:

| Symbol               | Meaning                                   |
| -------------------- | ----------------------------------------- |
| `S_t`                | Current state                             |
| `A_t`                | Current action                            |
| `R_{t+1}`            | Reward received after taking action `A_t` |
| `S_{t+1}`            | Next state                                |
| `α`                  | Learning rate                             |
| `γ`                  | Discount factor                           |
| `Q(s,a)`             | Action-value function                     |
| `max_a Q(S_{t+1},a)` | Maximum action value in the next state    |

### Learning Rate

The learning rate `α` determines how strongly newly obtained information
changes the existing Q-value.

A larger learning rate gives more importance to newly observed information.

In this implementation:

```text
α = 0.8
```

### Discount Factor

The discount factor `γ` determines how much importance is given to future
rewards.

In this implementation:

```text
γ = 0.95
```

A value close to `1` encourages the agent to consider future rewards.

### Q-Learning Target

For a non-terminal next state, the target is:

```math
R_{t+1} + \gamma \max_a Q(S_{t+1},a)
```

For a terminal state, there is no future state value, so the target becomes:

```math
R_{t+1}
```

---

## Epsilon-Greedy Action Selection

During training, the agent uses **epsilon-greedy action selection**.

With probability `ε`, the agent explores by selecting a random action.

With probability `1 − ε`, the agent exploits by selecting the action with
the highest Q-value.

```math
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
```

The initial exploration rate is:

```text
ε = 1.0
```

The minimum exploration rate is:

```text
ε_min = 0.01
```

The exploration rate is gradually reduced using:

```text
ε = max(ε_min, ε × ε_decay)
```

In this implementation:

```text
ε_decay = 0.995
```

This allows the agent to explore different actions during the early stages
of training and gradually exploit the learned Q-values.

---

## Algorithm

### Q-Learning Algorithm

1. Create the `Taxi-v4` environment.
2. Determine the number of states and actions.
3. Initialize the Q-table with zeros.
4. Set the learning rate `α`.
5. Set the discount factor `γ`.
6. Initialize the exploration rate `ε`.
7. Repeat for the specified number of episodes:

   * Reset the environment.
   * Obtain the initial state.
   * Select an action using the epsilon-greedy strategy.
   * Execute the action.
   * Observe the reward and next state.
   * Calculate the Q-Learning target.
   * Update the Q-value.
   * Move to the next state.
   * Continue until the episode terminates.
   * Store the total reward.
   * Reduce epsilon.
8. Calculate the state-value function from the Q-table.
9. Extract the greedy policy from the Q-table.
10. Display the final Q-table.
11. Display the estimated state-value function.
12. Display the learned policy.
13. Calculate the average reward over the last 1000 episodes.
14. Plot the learning curve.
15. Close the environment.

---

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
# -------------------------------------------------
# Create Taxi Environment
# -------------------------------------------------

env = gym.make("Taxi-v4")

n_states = env.observation_space.n
# 500 states
n_actions = env.action_space.n
# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------
num_episodes = 5000
max_steps = 200
learning_rate = 0.1
discount_factor = 0.99

epsilon = 1.0
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.001

rewards_per_episode = []

# ------------------------------------------------
# Initialize Q-table
# ------------------------------------------------
Q = np.zeros((n_states, n_actions))

# ------------------------------------------------
# Epsilon-Greedy Action Selection
# ------------------------------------------------
def choose_action(state, epsilon):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    return int(np.argmax(Q[state]))
# ------------------------------------------------
# Q-Learning Training Loop
# ------------------------------------------------
episode_rewards = []
epsilon = max_epsilon

for episode in range(num_episodes):
    state, _ = env.reset()
    total_reward = 0
    terminated = False
    truncated = False
    steps = 0

    while not (terminated or truncated) and steps < max_steps:
        # Select action using epsilon-greedy strategy
        action = choose_action(state, epsilon)

        # Take action in the environment
        next_state, reward, terminated, truncated, _ = env.step(action)

        # Calculate Q-Learning target
        if terminated:
            target = reward
        else:
            target = reward + discount_factor * np.max(Q[next_state])

        # Update Q-value
        Q[state, action] += learning_rate * (target - Q[state, action])

        # Move to next state
        state = next_state
        total_reward += reward
        steps += 1

    # Store total reward of the episode
    episode_rewards.append(total_reward)

    # Reduce exploration gradually (exponential decay)
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)

state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)
# ------------------------------------------------
# Display Functions (Taxi-v4: 500 states, 6 actions)
# ------------------------------------------------
action_symbols = {
    0: "S (South)",
    1: "N (North)",
    2: "E (East)",
    3: "W (West)",
    4: "P (Pickup)",
    5: "D (Dropoff)",
}

def print_value_summary(values, num_samples=10):
    print("\nEstimated State-Value Function V(s) (first 10 states):")
    for s in range(num_samples):
        row, col, pass_idx, dest_idx = env.unwrapped.decode(s)
        print(
            f"  State {s:3d} [row={row}, col={col}, pass={pass_idx}, dest={dest_idx}] "
            f"-> V(s) = {values[s]:.3f}"
        )

def print_policy_summary(policy, num_samples=10):
    print("Chiiradeep R")
    print("212224240028")
    print("\nLearned Policy (first 10 states):")
    for s in range(num_samples):
        row, col, pass_idx, dest_idx = env.unwrapped.decode(s)
        act = int(policy[s])
        print(
            f"  State {s:3d} [row={row}, col={col}, pass={pass_idx}, dest={dest_idx}] "
            f"-> Action {act}: {action_symbols[act]}"
        )
# ------------------------------------------------
# Output
# ------------------------------------------------
print("Chiiradeep R")
print("212224240028")
print("\nFinal Q-table shape:", Q.shape)
print("Sample Q-table rows (first 5 states):\n", np.round(Q[:5], 3))

print_value_summary(state_values)
print_policy_summary(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", round(float(average_reward), 3))
# ------------------------------------------------
# Plot Learning Curve
# ------------------------------------------------
window = 100
moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(range(window - 1, num_episodes), moving_average, linewidth=2, label=f"{window}-Episode Moving Average")
plt.axhline(y=8, linestyle="--", alpha=0.7, label="Near-Optimal (~8.0)")
print("Chiiradeep R")
print("212224240028")
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - Taxi-v4")
plt.legend()
plt.grid(True)
plt.show()

env.close()
```

---

## Output

### Final Q-table:

<img width="610" height="231" alt="image" src="https://github.com/user-attachments/assets/4f1ac5e7-7ee0-4bcb-9a07-d87d091a502c" />




### Estimated State-Value Function:

<img width="737" height="299" alt="image" src="https://github.com/user-attachments/assets/0348b8bb-625e-4a99-b3ed-2fe7c2258e3e" />



### Learned Policy:

<img width="883" height="311" alt="image" src="https://github.com/user-attachments/assets/f15cc45e-0324-4cbd-935c-4f586fa62a4f" />


### Average reward over last 1000 episodes: ...

<img width="562" height="49" alt="image" src="https://github.com/user-attachments/assets/7a0f7c88-0f9a-4009-b13b-095e28e0dd5e" />


### Plot Learning curve:

<img width="1208" height="688" alt="image" src="https://github.com/user-attachments/assets/82997c9d-ab09-487a-9ef0-b3474fedc7f2" />



### Result

The Q-Learning algorithm was successfully implemented in FrozenLake-v1, learning Q-values through repeated interaction using Q-table updates and an epsilon-greedy strategy.
The learned Q-table produced the state-value function and greedy policy, while the learning curve and final average reward were used to evaluate performance.

### Inference

The experiment demonstrates that Q-Learning is a model-free control algorithm that learns a suitable policy through trial and error without requiring a predefined environment model.
Through exploration and exploitation, the agent improves its Q-values and learns to reach the goal while avoiding holes in the stochastic FrozenLake environment.
