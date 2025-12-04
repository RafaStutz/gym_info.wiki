# Instructions: CartPole entropy example

This notebook shows how to train a simple policy on `CartPole-v1` and use `gym_info` to track **state** and **action** entropies over episodes.

---

## 1. Prerequisites

You need:

- Python environment with Jupyter (Notebook or JupyterLab).
- Packages:
  - `gymnasium`
  - `gym_info`
  - `numpy`
  - `matplotlib`

In the **first cell** of the notebook, install `gym_info` (and, if needed, Gymnasium):

!pip install gym_info gymnasium matplotlib

---

## 2. Imports and environment setup

In the second cell, import the libraries and create the wrapped environment.

- Imports:

```bash
import gymnasium as gym
import gym_info as gi
import numpy as np
import matplotlib.pyplot as plt
```

- Environment:

```bash
env = gym.make("CartPole-v1")
env = gi.attach(env, preset="classic_control", run_id="cartpole-demo")
```

- Extract dimensions:

```bash
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n
```

This prepares `gym_info` to log all transitions during training.

---

## 3. Policy and helpers

In the next cell, the notebook:

- Defines a **linear policy** with weights `w` (a NumPy vector) and a small bias `b`.
- Uses a logistic function to turn `state @ w + b` into a probability of taking action `1`.
- Provides:

  - A function to **sample an action** given a state and the current weights.
  - A function `grad_logp(state, action)` that returns the gradient of the log-policy with respect to `w` for actions `{0, 1}`.

These pieces form a minimal REINFORCE-style policy gradient agent.

---

## 4. Running episodes and training

The notebook defines a function `run_episode(train: bool = True)` that:

1. Resets the environment and collects one full episode:
   - At each step, samples an action from the current policy.
   - Calls `env.step(action)` and stores rewards and gradients.
2. If `train=True`, applies a simple policy gradient update to `w` at the end of the episode.
3. Returns the total return of that episode.

Then a loop such as:

```bash
for ep in range(1, n_episodes + 1):
    G = run_episode(train=True)
    # optionally print progress
``` 
runs around 200 training episodes, printing the return every 50 episodes so you can see learning progress.

---

## 5. Computing and visualizing entropies

After training:

1. Build a summary:
```bash
summary = gi.summary(env)
```
2. Print a text table:
```bash
gi.print_table(summary)
```
3. Plot per-episode entropies:
```bash
fig = gi.plot_entropies(env)
plt.tight_layout()
plt.show()
```
The plot typically shows three curves over episodes:

- `H(S)` – entropy of visited states.
- `H(A)` – entropy of the marginal action distribution.
- `H(A|S)` – entropy of the action given the state.

