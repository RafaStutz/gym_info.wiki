# Use Cases

This page describes typical **successful** and **problematic** scenarios for `gym_info`.

The goal is to:
- capture the **creator’s intention**,
- guide the **user’s interpretation**, and
- help **future contributors** decide how and when to extend the library.

---

## Successful

### Use case 1: Researcher measuring exploration of a new policy

**Actor:** RL researcher comfortable with Python and Gymnasium.

**Precondition:**  
Already has a training script for a policy on `CartPole-v1` and wants to quantify exploration.

**Steps:**

- Installs `gym_info`:

  ```bash
  pip install gym_info
  ```

- Wraps the environment:
 
  ```bash
  import gymnasium as gym
  import gym_info as gi

  env = gym.make("CartPole-v1")
  env = gi.attach(env, preset="classic_control", run_id="new-policy-exp")

  ```
- Runs the existing training / evaluation loop unchanged (same policy code).
- After the run, calls:

 ```bash
  summary = gi.summary(env)
  gi.print_table(summary)
  gi.plot_entropies(summary)

  ```

**Termination**:
The researcher uses the state/action entropy metrics and plots to reason about how exploratory the policy is and to document this in experiments or papers.

### Use case 2: Student comparing random vs trained agent

**Actor**: Student with basic programming and introductory RL.

**Precondition**:
Has Python and Gymnasium; wants an intuitive view of how a trained agent differs from a random policy on a classic control task.

**Steps**:

- Installs gym_info and runs one of the example scripts to see usage.

- Creates a small script or notebook that:

- Runs N episodes with a random policy and N with a trained policy.

- For each run:
```bash
env = gym.make("CartPole-v1")
env = gi.attach(env, preset="classic_control", run_id="random-vs-trained")
```

- Calls entropies_per_episode(env) or episode_entropy_dataframe(env) and uses gi.plot_entropies(summary).

**Termination**:
The student visualizes per-episode entropies and understands that the trained policy has a different exploration pattern than the random one, using this in reports or presentations.

## Problematic

### Use case 3: Practitioner using gym_info on pixel-based environments

**Actor**: RL practitioner experienced with deep RL, but not with discretization pitfalls.

**Precondition**:
Wants entropy diagnostics on an Atari-like environment with image observations and assumes defaults are fine.

**Steps**:

- Wraps a pixel environment with a classic-control preset:

```bash
env = gym.make("PongNoFrameskip-v4")
env = gi.attach(env, preset="classic_control", run_id="pong-exp")

```

- Runs several episodes, then calls summary and print_table.

- Observes extremely large or unstable entropy values, or hits performance / memory issues due to naive binning of high-dimensional observations.

- Still tries to interpret these entropies as meaningful.

**Termination**:
The program runs, but metrics are misleading or very expensive because the preset and histogram-based discretization were not designed for high-dimensional pixels.

**Issues**:

- gym_info is currently intended for low-dimensional observation spaces.

- Documentation must clearly warn about pixel-based environments.

- Future evolution might add encoders or explicit checks that refuse unsupported observation shapes.

### Use case 4: User expecting gym_info to optimize exploration

**Actor**: User used to high-level RL libraries and expecting a “training framework”.

**Precondition**:
Installs gym_info thinking it will automatically add entropy bonuses and improve exploration.

**Steps**:

- Wraps an environment and looks for functions that modify the reward or learning algorithm.

- Calls gi.entropies(env) or gi.summary(env) inside the training loop as if these were cheap online signals.

- Notices training becomes slower and agent behavior does not change, because gym_info only observes trajectories.

**Termination**:
The user is confused: they expected policy improvement, but only obtained offline diagnostics and extra overhead.

**Issues**:

- gym_info is diagnostic, not an RL algorithm or exploration library (at the moment).

- Documentation should stress that entropies are computed after collecting trajectories.

- Future contributors might build separate utilities for using entropy as a training signal, but these should be clearly separated from the core logging/reporting functionality.