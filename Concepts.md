# Concepts

This page gives a short introduction to **Shannon entropy** and how it appears in the context of **states** and **actions** in reinforcement learning, as measured by `gym_info`.

---

## What is Shannon entropy?

Let `X` be a discrete random variable with possible outcomes `x` in a finite set `X` and probabilities  
`p(x) = P(X = x)`.  
The **Shannon entropy** of `X` is

`H(X) = - sum_x p(x) * log2 p(x)`

where `log2` is the base-2 logarithm (entropy in **bits**).

Intuitively, entropy is the **average uncertainty** of the outcome of `X`: high entropy means the outcome is hard to predict; low entropy means it is almost deterministic.

---

## Basic properties

Some key properties of Shannon entropy:

- **Non-negativity**  
  `H(X) >= 0`.

- **Maximum for the uniform distribution**  
  If `X` has `n` possible outcomes and is uniform (`p(x) = 1/n` for all `x`), then  
  `H(X) = log2 n`, which is the maximum possible entropy on that space.

- **Invariance under relabeling**  
  If we just rename the outcomes (e.g., `0,1,2` -> `A,B,C`) but keep the same probabilities, entropy does not change.

- **Chain rule (joint and conditional entropy)**  
  For two random variables `X` and `Y`:
  - `H(X, Y) = H(X) + H(Y | X)`
  - `H(X, Y) = H(Y) + H(X | Y)`

  where `H(Y | X)` is the **conditional entropy**, the average entropy of `Y` once we know `X`.

---

## How we estimate entropy in practice

In real data we do not know the true probabilities `p(x)`.  
`gym_info` uses a simple **histogram-based (plug-in) estimator**:

1. **Discretize**  
   Continuous observations and actions are mapped to a finite number of **bins**. Each bin is treated as one discrete outcome.

2. **Count**  
   For a trajectory of length `N`, count how many times each bin `x` appears: `c(x)`.

3. **Empirical probability**  
   `p_hat(x) = c(x) / N`.

4. **Plug-in entropy**  
   `H_hat(X) = - sum_x p_hat(x) * log2 p_hat(x)`.

This estimator is easy to understand and inspect, but its quality depends on:
- the binning choice,
- the amount of data (few samples give noisy estimates),
- the dimensionality of the state/action representation.

`gym_info` is designed mainly for low-dimensional settings where histograms are still reasonable.

---

## Entropy of states and actions in RL

In reinforcement learning we observe a sequence:

`(s0, a0, s1, a1, ...)`

where `s_t` is the state at time `t` and `a_t` is the chosen action.  
We treat:

- `S` = random variable of visited states,  
- `A` = random variable of chosen actions,  
- `(S, A)` = their joint distribution.

Using the discretized trajectory, `gym_info` estimates:

- **State entropy**

  `H(S) = - sum_s p(s) * log2 p(s)`

  Measures how diverse the visited states are.  
  - High `H(S)`: the agent visits many different regions.
  - Low `H(S)`: trajectories stay in a small region.

- **Action entropy**

  `H(A) = - sum_a p(a) * log2 p(a)`

  Measures how stochastic the overall action selection is.  
  - High `H(A)`: many actions are used frequently.  
  - Low `H(A)`: behavior is close to deterministic.

- **Conditional action entropy (action given state)**

  `H(A | S)` = average (over states) of the entropy of `A` when `S` is fixed.

  - Low `H(A | S)`: the policy is almost deterministic once we know the state.  
  - High `H(A | S)`: even given the state, actions remain random.

`gym_info` computes these quantities both at **run level** (over all steps) and **per episode**, allowing users to track how exploration and policy randomness evolve over time.
