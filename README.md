# PPO-Clip from First Principles

A from-scratch implementation of PPO with a clipped surrogate objective in PyTorch, with no RL libraries, trained to swing up and balance a pendulum (Gymnasium `Pendulum-v1`).

![Pendulum swing-up](docs/pendulum.gif)
<!-- Add a GIF from pendulum_videos/ -->

## What's implemented

- **Actor-critic:** Gaussian policy with a learned, state-independent log standard deviation; separate value network.
- **Generalized Advantage Estimation (GAE):** computed by hand, distinguishing termination from time-limit truncation so truncated episodes bootstrap from the critic instead of being treated as terminal.
- **Clipped surrogate objective:** policy loss with ratio clipping (ε = 0.2), plus value loss and entropy bonus (coefficients 0.5 and 0.005).
- **Diagnostics:** analytic KL divergence between old and new Gaussian policies, tracked per update.
- **Training setup:** 16 vectorized environments, 128-step rollouts, 5 epochs per update, reward scaling.

## Results

Validation return improves from about −1,000 at the start of training to about −130 to −170 after 1,000 iterations; the trained policy swings the pendulum up and holds it upright.

<!-- Add the return and KL plots -->

## Running

Open `PPOClip.ipynb` (Colab or local Jupyter with `gymnasium`, `torch`, `matplotlib`) and run all cells.
