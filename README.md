# OBELIX: Deep Reinforcement Learning for a Warehouse Robot

> CS780 (Deep Reinforcement Learning) Capstone Project, IIT Kanpur · Prof. Ashutosh Modi · Jan–Apr 2026

This project trains **OBELIX**, a simulated box-pushing robot, with reinforcement learning. It revisits Mahadevan & Connell's 1991 OBELIX robot, one of the earliest demonstrations of RL on real hardware. The robot must **find, attach to, and push a box** to the arena boundary, using only 18 binary sensor bits. The box may be static, blinking, or moving.

I implemented and benchmarked six RL algorithms, progressing from tabular methods to recurrent PPO. I extended PPO with temporal memory and reward shaping to handle partial observability and sparse rewards.

**Demo video:** _add link_ · **Report:** _add link_

---

## The Environment

| Property | Details |
|---|---|
| Arena | 500 × 500 px, 2D top-down, optional wall obstacle with a gap |
| Actions (5, discrete) | `L45`, `L22`, `FW`, `R22`, `R45` (rotate ±45° / ±22.5°, or move forward) |
| Observation (18 bits) | 8 sonars × 2 bits (near/far), 1 IR bit (box directly ahead), 1 stuck bit |
| Rewards | −1 per step · −200 when stuck · +100 first attachment · +2000 box reaches boundary |
| Episode length | Up to 2,000 steps |

**Difficulty levels**
1. **Static box**: fixed random position.
2. **Blinking box**: visible for 30–60 steps, invisible for 10–30 steps.
3. **Moving + blinking box**: the box can move while invisible.

**Why it's hard: it's a POMDP**
- **Limited range:** the robot usually starts with no sensor readings.
- **Perceptual aliasing:** the box and walls look identical to the sensors.
- **No attachment bit:** the robot must infer whether it is holding the box.
- **Sparse reward:** the large positive reward only comes at task completion, while wall penalties are frequent and immediate.

---

## Algorithms Implemented

Each algorithm was chosen to address a limitation observed in the previous one:

| # | Algorithm | Motivation |
|---|---|---|
| 1 | **DDQN** | Standard baseline for discrete actions; removes DQN's overestimation bias |
| 2 | **D3QN** (Dueling Double DQN) | Separates V(s) and A(s,a), which helps when many actions have similar values |
| 3 | **Tabular Q(λ)** | Fast, exact updates; eligibility traces propagate sparse rewards back through the trajectory |
| 4 | **SARSA(λ) + weighted Hamming distance** | On-policy learning; unseen states inherit Q-values from similar known states (from the original OBELIX paper) |
| 5 | **REINFORCE** | Optimises the policy directly, which handles stochasticity better |
| 6 | **PPO + GRU** | Clipped, stable updates plus recurrent memory to track a blinking box |

**PPO extensions**
- **GRU temporal memory** (hidden size 64) to remember the box after it disappears.
- **Anti-spin penalty:** −800 after 8 consecutive turns without moving forward.
- **Anti-stuck abort:** −1000 and episode termination after 50 consecutive stuck frames.
- **Subsumption variant:** separate Finder / Pusher / Unwedger PPO modules switched by a finite-state machine, each with its own dense reward.

**PPO configuration:** 500 training episodes · 2,000-step horizon · Adam (lr = 1e-3) · γ = 0.99 · clip ε = 0.2 · 4 epochs per update · entropy coefficient 0.05 · trained on Level 3 with walls · CPU (4 threads)

---

## Results

| Phase | Model | Evaluation reward |
|---|---|---|
| Development | Q(λ) | −1990.9 |
| Development | REINFORCE | −1981.2 |
| Development | PPO | **−1515.1** |
| Test | PPO | −1828.4 |

PPO with reward shaping improved evaluation reward by **~475 points** over tabular Q(λ) in the development phase.

Final Codabench leaderboard rank (test phase): **62**

---

## Key Insights

- **Discounting vs sparse rewards:** with γ = 0.99 the agent effectively plans ~100 steps ahead. A +2000 reward 1,000 steps away is discounted to ≈ 0.09, while a −200 wall hit is immediate. Reward shaping is essential to make progress towards the goal visible to the agent.
- **Memory matters in a POMDP:** the GRU let the agent keep track of a briefly hidden box in Level 2, which a feedforward policy cannot do.
- **Penalty design shapes behaviour:** large collision penalties push agents towards conservative behaviour. The anti-spin and anti-stuck terms counteract this.
- **Generalisation in tabular methods:** weighted Hamming distance gives unseen states a sensible starting value instead of zero.

---

## Future Work

- **Intrinsic curiosity / count-based exploration bonuses** to reward visiting new areas
- **Curriculum learning:** Level 1 → 3, introducing walls later
- **Potential-based reward shaping** and a softer collision penalty
- **Continuous action spaces** for smoother steering towards a moving target

---

## Running the Code

```bash
# install dependencies
pip install -r requirements.txt

# train an agent
python agent.py

# play the environment manually
python manual_play.py
```
_Update the commands to match the repository's actual scripts and arguments._

---

## Reference

S. Mahadevan and J. Connell, "Automatic programming of behavior-based robots using reinforcement learning," *Proceedings of AAAI-91*, Boston, 1991.

R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*.
