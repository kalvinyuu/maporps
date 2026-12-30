---
license: mit
title: LAS
tags:
  - las
  - reinforcement-learning
  - mappo
  - code-synthesis
  - agents
---

# LAS model weights

Released policy weights for **LAS** (checked work harness + research RL stack).
Both the harness code and these weights are **MIT licensed** (shopG41
contributors).

The weights are compact JSON artifacts written by the LAS trainers, not
Hugging Face `transformers` checkpoints. Each file holds its own network config
and parameters:

- `policy.json` — factorized heuristic-teacher BC actor (RPS arena)
- `mappo_policy.json` — risk-aware MAPPO shared actor + centralized critic
- `market_ppo.json`, `market_breakout_ppo.json` — commodity PPO policies
- `stock_momentum_policy*.json` — stock momentum rankers
- `homeo` / `pacing` / `scheduler` / `betting` / `real_mappo` — other LAS envs

Load them from the harness via the matching `LAS_STACK/casa/*.py` script or copy the
file you need into `ai/las/weights/` in the repository.

- Code & harness: <https://www.npmjs.com/package/@shopg41/las> ·
  <https://pypi.org/project/las-harness/>
- Dashboard demo Space: <https://huggingface.co/spaces/shopg41/las-dashboard>

## License

MIT — see [LICENSE](LICENSE).
