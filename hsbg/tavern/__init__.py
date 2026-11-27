"""PPO on AutoTavern's TavernGym simulator (https://github.com/MCG-NJU/AutoTavern).

TavernGym is a Rust Battlegrounds engine with the full card pool. This package
adapts it to the project's PPO code:

* ``nets``: actor and critic that read TavernGym observations (numeric
  features plus card ids, which go through a learned card embedding);
* ``rollout``: collects one PPO batch from ``taverngym.BatchEnv``, with the
  learner in one seat and scripted bots or frozen snapshots in the others.

The PPO update itself is ``hsbg.ppo.update_ppo``, unchanged.
"""
