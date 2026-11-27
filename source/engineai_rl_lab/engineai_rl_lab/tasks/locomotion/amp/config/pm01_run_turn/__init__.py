"""Isolated forward-running and bidirectional-turning PM01 task."""
import gymnasium as gym

gym.register(
    id="AMP-Run-Turn-Natural-Symmetric-Flat-PM01-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_amp_env_cfg:PM01RunTurnAMPFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.amp_ppo_cfg:PM01RunTurnFlatAMPPPORunnerCfg",
    },
)
