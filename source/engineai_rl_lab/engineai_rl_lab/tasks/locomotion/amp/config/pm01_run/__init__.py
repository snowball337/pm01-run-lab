import gymnasium as gym

from . import agents

gym.register(
    id="AMP-Run-Flat-PM01-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_amp_env_cfg:PM01RunAMPFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.amp_ppo_cfg:PM01RunFlatAMPPPORunnerCfg",
    },
)

gym.register(
    id="AMP-Run-Heading-Flat-PM01-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_amp_env_cfg:PM01RunHeadingAMPFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.amp_ppo_cfg:PM01RunHeadingFlatAMPPPORunnerCfg",
    },
)

gym.register(
    id="AMP-Run-Heading-Natural-Flat-PM01-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.flat_amp_env_cfg:PM01RunHeadingNaturalSwingAMPFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.amp_ppo_cfg:PM01RunHeadingNaturalSwingFlatAMPPPORunnerCfg"
        ),
    },
)

gym.register(
    id="AMP-Run-Heading-Natural-Balanced-Flat-PM01-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.flat_amp_env_cfg:PM01RunHeadingNaturalSwingAMPFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.amp_ppo_cfg:PM01RunHeadingNaturalBalancedFlatAMPPPORunnerCfg"
        ),
    },
)

gym.register(
    id="AMP-Run-Heading-Natural-Symmetric-Flat-PM01-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.flat_amp_env_cfg:PM01RunHeadingNaturalSwingAMPFlatEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.amp_ppo_cfg:PM01RunHeadingNaturalSymmetricFlatAMPPPORunnerCfg"
        ),
    },
)
