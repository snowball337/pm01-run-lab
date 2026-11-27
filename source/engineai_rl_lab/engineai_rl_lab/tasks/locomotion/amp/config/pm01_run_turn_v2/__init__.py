"""Validated frame-major conditional AMP tasks; v1 remains an archived comparison."""
import gymnasium as gym

for task, env, runner in [
    ('AMP-Run-Turn-Natural-Symmetric-Flat-PM01-v2','PM01RunTurnV2EnvCfg','PM01RunTurnV2RunnerCfg'),
    ('AMP-Run-Turn-Repair-Straight-Flat-PM01-v2','PM01RunTurnV2StraightEnvCfg','PM01RunTurnV2StraightRunnerCfg'),
]:
    gym.register(id=task,entry_point=f'{__name__}.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.flat_amp_env_cfg:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.amp_ppo_cfg:{runner}'})
