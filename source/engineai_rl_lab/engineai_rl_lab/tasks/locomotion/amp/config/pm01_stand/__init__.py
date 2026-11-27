"""Isolated stationary-standing foundation, retaining the accepted running ABI."""
import gymnasium as gym

for name,env in [('AMP-Stand-Run-Turn-Flat-PM01-v1','PM01StandRunEnvCfg'),
                 ('AMP-Stand-Flat-PM01-v1','PM01StandOnlyEnvCfg'),
                 ('AMP-Stand-Run-Regression-Flat-PM01-v1','PM01StandRunRegressionEnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.flat_amp_env_cfg:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.amp_ppo_cfg:PM01StandRunnerCfg'})

for name,env in [('AMP-Stand-Run-Turn-Flat-PM01-v2','PM01ConstrainedStandRunEnvCfg'),
                 ('AMP-Stand-Flat-PM01-v2','PM01ConstrainedStandOnlyEnvCfg'),
                 ('AMP-Stand-Run-Regression-Flat-PM01-v2','PM01ConstrainedStandRunRegressionEnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.flat_amp_env_cfg:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.amp_ppo_cfg:PM01ConstrainedStandRunnerCfg'})
