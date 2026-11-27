"""Separate phase-2 tasks; phase-1 and accepted run/turn registrations stay unchanged."""
import gymnasium as gym

for name,env in [('AMP-Stop-Stand-Run-Turn-Flat-PM01-v1','PM01StopEnvCfg'),
                 ('AMP-Stop-Flat-PM01-v1','PM01StopOnlyEnvCfg'),
                 ('AMP-Stop-Stand-Regression-Flat-PM01-v1','PM01StopStandRegressionEnvCfg'),
                 ('AMP-Stop-Run-Regression-Flat-PM01-v1','PM01StopRunRegressionEnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.flat_amp_env_cfg:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.agents.amp_ppo_cfg:PM01StopRunnerCfg'})

for name,env in [('AMP-Stop-Stand-Run-Turn-Flat-PM01-v2','PM01StopV2EnvCfg'),
                 ('AMP-Stop-Flat-PM01-v2','PM01StopV2OnlyEnvCfg'),
                 ('AMP-Stop-Stand-Regression-Flat-PM01-v2','PM01StopV2StandRegressionEnvCfg'),
                 ('AMP-Stop-Run-Regression-Flat-PM01-v2','PM01StopV2RunRegressionEnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v2:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.config_v2:PM01StopV2RunnerCfg'})

for name,env in [('AMP-Stop-Stand-Run-Turn-Flat-PM01-v3','PM01StopV3EnvCfg'),
                 ('AMP-Stop-Flat-PM01-v3','PM01StopV3OnlyEnvCfg'),
                 ('AMP-Stop-Stand-Regression-Flat-PM01-v3','PM01StopV3StandRegressionEnvCfg'),
                 ('AMP-Stop-Run-Regression-Flat-PM01-v3','PM01StopV3RunRegressionEnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v3:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.config_v3:PM01StopV3RunnerCfg'})

for name,env in [('AMP-Stop-Stand-Run-Turn-Flat-PM01-v4','PM01StopV4EnvCfg'),
                 ('AMP-Stop-Flat-PM01-v4','PM01StopV4OnlyEnvCfg'),
                 ('AMP-Stop-Stand-Regression-Flat-PM01-v4','PM01StopV4StandRegressionEnvCfg'),
                 ('AMP-Stop-Run-Regression-Flat-PM01-v4','PM01StopV4RunRegressionEnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v4:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.config_v4:PM01StopV4RunnerCfg'})

for name,env,entry in [('AMP-Stop-Tail-Run-Turn-Flat-PM01-v5','PM01TailV5EnvCfg','tail_env:PM01TailEnv'),
                       ('AMP-Stop-Tail-Flat-PM01-v5','PM01TailV5OnlyEnvCfg','tail_env:PM01TailEnv'),
                       ('AMP-Stop-Full-Flat-PM01-v5','PM01FullStopV5EnvCfg',None)]:
    point=f'{__name__}.{entry}' if entry else 'engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'
    gym.register(id=name,entry_point=point,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v5:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.config_v5:PM01TailV5RunnerCfg'})

for name,env in [('AMP-Stop-Stand-Regression-Flat-PM01-v5','PM01StandRegressionV5EnvCfg'),
                 ('AMP-Stop-Run-Regression-Flat-PM01-v5','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=name,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v5:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.config_v5:PM01TailV5RunnerCfg'})

for name,env,entry in [('AMP-Stop-Tail-Run-Turn-Flat-PM01-v6','PM01TailV5EnvCfg','tail_env:PM01TailEnv'),
                       ('AMP-Stop-Tail-Flat-PM01-v6','PM01TailV5OnlyEnvCfg','tail_env:PM01TailEnv'),
                       ('AMP-Stop-Full-Flat-PM01-v6','PM01FullStopV5EnvCfg',None),
                       ('AMP-Stop-Stand-Regression-Flat-PM01-v6','PM01StandRegressionV5EnvCfg',None),
                       ('AMP-Stop-Run-Regression-Flat-PM01-v6','PM01RunRegressionV5EnvCfg',None)]:
    point=f'{__name__}.{entry}' if entry else 'engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'
    gym.register(id=name,entry_point=point,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v5:{env}',
                'rsl_rl_cfg_entry_point':f'{__name__}.config_v6:PM01GatedV6RunnerCfg'})

# Explicitly scaled low-speed capture objective, old task IDs preserved.
for _task,_env in [
    ('AMP-Stop-Full-Flat-PM01-v7','PM01CaptureV7EnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v7','PM01StandRegressionV5EnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v7','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v7:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v7:PM01CaptureV7RunnerCfg'})

for _task,_env in [
    ('AMP-Stop-Full-Flat-PM01-v8','PM01CaptureV8EnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v8','PM01StandRegressionV5EnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v8','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v8:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v8:PM01CaptureV8RunnerCfg'})

for _task,_env in [
    ('AMP-Stop-Full-Flat-PM01-v9','PM01CaptureV9EnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v9','PM01StandRegressionV5EnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v9','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v9:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v9:PM01CaptureV9RunnerCfg'})

for _task,_env in [
    ('AMP-Stop-Full-Flat-PM01-v10','PM01CaptureV10EnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v10','PM01StandRegressionV5EnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v10','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v10:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v10:PM01CaptureV10RunnerCfg'})

for _task,_env in [
    ('AMP-Stop-Full-Flat-PM01-v11','PM01CaptureV11EnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v11','PM01StandRegressionV5EnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v11','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v11:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v11:PM01CaptureV11RunnerCfg'})

gym.register(id='AMP-Stop-Full-Flat-PM01-v12',entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.config_v12:PM01CaptureV12EnvCfg','rsl_rl_cfg_entry_point':f'{__name__}.config_v12:PM01CaptureV12RunnerCfg'})

for _task,_env in [('AMP-Stop-Stand-Regression-Flat-PM01-v12','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v12','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v12:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v12:PM01CaptureV12RunnerCfg'})

gym.register(id='AMP-Stop-Full-Flat-PM01-v13',entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.config_v13:PM01CaptureV13EnvCfg','rsl_rl_cfg_entry_point':f'{__name__}.config_v13:PM01CaptureV13RunnerCfg'})

for _task,_env in [('AMP-Stop-Full-Flat-PM01-v14','PM01CaptureV14EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v14','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v14','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v14:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v14:PM01CaptureV14RunnerCfg'})

for _task,_env in [('AMP-Stop-Full-Flat-PM01-v15','PM01CaptureV15EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v15','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v15','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v15:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v15:PM01CaptureV15RunnerCfg'})

# Frozen capture core with bounded moving-only correction, independent task IDs.
for _task,_env in [('AMP-Stop-Full-Flat-PM01-v16','PM01CaptureV16EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v16','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v16','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v16:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v16:PM01CaptureV16RunnerCfg'})

# Recovery correction remains available at zero command when proprioception calls for balance.
for _task,_env in [('AMP-Stop-Full-Flat-PM01-v17','PM01CaptureV17EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v17','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v17','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v17:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v17:PM01CaptureV17RunnerCfg'})

# Reference penalties monitor only controllable action changes against the selected source.
for _task,_env in [('AMP-Stop-Full-Flat-PM01-v18','PM01CaptureV18EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v18','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v18','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v18:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v18:PM01CaptureV18RunnerCfg'})

# Direct existing-observation residual and incremental-only symmetry.
for _task,_env in [('AMP-Stop-Full-Flat-PM01-v19','PM01CaptureV19EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v19','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v19','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v19:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v19:PM01CaptureV19RunnerCfg'})

# Freeze a selected complete capture controller and learn bounded steering only.
for _task,_env in [('AMP-Stop-Full-Flat-PM01-v20','PM01CaptureV20EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v20','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v20','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v20:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v20:PM01CaptureV20RunnerCfg'})

# Authority-aware optimizer skip and bounded per-rollout steering updates.
for _task,_env in [('AMP-Stop-Full-Flat-PM01-v21','PM01CaptureV21EnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v21','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v21','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v21:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v21:PM01CaptureV21RunnerCfg'})

# Full low-speed skill learning with an immutable accepted high-speed bank.
for _task,_env in [('AMP-Stop-Mixed-Flat-PM01-v22','PM01FullLowMixedEnvCfg'),('AMP-Stop-Full-Flat-PM01-v22','PM01FullLowOnlyEnvCfg'),('AMP-Stop-Stand-Regression-Flat-PM01-v22','PM01StandRegressionV5EnvCfg'),('AMP-Stop-Run-Regression-Flat-PM01-v22','PM01RunRegressionV5EnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v22:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v22:PM01FullLowRunnerCfg'})

# Actual late-stop arrival curriculum; isolated from full-rollout qualification.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v23','PM01CaptureRSIEnvCfg',f'{__name__}.capture_env_v23:PM01CaptureRSIEnv'),
    ('AMP-Stop-Full-Flat-PM01-v23','PM01FullLowOnlyEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v23','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v23','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v23:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v23:PM01CaptureRSIRunnerCfg'})

# Same deterministic mean, explicit low-speed learning variance for capture.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v24','PM01CaptureRSIEnvCfg',f'{__name__}.capture_env_v23:PM01CaptureRSIEnv'),
    ('AMP-Stop-Full-Flat-PM01-v24','PM01FullLowOnlyEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v24','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v24','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v24:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v24:PM01CaptureExplorationRunnerCfg'})

# Dense measured-velocity capture objective; running and old task IDs unchanged.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v25','PM01TerminalVelocityRSIEnvCfg',f'{__name__}.capture_env_v23:PM01CaptureRSIEnv'),
    ('AMP-Stop-Full-Flat-PM01-v25','PM01TerminalVelocityFullEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v25','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v25','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v25:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v25:PM01TerminalVelocityRunnerCfg'})

# RSI includes actual actuator command FIFO and per-environment time lags.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v26','PM01DelayCaptureEnvCfg',f'{__name__}.capture_env_v26:PM01DelayCaptureEnv'),
    ('AMP-Stop-Full-Flat-PM01-v26','PM01FullLowOnlyEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v26','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v26','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v26:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v26:PM01DelayCaptureRunnerCfg'})

# Train-only critic gets existing stop context; actor and SDK ABI unchanged.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v27','PM01DelayCaptureEnvCfg',f'{__name__}.capture_env_v26:PM01DelayCaptureEnv'),
    ('AMP-Stop-Full-Flat-PM01-v27','PM01FullLowOnlyEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v27','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v27','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v27:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v27:PM01ContextCriticRunnerCfg'})

# Restore RSI objective phase/anchor while preserving new-window metric means.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v28','PM01PhaseCaptureEnvCfg',f'{__name__}.capture_env_v28:PM01PhaseCaptureEnv'),
    ('AMP-Stop-Full-Flat-PM01-v28','PM01PhaseFullEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v28','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v28','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v28:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v28:PM01PhaseCaptureRunnerCfg'})

# Existing observations only: calibrated frozen velocity estimate, mild low-speed authority.
for _task,_env,_impl in [
    ('AMP-Stop-Capture-RSI-Flat-PM01-v29','PM01PhaseCaptureEnvCfg',f'{__name__}.capture_env_v28:PM01PhaseCaptureEnv'),
    ('AMP-Stop-Full-Flat-PM01-v29','PM01PhaseFullEnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v29','PM01StandRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v29','PM01RunRegressionV5EnvCfg','engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env')]:
    gym.register(id=_task,entry_point=_impl,disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v29:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v29:PM01EstimatedMotionRunnerCfg'})

# Terminal foot-stagger soft shaping, isolated from accepted and previous tasks.
for _task,_env in [
    ('AMP-Stop-Full-Flat-PM01-v30','PM01TerminalStaggerFullEnvCfg'),
    ('AMP-Stop-Stand-Run-Turn-Flat-PM01-v30','PM01TerminalStaggerMixedEnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v30','PM01TerminalStaggerStandEnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v30','PM01TerminalStaggerRunEnvCfg')]:
    gym.register(id=_task,entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env',disable_env_checker=True,
        kwargs={'env_cfg_entry_point':f'{__name__}.config_v30:{_env}','rsl_rl_cfg_entry_point':f'{__name__}.config_v30:PM01TerminalStaggerRunnerCfg'})

gym.register(id='AMP-Stop-Capture-RSI-Flat-PM01-v30',entry_point=f'{__name__}.capture_env_v30:PM01TerminalStaggerCaptureEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.config_v30:PM01TerminalStaggerRSIEnvCfg','rsl_rl_cfg_entry_point':f'{__name__}.config_v30:PM01TerminalStaggerRunnerCfg'})

# Explicit lower-body terminal posture groups; previous task configurations are unchanged.
for _task, _env in [
    ('AMP-Stop-Full-Flat-PM01-v31', 'PM01LowerBodyFullEnvCfg'),
    ('AMP-Stop-Stand-Run-Turn-Flat-PM01-v31', 'PM01LowerBodyMixedEnvCfg'),
    ('AMP-Stop-Control-Flat-PM01-v31', 'PM01LowerBodyControlEnvCfg'),
    ('AMP-Stop-Stand-Regression-Flat-PM01-v31', 'PM01LowerBodyStandEnvCfg'),
    ('AMP-Stop-Run-Regression-Flat-PM01-v31', 'PM01LowerBodyRunEnvCfg')]:
    gym.register(id=_task, entry_point='engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.env:PM01RunTurnV2Env', disable_env_checker=True,
        kwargs={'env_cfg_entry_point': f'{__name__}.config_v31:{_env}', 'rsl_rl_cfg_entry_point': f'{__name__}.config_v31:PM01LowerBodyRunnerCfg'})

gym.register(id='AMP-Stop-Capture-RSI-Flat-PM01-v31',entry_point=f'{__name__}.capture_env_v31:PM01LowerBodyCaptureEnv',disable_env_checker=True,
    kwargs={'env_cfg_entry_point':f'{__name__}.config_v31:PM01LowerBodyRSIEnvCfg','rsl_rl_cfg_entry_point':f'{__name__}.config_v31:PM01LowerBodyRSIRunnerCfg'})
