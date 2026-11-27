from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from engineai_rl_lab.tasks.locomotion.amp.config.pm01.agents.amp_ppo_cfg import PM01FlatAMPPPORunnerCfg


@configclass
class PM01RunFlatAMPPPORunnerCfg(PM01FlatAMPPPORunnerCfg):
    """PM01 running agent that preserves the validated walking PPO/AMP baseline."""

    experiment_name = "amp_run_velocity_flat_pm01"
    save_interval = 200

    def __post_init__(self):
        super().__post_init__()
        self.amp.dataset_path = "datasets/amp/pm01_run/config/dataset.yaml"


@configclass
class PM01RunHeadingFlatAMPPPORunnerCfg(PM01RunFlatAMPPPORunnerCfg):
    """Separate experiment namespace for the heading-closed-loop running policy."""

    experiment_name = "amp_run_heading_velocity_flat_pm01"


@configclass
class PM01RunHeadingNaturalSwingFlatAMPPPORunnerCfg(
    PM01RunHeadingFlatAMPPPORunnerCfg
):
    """Original-data natural-swing task with task/AMP = 0.5/0.5."""

    def __post_init__(self):
        super().__post_init__()
        self.amp.task_style_lerp = 0.5


@configclass
class PM01RunHeadingNaturalBalancedFlatAMPPPORunnerCfg(
    PM01RunHeadingNaturalSwingFlatAMPPPORunnerCfg
):
    """Natural-swing task trained from the original and mirrored expert clips."""

    experiment_name = "amp_run_heading_natural_balanced_velocity_flat_pm01"

    def __post_init__(self):
        super().__post_init__()
        self.amp.dataset_path = "datasets/amp/pm01_run/config/dataset_balanced.yaml"


@configclass
class PM01RunHeadingNaturalSymmetricFlatAMPPPORunnerCfg(
    PM01RunHeadingNaturalBalancedFlatAMPPPORunnerCfg
):
    """Balanced expert data plus an explicit left-right policy mirror loss."""

    experiment_name = "amp_run_heading_natural_symmetric_velocity_flat_pm01"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=False,
            use_mirror_loss=True,
            data_augmentation_func="engineai_rl_lab.tasks.locomotion.amp.mdp.symmetry:compute_pm01_symmetry",
            mirror_loss_coeff=0.05,
        )
