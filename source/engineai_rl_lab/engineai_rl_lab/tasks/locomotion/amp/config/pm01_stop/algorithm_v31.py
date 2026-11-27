"""Explicit curriculum migration; preserve every PPO/AMP numerical state value."""
from pathlib import Path
import hashlib
import torch
from .algorithm_v29 import PM01EstimatedMotionAMP
from .algorithm_v23 import state_equal


class PM01LowerBodyAMP(PM01EstimatedMotionAMP):
    def __init__(self, *args, multi_onset_parent_checkpoint, **kwargs):
        super().__init__(*args, **kwargs)
        self.multi_onset_parent_sha = hashlib.sha256(Path(multi_onset_parent_checkpoint).read_bytes()).hexdigest()
        self.multi_onset_parent = torch.load(multi_onset_parent_checkpoint, map_location='cpu', weights_only=False, mmap=True)

    def _checkpoint_metadata(self):
        metadata = super()._checkpoint_metadata()
        if hasattr(self, 'multi_onset_parent_sha'):
            metadata.update(
                stopping_version='multi_onset_grouped_lower_body_v31',
                multi_onset_parent_sha256=self.multi_onset_parent_sha,
                multi_onset_curriculum='measured3560_rows_current7849_seed52;9holds5.4to6.6;actual_FIFO_history_objective_restored;fixed0.4',
                multi_onset_objective='v30_stagger_retained;additional_hip_knee_and_ankle_group_costs_configured_in_env;actor_critic_ABI_and_PPO_AMP_parameters_unchanged',
            )
        return metadata

    def load(self, state, load_cfg, strict):
        load_amp = load_cfg is None or load_cfg.get('amp', False)
        if load_amp and state.get('amp_state', {}).get('metadata', {}).get('stopping_version') == 'observation_estimated_motion_gate_v29':
            for key in ['actor_state_dict', 'critic_state_dict', 'optimizer_state_dict', 'amp_state', 'iter']:
                if not state_equal(state[key], self.multi_onset_parent[key]):
                    raise ValueError('Multi-onset migration requires exact selected complete v30 model7849: '+key)
            metadata = self._checkpoint_metadata()
            before = state['amp_state']['metadata']
            # Existing algorithm/expert/normalizer/teacher metadata must agree.
            # Only the recorded reset-bank and curriculum description may change.
            allowed = {'stopping_version', 'capture_rsi_sha256'}
            added = set(metadata)-set(before)
            expected_added = {'multi_onset_parent_sha256', 'multi_onset_curriculum', 'multi_onset_objective'}
            if added != expected_added:
                raise ValueError('Unexpected metadata schema change during v31 migration: '+str(added))
            for key in set(before) | set(metadata):
                if key not in allowed | expected_added and before.get(key) != metadata.get(key):
                    raise ValueError('Unexpected non-curriculum metadata change: '+key)
            incoming = dict(state)
            incoming['amp_state'] = dict(state['amp_state'])
            incoming['amp_state']['metadata'] = metadata
            state = incoming
            print('[STOP v31] Exact selected actor/critic/Adam/allAMP/counters retained; explicit reset-bank and terminal-objective metadata migration only', flush=True)
        return super().load(state, load_cfg, strict)
