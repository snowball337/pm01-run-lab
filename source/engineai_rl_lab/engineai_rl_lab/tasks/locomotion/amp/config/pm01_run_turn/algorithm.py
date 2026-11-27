"""Task-local AMP adapter that samples complete, unpadded expert histories."""
import torch
from engineai_rl_lab.tasks.locomotion.amp.algorithms.amp import AMP
from engineai_rl_lab.tasks.locomotion.amp.utils.AMP_data_loader import AMPDataLoader


class CompleteHistoryDataLoader(AMPDataLoader):
    def __init__(self, loaded):
        # Adapt the already-loaded tensors once; no second I/O, pose conversion or
        # shared framework changes. All feature/history construction stays upstream.
        self.__dict__.update(loaded.__dict__)
        if self.condition_dim != 3 or torch.any(self.motion_lengths < self.history_length):
            raise ValueError('Run/turn AMP requires conditional clips longer than its history.')
        offsets = torch.arange(self.time_step_total, device=self.joint_pos.device)-self.frame_motion_start
        valid = offsets >= self.history_length-1
        lengths = self.motion_lengths.float()
        per_frame = self.motion_weights/(lengths-self.history_length+1)
        self.frame_sampling_weights = per_frame[self.frame_motion_id]*valid

    def _complete_indices(self, motion_ids):
        valid_lengths = self.motion_lengths[motion_ids]-self.history_length+1
        offsets = torch.floor(torch.rand(len(motion_ids),device=motion_ids.device)*valid_lengths).long()
        return self.motion_starts[motion_ids]+self.history_length-1+offsets

    def sample_conditioned(self, commands, max_samples=None, temperature=.05):
        if commands.ndim!=2 or commands.shape[1]!=3 or not len(commands):
            raise ValueError('Expected nonempty [N,3] command batch.')
        if max_samples is not None and len(commands)>max_samples:
            commands=commands[torch.randperm(len(commands),device=commands.device)[:max_samples]]
        distance=(commands.unsqueeze(1)-self.motion_commands.unsqueeze(0)).square().sum(-1)
        logits=-distance/max(temperature,1e-6)+self.motion_weights.log().unsqueeze(0)
        motion_ids=torch.multinomial(logits.softmax(1),1).squeeze(1)
        return torch.cat([self._gather_history(self._complete_indices(motion_ids)),commands],dim=-1)


class PM01RunTurnAMP(AMP):
    def __init__(self, *args, data_loader=None, **kwargs):
        super().__init__(*args,data_loader=CompleteHistoryDataLoader(data_loader),**kwargs)

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        result['expert_complete_history_only']=True
        return result
