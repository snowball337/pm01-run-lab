"""Hard skill matching, bounded command coverage and complete physical histories."""
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn.algorithm import CompleteHistoryDataLoader

SAMPLER_VERSION='same_skill_bounded_v2'


class SkillMatchedDataLoader(CompleteHistoryDataLoader):
    def __init__(self,loaded,step_dt):
        super().__init__(loaded)
        if not torch.allclose(self.fps,torch.full_like(self.fps,1/step_dt),rtol=1e-5):
            raise ValueError('Expert/control frequencies differ; resample an independent dataset first.')
        self.command_scale=self.motion_commands.new_tensor([.35,.2,.2])
        self.command_tolerance=self.motion_commands.new_tensor([.4,.1,.25])
        self.last_sampled_motion_ids=None

    @staticmethod
    def skill(commands):
        return torch.where(commands[:,2].abs()<=.05,0,torch.where(commands[:,2]>0,1,-1))

    def probabilities(self,commands):
        if commands.ndim!=2 or commands.shape[1]!=3 or not len(commands) or not torch.isfinite(commands).all():
            raise ValueError('Commands must be finite nonempty [N,3].')
        difference=commands[:,None,:]-self.motion_commands[None,:,:]
        candidates=(self.skill(commands)[:,None]==self.skill(self.motion_commands)[None,:])
        candidates &= (difference.abs()<=self.command_tolerance).all(-1)
        candidates &= (commands[:,0]>.1)[:,None]
        supported=candidates.any(1)
        logits=-.5*(difference/self.command_scale).square().sum(-1)+self.motion_weights.log()[None,:]
        logits=logits.masked_fill(~candidates,-torch.inf)
        logits[~supported]=0.
        probabilities=logits.softmax(1)*candidates
        return probabilities,supported

    def condition_support_mask(self,commands):
        return self.probabilities(commands)[1]

    def sample_conditioned(self,commands,max_samples=None,temperature=None):
        if max_samples is not None and len(commands)>max_samples:
            commands=commands[torch.randperm(len(commands),device=commands.device)[:max_samples]]
        probability,supported=self.probabilities(commands)
        if not supported.all():
            raise ValueError('Unsupported expert condition; filter with condition_support_mask before sampling.')
        motion_ids=torch.multinomial(probability,1).squeeze(1)
        self.last_sampled_motion_ids=motion_ids.detach()
        return torch.cat([self._gather_history(self._complete_indices(motion_ids)),commands],dim=-1)
