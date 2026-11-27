"""Corrective trust losses compare controllable outputs to their frozen parent."""
import torch
from tensordict import TensorDict
from .algorithm_v17 import PM01StopV17AMP
from .gated_model_v17 import correction_gate
from .gated_model_v14 import balance_gate
class PM01StopV18AMP(PM01StopV17AMP):
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'correction_version'):
            m.update(stopping_version='frozen_capture_consistent_references_v18',
                stopping_capture_regularization='mean_KL_of13_controlled_actions;capture_weighted_coef0.001_times_onpolicy_gate;static_frozen_core_coef0.02;no_uncontrollable_arm_constant')
        return m
    def _frozen_core(self,raw):
        with torch.no_grad():
            z=self.actor.obs_normalizer(raw);b=self.actor.mlp(z);h=self.actor.skill_mlp(z);g=balance_gate(raw)
            return torch.where(g<=0,b,torch.where(g>=1,h,b+g*(h-b)))
    def policy_regularization_loss(self,obs):
        ids=torch.randint(len(self._capture_x),(256,),device=self.device);a=self._capture_x[ids]
        mean=self.actor(TensorDict({'policy':a},batch_size=[len(a)]));target=self._capture_y[ids]
        error=.5*((mean[:,:13]-target[:,:13])/self.actor.action_std(a)[:,:13]).square()
        kl=(error*self._capture_action_weight[None,:13]).mean(1).mean()
        loss=.001*correction_gate(obs['policy']).mean().detach()*kl
        self._last_standing_losses['stop_reference_kl']=float(kl.detach())
        self._last_standing_losses['successful_stop_rehearsal_mse']=float((mean-target).square().mean().detach())
        # Rehearse only source-consistent controllable corrections. The source's
        # difference from an older stand-only teacher is not optimization drift.
        ids=torch.randint(len(self._static_x),(256,),device=self.device);a=self._static_x[ids];keep=correction_gate(a).squeeze(1)>0
        static=mean.new_tensor(0.)
        if keep.any():
            a=a[keep];pred=self.actor(TensorDict({'policy':a},batch_size=[len(a)]));target=self._frozen_core(a)
            static=(.5*((pred[:,:13]-target[:,:13])/self.actor.action_std(a)[:,:13]).square()).mean()
            loss=loss+.02*static
        self._last_standing_losses['static_reference_kl']=float(static.detach())
        return loss
