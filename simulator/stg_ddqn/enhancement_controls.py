"""Training-compatible hybrid control; no future trace access or payload changes."""
from dataclasses import replace
import math
import numpy as np
from .bounded_forecast import BoundedRiskAwareRetentionGuard
from .experimental_fast_tier import FastTierCandidateGenerator


def retention_ratio(env):
    if not env.cfg.get('enhancement', {}).get('adaptive_retention', False):
        return .90
    cpu, bandwidth = env.topology.utilization()
    return .95 - .15 * min(1., max(0., float(cpu), float(bandwidth)))


class AdaptiveFastTier(FastTierCandidateGenerator):
    def _can_retain_without_search(self, request, plan, time_s):
        if self.algorithm != 'stg_ddqn':
            return super()._can_retain_without_search(request, plan, time_s)
        slo = request.latency_requirement_ms
        ratio = retention_ratio(self.environment)
        if self.predictor is None or plan.delay_ms >= ratio * slo:
            return False
        period = float(self.cfg['simulation']['control_period_s'])
        transfer = (max(self.cfg['traffic']['vnf_image_mb']) + self.cfg['traffic']['runtime_state_mb']) / self.cfg['migration']['maximum_bandwidth_mb_s']
        horizon = min(request.expiry_s-time_s, period+transfer+self.cfg['migration']['cutover_downtime_ms']/1000)
        times = sorted({min(period,horizon), min(2*period,horizon), horizon})
        return all(self.predictor(request, plan.hosts, t) < ratio*slo for t in times)


class LearningHybridGuard(BoundedRiskAwareRetentionGuard):
    def _eligible(self, observation, retain):
        request = observation.metadata['request']
        reference = float(observation.metadata['pre_action_delay_ms'])
        remaining = float(observation.metadata['remaining_lifetime_s'])
        period = float(self.env.cfg['simulation']['control_period_s'])
        hop = float(np.mean(self.env.cfg['network']['propagation_delay_ms']))
        from .reward import active_reward
        baseline = active_reward(self.env.cfg, request, observation.candidates[retain], reference, remaining)
        mask = np.zeros_like(observation.candidate_mask)
        mask[retain] = True
        for i, plan in enumerate(observation.candidates):
            if i == retain or not observation.candidate_mask[i]:
                continue
            h = min(remaining, max(period, (plan.preparation_time_ms+plan.downtime_ms)/1000))
            old = self._predicted_delay(request, observation.candidates[retain].hosts, h)
            new = self._predicted_delay(request, plan.hosts, h)
            risk = ((reference >= retention_ratio(self.env)*request.latency_requirement_ms or old >= request.latency_requirement_ms) and math.isfinite(new) and new < old)
            if risk:
                mask[i] = True
                self.risk_allowed += 1
                continue
            if self.env.time_s-self.last_change.get(request.request_id,-math.inf) < period:
                continue
            reward = active_reward(self.env.cfg,request,plan,reference,remaining)
            if reward <= baseline+1e-12:
                continue
            if plan.kind == 'route_update' and reference-plan.delay_ms < hop:
                continue
            mask[i] = True
        return mask

    def mask_observation(self, observation):
        if observation.metadata.get('hybrid_mask_applied'):
            return observation
        metadata = dict(observation.metadata)
        metadata['hybrid_mask_applied'] = True
        metadata['retention_ratio'] = retention_ratio(self.env)
        metadata['change_age_s'] = self.env.time_s-self.last_change.get(observation.request_id,-math.inf)
        mask = observation.candidate_mask.copy()
        if not observation.is_new:
            retain = next((i for i,p in enumerate(observation.candidates) if p.kind=='retain' and mask[i]),None)
            if retain is not None:
                mask = self._eligible(observation,retain)
        return replace(observation,candidate_mask=mask,metadata=metadata)

    def select(self, observation, training=False):
        observation = self.mask_observation(observation)
        valid = np.flatnonzero(observation.candidate_mask)
        if not len(valid):
            raise ValueError('Hybrid mask removed every action')
        self.policy.training_enabled = bool(training)
        if len(valid)==1:
            index = int(valid[0]);self.skipped_inference += 1
        else:
            index = int(self.policy.select(observation,training=training))
        if (not observation.is_new and observation.candidates[index].kind != 'retain'
                and any(p.kind=='retain' and observation.candidate_mask[i] for i,p in enumerate(observation.candidates))):
            self.last_change[observation.request_id] = self.env.time_s
        return index

    def observe(self, transition):
        if self.env.cfg.get('enhancement',{}).get('reward_shaping',False):
            observation = transition.observation
            if not observation.is_new and transition.reward > -1 and observation.candidates:
                plan = observation.candidates[transition.action_index]
                slo = float(observation.metadata['latency_requirement_ms'])
                weight = float(self.env.cfg['reward']['latency'])
                penalty = weight*max(0.,plan.delay_ms/slo-observation.metadata['retention_ratio'])
                if plan.kind=='route_update':
                    penalty += weight*float(np.mean(self.env.cfg['network']['propagation_delay_ms']))/slo
                if plan.kind!='retain':
                    period = float(self.env.cfg['simulation']['control_period_s'])
                    penalty += weight*max(0.,1-observation.metadata['change_age_s']/period)
                transition = replace(transition,reward=transition.reward-penalty)
        return self.policy.observe(transition)

    def save(self,path):
        return self.policy.save(path)


class MaskedStateHistory:
    def __init__(self, history, guard):
        self.history,self.guard = history,guard
    def __getattr__(self,name):
        return getattr(self.history,name)
    def build(self,*args,**kwargs):
        return self.guard.mask_observation(self.history.build(*args,**kwargs))


def install_hybrid(env, policy):
    guard = LearningHybridGuard(policy,env)
    env.candidate_generator = AdaptiveFastTier(env.cfg,env.topology,env,'stg_ddqn',guard._predicted_delay)
    env.state_history = MaskedStateHistory(env.state_history,guard)
    return guard
