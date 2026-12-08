"""Opt-in evaluation controls; not enabled in the published/fresh protocol.

True retention is distinct from a same-host route update. The benefit guard is
an experimental myopic constraint, not a validated improvement to the learned
policy. Thresholds must be frozen on validation data before a test comparison.
"""
from __future__ import annotations

import math

from .candidates import CandidateGenerator
from .policies import Policy
from .reward import active_reward


class TrueRetainCandidateGenerator(CandidateGenerator):
    """Preserve the exact feasible serving route within the action budget."""

    def build(self, request, active, access_node, time_s):
        plans = super().build(request, active, access_node, time_s)
        if active is None or not active.route or active.route[0] != access_node:
            return plans
        retain = self._screen(request, active, access_node, active.route,
                              active.hosts, time_s)
        if retain is None or retain.kind != 'retain':
            return plans
        others = [p for p in plans if (p.hosts, p.route) != (retain.hosts, retain.route)]
        return [retain] + others[:int(self.candidate_cfg['maximum_actions'])-1]


class RetainBenefitGuard(Policy):
    """Optional guard around a frozen policy, using its original reward units.

Only switches away from a feasible true RETAIN when the selected action passes
the explicitly supplied immediate-reward margin. It cannot predict future
continuity and may suppress useful anticipatory moves. Evaluate as an ablation.
No physical overhead coefficient is fabricated by this rule.
"""

    name = 'stg_ddqn_guarded_experimental'

    def __init__(self, policy, cfg, minimum_reward_gain: float):
        self.policy = policy
        self.cfg = cfg
        self.minimum_reward_gain = float(minimum_reward_gain)
        if not math.isfinite(self.minimum_reward_gain) or self.minimum_reward_gain < 0:
            raise ValueError('minimum_reward_gain must be finite and nonnegative')
        self.suppressed_actions = 0

    def select(self, observation, training=False):
        if training:
            raise ValueError('This frozen-policy ablation must not be used for training')
        selected = int(self.policy.select(observation, training=False))
        if observation.is_new:
            return selected
        retain = next((i for i,p in enumerate(observation.candidates)
                       if p.kind == 'retain' and observation.candidate_mask[i]), None)
        if retain is None or selected == retain:
            return selected
        metadata = observation.metadata
        request = metadata['request']
        remaining = float(metadata['remaining_lifetime_s'])
        reference = float(metadata['pre_action_delay_ms'])
        proposed_reward = active_reward(self.cfg, request, observation.candidates[selected],
                                        reference, remaining)
        retained_reward = active_reward(self.cfg, request, observation.candidates[retain],
                                        reference, remaining)
        if proposed_reward <= retained_reward + self.minimum_reward_gain:
            self.suppressed_actions += 1
            return retain
        return selected
