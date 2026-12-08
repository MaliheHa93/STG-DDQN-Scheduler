"""Predeclared frozen-policy ablation; no test-outcome tuning or future trace lookup."""
from dataclasses import replace
import math
import numpy as np
from .policies import Policy
from .reward import active_reward


class RiskAwareRetentionGuard(Policy):
    name = 'controlled_stg'

    def __init__(self, policy, environment):
        self.policy = policy
        self.env = environment
        self.last_change = {}
        self.suppressed = 0
        self.forced_safety_choices = 0
        self.skipped_inference = 0
        self.risk_allowed = 0

    def _predicted_delay(self, request, hosts, horizon):
        vehicle = self.env.vehicles.get(request.vehicle_id)
        if vehicle is None:
            return math.inf
        x = vehicle.x_m + horizon * vehicle.speed_m_s * math.cos(vehicle.heading_rad)
        y = vehicle.y_m + horizon * vehicle.speed_m_s * math.sin(vehicle.heading_rad)
        access = self.env.topology.access_node(x, y)
        if access is None:
            return math.inf
        route = self.env.topology.shortest_ordered_route(access, hosts)
        if route is None:
            return math.inf
        return self.env._delay_for(request, hosts, route)

    def _eligible(self, observation, retain):
        metadata = observation.metadata
        request = metadata['request']
        remaining = float(metadata['remaining_lifetime_s'])
        reference = float(metadata['pre_action_delay_ms'])
        cfg = self.env.cfg
        period = float(cfg['simulation']['control_period_s'])
        # One typical propagation hop is a predeclared route-change hysteresis.
        hop_ms = float(np.mean(cfg['network']['propagation_delay_ms']))
        baseline = active_reward(cfg, request, observation.candidates[retain], reference, remaining)
        mask = np.zeros_like(observation.candidate_mask)
        mask[retain] = True
        for i, plan in enumerate(observation.candidates):
            if i == retain or not observation.candidate_mask[i]:
                continue
            horizon = min(remaining, max(period, (plan.preparation_time_ms + plan.downtime_ms)/1000))
            old_future = self._predicted_delay(request, observation.candidates[retain].hosts, horizon)
            new_future = self._predicted_delay(request, plan.hosts, horizon)
            # Current or predicted SLA threat may bypass cost/residence gates only
            # when this proposal improves its predicted service delay.
            risk = ((reference >= .9 * request.latency_requirement_ms or
                     old_future >= request.latency_requirement_ms) and
                    math.isfinite(new_future) and new_future < old_future)
            if risk:
                mask[i] = True
                self.risk_allowed += 1
                continue
            if self.env.time_s - self.last_change.get(request.request_id, -math.inf) < period:
                continue
            reward = active_reward(cfg, request, plan, reference, remaining)
            if reward <= baseline + 1e-12:
                continue
            if plan.kind == 'route_update' and reference - plan.delay_ms < hop_ms:
                continue
            mask[i] = True
        return mask

    def select(self, observation, training=False):
        if training:
            raise ValueError('Frozen-policy diagnostic only; not a retrained policy')
        if observation.is_new:
            return self.policy.select(observation, training=False)
        retain = next((i for i,p in enumerate(observation.candidates)
                       if p.kind == 'retain' and observation.candidate_mask[i]), None)
        if retain is None:
            self.forced_safety_choices += 1
            return self.policy.select(observation, training=False)
        mask = self._eligible(observation, retain)
        self.suppressed += int(np.count_nonzero(observation.candidate_mask & ~mask))
        if np.count_nonzero(mask) == 1:
            self.skipped_inference += 1
            return retain
        selected = int(self.policy.select(replace(observation, candidate_mask=mask), training=False))
        if selected != retain:
            self.last_change[observation.request_id] = self.env.time_s
        return selected

    def observe(self, transition):
        return self.policy.observe(transition)
