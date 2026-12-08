"""Separately versioned predictive retention gate before candidate enumeration.

IM/DLAPM shortcuts are outcome-equivalent to their existing retention rules.
The STG shortcut is an explicitly new conservative migration-trigger ablation.
"""
import math
from .reviewer_controls import TrueRetainCandidateGenerator

class FastTierCandidateGenerator(TrueRetainCandidateGenerator):
    def __init__(self,cfg,topology,environment,algorithm,predictor=None):
        super().__init__(cfg,topology)
        self.environment=environment
        self.algorithm=algorithm
        self.predictor=predictor
        self.fast_retains=0
        self.full_searches=0
        self.risk_searches=0

    def _can_retain_without_search(self,request,plan,time_s):
        delay=plan.delay_ms;slo=request.latency_requirement_ms
        if self.algorithm=='im':
            return delay <= self.cfg['baselines']['im_latency_trigger_ratio']*slo
        if self.algorithm=='dlapm':
            fastest=max(n.processing_rate_mi_ms for n in self.topology.nodes.values())
            optimistic_delay=self.cfg['network']['wireless_delay_ms']+sum(v.workload_mi/fastest for v in request.vnfs)
            # Even an unconstrained zero-propagation fastest-host placement
            # cannot pass the original improvement threshold in this case.
            return delay-optimistic_delay < self.cfg['baselines']['dlapm_improvement_threshold']*slo-1e-12
        if self.predictor is None or delay >= .9*slo:
            return False
        period=float(self.cfg['simulation']['control_period_s'])
        transfer=(max(self.cfg['traffic']['vnf_image_mb'])+
                  self.cfg['traffic']['runtime_state_mb'])/self.cfg['migration']['maximum_bandwidth_mb_s']
        horizon=min(request.expiry_s-time_s,period+transfer+self.cfg['migration']['cutover_downtime_ms']/1000)
        times=sorted({min(period,horizon),min(2*period,horizon),horizon})
        return all(self.predictor(request,plan.hosts,t)<.9*slo for t in times)

    def build(self,request,active,access_node,time_s):
        if active is not None and active.route and active.route[0]==access_node:
            retain=self._screen(request,active,access_node,active.route,active.hosts,time_s)
            if retain is not None and retain.kind=='retain' and self._can_retain_without_search(request,retain,time_s):
                self.last_fallback_used=False;self.last_paths_examined=0
                self.last_fallback_runtime_ms=0.;self.last_search_budget_exhausted=False
                self.last_assignment_nodes=0;self.fast_retains+=1
                return [retain]
            self.risk_searches+=1
        self.full_searches+=1
        return super().build(request,active,access_node,time_s)
