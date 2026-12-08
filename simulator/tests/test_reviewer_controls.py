from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from test_core import request, smoke_config, topology_and_generator
from stg_ddqn.candidates import CandidateGenerator
from stg_ddqn.reviewer_controls import TrueRetainCandidateGenerator, RetainBenefitGuard
from stg_ddqn.types import ActiveSFC


def test_exact_retain_survives_an_action_budget_filled_by_route_update():
    cfg=smoke_config(); cfg['candidates']['maximum_actions']=1
    topology,_=topology_and_generator(cfg)
    generator=TrueRetainCandidateGenerator(cfg,topology)
    req=request(); active=ActiveSFC(req,(0,0,0),(0,),0,0)
    true=generator._screen(req,active,0,(0,),active.hosts,0)
    # The base generator may return a route-update option instead of RETAIN.
    alternative=replace(true,route=(0,1),kind='route_update',delay_ms=true.delay_ms-1)
    with patch.object(CandidateGenerator,'build',return_value=[alternative]):
        result=generator.build(req,active,0,0)
    assert len(result)==1
    assert result[0].kind=='retain'
    assert result[0].route==active.route


def test_retain_is_not_fabricated_for_a_stale_access_node():
    cfg=smoke_config(); topology,_=topology_and_generator(cfg)
    generator=TrueRetainCandidateGenerator(cfg,topology)
    req=request(); active=ActiveSFC(req,(0,0,0),(0,),0,0)
    with patch.object(CandidateGenerator,'build',return_value=[]):
        assert generator.build(req,active,1,0)==[]


def test_feasible_current_route_survives_on_a_real_topology():
    cfg=smoke_config(); cfg['network']['nodes']=24
    cfg['network']['physical_links']=43; cfg['candidates']['maximum_actions']=1
    topology,original=topology_and_generator(cfg)
    a,b,c=next((a,b,c) for a in topology.nodes for b in topology.adjacency[a]
               for c in topology.adjacency[b] if c!=a and c in topology.adjacency[a])
    req=request(); active=ActiveSFC(req,(c,c,c),(a,b,c),a,0)
    topology.reserve_cpu({c:15})
    topology.reserve_service(topology.route_edges(active.route),req.bandwidth_mb_s)
    assert original._screen(req,active,a,active.route,active.hosts,0) is not None
    assert all(p.kind!='retain' for p in original.build(req,active,a,0))
    fixed=TrueRetainCandidateGenerator(cfg,topology).build(req,active,a,0)
    assert fixed[0].kind=='retain' and fixed[0].route==active.route


def observation(proposal_delay, volume=100, true_retain=True, is_new=False):
    cfg=smoke_config(); _,g=topology_and_generator(cfg)
    req=request(); active=ActiveSFC(req,(0,0,0),(0,),0,0)
    retain=g._screen(req,active,0,(0,),active.hosts,0)
    retain=replace(retain,delay_ms=60,kind='retain' if true_retain else 'route_update')
    proposed=replace(retain,kind='remap',changed_vnfs=(0,),hosts=(1,0,0),
                     delay_ms=proposal_delay,migration_volume_mb=volume,downtime_ms=100)
    obs=SimpleNamespace(is_new=is_new,candidates=(retain,proposed),
        candidate_mask=np.array([True,True]),metadata=dict(request=req,
        remaining_lifetime_s=100,pre_action_delay_ms=60))
    chooser=SimpleNamespace(select=lambda obs,training=False:1)
    return cfg,obs,chooser


def test_guard_suppresses_costly_remap_with_no_latency_gain():
    cfg,obs,chooser=observation(60)
    guard=RetainBenefitGuard(chooser,cfg,minimum_reward_gain=0)
    assert guard.select(obs)==0
    assert guard.suppressed_actions==1


def test_guard_allows_remap_with_sufficient_reward_gain():
    cfg,obs,chooser=observation(10,volume=1)
    assert RetainBenefitGuard(chooser,cfg,minimum_reward_gain=0).select(obs)==1


def test_guard_does_not_prevent_required_action_without_true_retain():
    cfg,obs,chooser=observation(60,true_retain=False)
    assert RetainBenefitGuard(chooser,cfg,minimum_reward_gain=0).select(obs)==1


def test_guard_does_not_change_initial_placement():
    cfg,obs,chooser=observation(60,is_new=True)
    assert RetainBenefitGuard(chooser,cfg,minimum_reward_gain=0).select(obs)==1


def test_guard_rejects_training_and_invalid_margin():
    cfg,obs,chooser=observation(60)
    with np.testing.assert_raises(ValueError):
        RetainBenefitGuard(chooser,cfg,float('nan'))
    with np.testing.assert_raises(ValueError):
        RetainBenefitGuard(chooser,cfg,0).select(obs,training=True)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(f) for name,f in globals().items()
                              if name.startswith('test_') and callable(f))
