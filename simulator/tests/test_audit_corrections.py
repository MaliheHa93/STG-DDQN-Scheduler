import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from test_core import request, smoke_config
from test_serving_route import ServingRouteTests
from test_reviewer_controls import observation
from stg_ddqn.environment import STGEnvironment
from stg_ddqn.mobility import VehicleState
from stg_ddqn.policies import Policy
from stg_ddqn.types import RequestRecord, DecisionObservation
from stg_ddqn.experimental_guard import RiskAwareRetentionGuard

class Recorder(Policy):
    def __init__(self, env): self.env=env;self.observations=[];self.transitions=[]
    def select(self, obs, training=False):
        self.observations.append((obs,self.env.topology.resource_snapshot()[0].copy()))
        return 0
    def observe(self, transition): self.transitions.append(transition);return {}

class AuditCorrections(unittest.TestCase):
    def fixture(self):
        env,active,neighbor=ServingRouteTests().fixture()
        active.request.lifetime_s=75
        node=env.topology.nodes[0]
        env.vehicles={0:VehicleState(0,node.x_m,node.y_m,0,0)}
        env.policy=Recorder(env);env.time_s=5;env.state_history.record(5,env.vehicles)
        plan=env.candidate_generator._screen(active.request,active,0,(0,neighbor),(0,0,neighbor),5)
        return env,active,plan
    def test_same_epoch_observation_matches_live_resources(self):
        env=STGEnvironment(smoke_config(),11);node=env.topology.nodes[0]
        env.vehicles={0:VehicleState(0,node.x_m,node.y_m,0,0)}
        env.policy=Recorder(env);env.time_s=5;env.state_history.record(5,env.vehicles)
        for rid in (1,2):
            req=replace(request(lifetime=75),request_id=rid);env.records[rid]=RequestRecord(rid,True)
            env._decide(req,None)
        obs,live=env.policy.observations[-1]
        np.testing.assert_allclose(obs.node_features[-1,:,2],live,atol=1e-7)
    def test_failure_after_completion_is_credited(self):
        env,active,plan=self.fixture();env._initiate_migration(active,plan,object(),0,60)
        for t in (6,7,8): env.time_s=t;env._advance_pending(1,set())
        self.assertEqual(active.migrations,1);self.assertIsNotNone(active.pending_decision)
        self.assertEqual(len(env.policy.transitions),0)
        env.time_s=9;env._continuity_failure(active,'test_outage')
        self.assertEqual(len(env.policy.transitions),1)
        self.assertTrue(env.policy.transitions[0].terminal)
        self.assertEqual(env.policy.transitions[0].reward,-1)
        env.topology.assert_consistent()
    def test_short_feasible_transfer_completes_without_false_cancel(self):
        env,active,_=self.fixture();active.request.lifetime_s=60.2;env.time_s=57
        neighbor=env.topology.adjacency[0][0]
        plan=env.candidate_generator._screen(active.request,active,0,(0,neighbor),(0,0,neighbor),57)
        env._initiate_migration(active,plan,object(),0,60)
        for t in (58,59,60): env.time_s=t;env._advance_pending(1,set())
        self.assertEqual(active.canceled_migrations,0);self.assertEqual(active.migrations,1)
        self.assertAlmostEqual(active.transferred_mb,plan.migration_volume_mb)
        env.topology.assert_consistent()
    def test_cutover_consumes_time_after_transfer(self):
        env,active,plan=self.fixture();env._initiate_migration(active,plan,object(),0,60)
        prep=plan.preparation_time_ms/1000
        env.time_s=5+prep;env._advance_pending(prep,set())
        self.assertIsNotNone(active.pending);self.assertEqual(active.migrations,0)
        env.time_s+=plan.downtime_ms/1000;env._advance_pending(plan.downtime_ms/1000,set())
        self.assertIsNone(active.pending);self.assertEqual(active.migrations,1)
        env.topology.assert_consistent()
    def test_guard_blocks_costly_safe_move(self):
        cfg,obs,chooser=observation(60)
        guard=RiskAwareRetentionGuard(chooser,SimpleNamespace(cfg=cfg,time_s=5))
        with patch.object(guard,'_predicted_delay',return_value=60):
            self.assertEqual(guard.select(obs),0)
        self.assertEqual(guard.skipped_inference,1)
    def test_guard_allows_beneficial_anticipatory_move(self):
        cfg,obs,chooser=observation(60)
        obs=DecisionObservation(request_id=1,is_new=False,candidates=obs.candidates,
            candidate_mask=obs.candidate_mask,metadata=obs.metadata,
            **{name:np.zeros(1) for name in ('node_features','edge_features','edge_index',
               'vehicle_features','request_features','vnf_features','current_hosts',
               'candidate_hosts','candidate_features')})
        guard=RiskAwareRetentionGuard(chooser,SimpleNamespace(cfg=cfg,time_s=5))
        with patch.object(guard,'_predicted_delay',side_effect=[300,50]):
            self.assertEqual(guard.select(obs),1)
        self.assertGreater(guard.risk_allowed,0)
    def test_guard_does_not_claim_training_support(self):
        cfg,obs,chooser=observation(60)
        guard=RiskAwareRetentionGuard(chooser,SimpleNamespace(cfg=cfg,time_s=5))
        with self.assertRaises(ValueError): guard.select(obs,training=True)
