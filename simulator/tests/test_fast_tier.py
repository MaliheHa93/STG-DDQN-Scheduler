import unittest
from unittest.mock import Mock
from test_audit_corrections import AuditCorrections
from stg_ddqn.experimental_fast_tier import FastTierCandidateGenerator
from stg_ddqn.reviewer_controls import TrueRetainCandidateGenerator
from stg_ddqn.policies import IterativeMigrationPolicy,DynamicLatencyAwarePartialMigrationPolicy

class FastTierTests(unittest.TestCase):
    def fixture(self,mode,prediction=20):
        env,active,plan=AuditCorrections().fixture()
        generator=FastTierCandidateGenerator(env.cfg,env.topology,env,mode,lambda *args:prediction)
        return env,active,generator
    def test_safe_stg_retains_before_search(self):
        env,active,g=self.fixture('stg_ddqn')
        plans=g.build(active.request,active,0,5)
        self.assertEqual(g.fast_retains,1);self.assertEqual(len(plans),1)
        self.assertEqual(plans[0].hosts,active.hosts);self.assertEqual(plans[0].route,active.route)
        self.assertEqual(g.last_paths_examined,0)
    def test_future_risk_does_not_take_fast_retention(self):
        env,active,g=self.fixture('stg_ddqn',float('inf'))
        plans=g.build(active.request,active,0,5)
        self.assertEqual(g.fast_retains,0);self.assertEqual(g.full_searches,1)
        self.assertGreater(len(plans),1)
    def test_im_shortcut_selects_same_exact_plan(self):
        env,active,g=self.fixture('im')
        fast=g.build(active.request,active,0,5)
        full=TrueRetainCandidateGenerator(env.cfg,env.topology).build(active.request,active,0,5)
        p=IterativeMigrationPolicy(env.cfg['baselines']['im_latency_trigger_ratio'])
        obs=env.state_history.build(active.request,active,full,5,full[0].delay_ms,False,0)
        self.assertEqual(full[p.select(obs)],fast[0]);self.assertEqual(g.fast_retains,1)
    def test_dlapm_bound_guarantees_retention(self):
        env,active,g=self.fixture('dlapm')
        for n in env.topology.nodes.values(): n.processing_rate_mi_ms=60
        fast=g.build(active.request,active,0,5)
        full=TrueRetainCandidateGenerator(env.cfg,env.topology).build(active.request,active,0,5)
        p=DynamicLatencyAwarePartialMigrationPolicy(env.cfg['baselines']['dlapm_improvement_threshold'])
        obs=env.state_history.build(active.request,active,full,5,full[0].delay_ms,False,0)
        self.assertEqual(full[p.select(obs)],fast[0]);self.assertEqual(g.fast_retains,1)
    def test_no_shortcut_for_wrong_access_or_initial_placement(self):
        env,active,g=self.fixture('im')
        g.build(active.request,None,0,5)
        self.assertEqual(g.fast_retains,0)
        neighbor=env.topology.adjacency[0][0]
        g.build(active.request,active,neighbor,5)
        self.assertEqual(g.fast_retains,0)
