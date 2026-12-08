import math
from unittest.mock import patch
import unittest
import numpy as np
from test_audit_corrections import AuditCorrections
from test_core import smoke_config
from stg_ddqn.topology import Topology
from stg_ddqn.bounded_forecast import bounded_ordered_route,ForecastBudgetExceeded,BoundedRiskAwareRetentionGuard
from stg_ddqn.experimental_fast_tier import FastTierCandidateGenerator

class BoundedForecastTests(unittest.TestCase):
    def test_captured_48_node_stall_is_bounded_not_declared_infeasible(self):
        cfg=smoke_config();cfg['network']['nodes']=48;cfg['network']['physical_links']=91
        cfg['network']['area_m']=[2400,1600]
        resource=np.random.SeedSequence(101).spawn(4)[0]
        topology=Topology(cfg['network'],np.random.default_rng(47),np.random.default_rng(resource))
        with self.assertRaises(ForecastBudgetExceeded) as error:
            bounded_ordered_route(topology,27,(45,36,39),maximum_expansions=64)
        self.assertEqual(error.exception.expansions,64)
    def test_valid_small_graph_queries_match_exact_solver(self):
        env,active,_=AuditCorrections().fixture()
        for access in range(4):
            for hosts in [(0,0,0),(1,2,3),(3,3,3),(0,1,0)]:
                a=env.topology.shortest_ordered_route(access,hosts)
                b=bounded_ordered_route(env.topology,access,hosts,maximum_expansions=4096)
                self.assertEqual(a,b)
    def test_proven_order_conflict_remains_distinct_from_budget_unknown(self):
        env,_,_=AuditCorrections().fixture()
        self.assertIsNone(bounded_ordered_route(env.topology,0,(0,1,0)))
    def test_unknown_prediction_does_not_trigger_fast_retention(self):
        env,active,_=AuditCorrections().fixture()
        guard=BoundedRiskAwareRetentionGuard(env.policy,env)
        with patch('stg_ddqn.bounded_forecast.bounded_ordered_route',side_effect=ForecastBudgetExceeded(4096)):
            prediction=guard._predicted_delay(active.request,active.hosts,0)
            self.assertTrue(math.isnan(prediction))
            generator=FastTierCandidateGenerator(env.cfg,env.topology,env,'stg_ddqn',guard._predicted_delay)
            generator.build(active.request,active,0,5)
            self.assertEqual(generator.fast_retains,0)
            self.assertEqual(generator.full_searches,1)
        self.assertEqual(guard.forecast_budget_exhaustions,1)
        self.assertGreater(guard.forecast_unknown_results,0)
    def test_positive_budget_is_required(self):
        env,_,_=AuditCorrections().fixture()
        with self.assertRaises(ValueError):BoundedRiskAwareRetentionGuard(env.policy,env,maximum_expansions=0)
