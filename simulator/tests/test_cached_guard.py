import unittest
from test_audit_corrections import AuditCorrections
from stg_ddqn.experimental_guard import RiskAwareRetentionGuard
from stg_ddqn.experimental_guard_cached import CachedRiskAwareRetentionGuard

class CachedPredictionTests(unittest.TestCase):
    def test_cached_prediction_matches_uncached_with_resource_changes(self):
        env,active,plan=AuditCorrections().fixture()
        plain=RiskAwareRetentionGuard(env.policy,env)
        cached=CachedRiskAwareRetentionGuard(env.policy,env)
        for hosts in [active.hosts,plan.hosts]:
            for horizon in [0,5,20]:
                self.assertEqual(plain._predicted_delay(active.request,hosts,horizon),
                                 cached._predicted_delay(active.request,hosts,horizon))
        for node in env.topology.nodes.values(): node.cpu_used=node.cpu_capacity
        for link in env.topology.links.values(): link.service_used_mb_s=link.capacity_mb_s
        for hosts in [active.hosts,plan.hosts]:
            self.assertEqual(plain._predicted_delay(active.request,hosts,5),
                             cached._predicted_delay(active.request,hosts,5))
        self.assertGreater(cached.route_cache_hits,0)
