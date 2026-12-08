"""Regressions for the source-serving invariant in make-before-break."""
import unittest
from test_core import smoke_config, request
from stg_ddqn.environment import STGEnvironment
from stg_ddqn.mobility import VehicleState
from stg_ddqn.policies import DelayGreedyPolicy
from stg_ddqn.types import ActiveSFC, RequestRecord


class ServingRouteTests(unittest.TestCase):
    def fixture(self):
        env = STGEnvironment(smoke_config(), 11)
        env.policy = DelayGreedyPolicy()
        req = request(lifetime=200)
        active = ActiveSFC(req, (0,) * len(req.vnfs), (0,), 0, 0)
        env.active[req.request_id] = active
        env.records[req.request_id] = RequestRecord(req.request_id, True, admitted=True)
        env.topology.reserve_cpu({0: sum(v.cpu for v in req.vnfs)})
        neighbor = env.topology.adjacency[0][0]
        return env, active, neighbor

    def handoff(self, env, destination):
        node = env.topology.nodes[destination]
        env.vehicles = {0: VehicleState(0, node.x_m, node.y_m, 0, 0)}
        env._update_access_and_routes()

    def test_handoff_cannot_be_rescued_by_target_when_source_disconnected(self):
        env, active, neighbor = self.fixture()
        # A valid target placement exists, but no path back to serving VNFs.
        plan = env.candidate_generator._screen(active.request, active, neighbor,
            (neighbor,), (neighbor,) * 3, 0)
        self.assertIsNotNone(plan)
        for (u, v), link in env.topology.links.items():
            if v == 0:
                link.service_used_mb_s = link.capacity_mb_s
        self.handoff(env, neighbor)
        self.assertNotIn(active.request.request_id, env.active)
        record = env.records[active.request.request_id]
        self.assertTrue(record.continuity_failed)
        self.assertEqual(record.departure_reason, 'serving_route_infeasible_at_handoff')
        self.assertIsNone(active.pending)
        self.assertEqual(env.topology.nodes[0].cpu_used, 0)

    def test_feasible_handoff_reserves_route_once(self):
        env, active, neighbor = self.fixture()
        self.handoff(env, neighbor)
        self.assertEqual(active.route[0], neighbor)
        self.assertTrue(env._serving_route_feasible(active))
        edges = env.topology.route_edges(active.route)
        for edge in edges:
            self.assertAlmostEqual(env.topology.links[edge].service_used_mb_s,
                active.request.bandwidth_mb_s)
        self.handoff(env, neighbor)
        self.assertEqual(active.handoffs, 1)
        env._release_active_resources(active)
        self.assertTrue(all(abs(link.service_used_mb_s) < 1e-9
                            for link in env.topology.links.values()))
        env.topology.assert_consistent()

    def test_pending_source_latency_failure_releases_both_placements(self):
        env, active, neighbor = self.fixture()
        plan = env.candidate_generator._screen(active.request, active, 0,
            (0, neighbor), (neighbor,) * 3, 0)
        self.assertIsNotNone(plan)
        env._initiate_migration(active, plan, None, 0, 0)
        self.assertIsNotNone(active.pending)
        env.time_s = .25
        env._advance_pending(.25, set())
        transferred = active.transferred_mb
        self.assertGreater(transferred, 0)
        env.cfg['network']['wireless_delay_ms'] = active.request.latency_requirement_ms + 1
        env._advance_pending(.25, set())
        self.assertNotIn(active.request.request_id, env.active)
        record = env.records[active.request.request_id]
        self.assertEqual(record.departure_reason, 'serving_route_infeasible_during_preparation')
        self.assertAlmostEqual(record.canceled_transfer_mb, transferred)
        self.assertTrue(all(abs(node.cpu_used) < 1e-9 for node in env.topology.nodes.values()))
        self.assertTrue(all(abs(link.service_used_mb_s) < 1e-9 and
                            abs(link.migration_used_mb_s) < 1e-9
                            for link in env.topology.links.values()))
        env.topology.assert_consistent()

    def test_direct_preparation_rejects_stale_access_route(self):
        env, active, neighbor = self.fixture()
        plan = env.candidate_generator._screen(active.request, active, neighbor,
            (neighbor,), (neighbor,) * 3, 0)
        active.access_node = neighbor
        env._initiate_migration(active, plan, None, 0, 0)
        self.assertIsNone(active.pending)
        self.assertTrue(env.records[active.request.request_id].continuity_failed)
        self.assertEqual(env.topology.nodes[neighbor].cpu_used, 0)


if __name__ == '__main__':
    unittest.main()
