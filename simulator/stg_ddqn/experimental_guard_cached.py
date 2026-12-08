"""Action-equivalent optimization of the diagnostic guard's static predictions.

Cache only predicted zero-bandwidth topology routes, never live service
feasibility. Topology/propagation are immutable within one experiment run.
"""
from collections import OrderedDict
import math
from .experimental_guard import RiskAwareRetentionGuard

class CachedRiskAwareRetentionGuard(RiskAwareRetentionGuard):
    def __init__(self, policy, environment):
        super().__init__(policy, environment)
        self.prediction_routes = OrderedDict()
        self.route_cache_hits = 0
        self.route_cache_misses = 0

    def _predicted_delay(self, request, hosts, horizon):
        vehicle = self.env.vehicles.get(request.vehicle_id)
        if vehicle is None:
            return math.inf
        x = vehicle.x_m + horizon * vehicle.speed_m_s * math.cos(vehicle.heading_rad)
        y = vehicle.y_m + horizon * vehicle.speed_m_s * math.sin(vehicle.heading_rad)
        access = self.env.topology.access_node(x,y)
        if access is None:
            return math.inf
        key = (access, tuple(hosts))
        if key in self.prediction_routes:
            route = self.prediction_routes.pop(key)
            self.route_cache_hits += 1
        else:
            route = self.env.topology.shortest_ordered_route(access,hosts)
            self.route_cache_misses += 1
        self.prediction_routes[key] = route
        if len(self.prediction_routes)>8192:
            self.prediction_routes.popitem(last=False)
        if route is None:
            return math.inf
        return self.env._delay_for(request, hosts, route)
