"""Bounded nominal forecasting search; does not alter live feasibility screening.

The algorithm is the existing exact ordered-path A* with an explicit expansion
budget. Exhaustion is UNKNOWN, distinct from a completed proof of no path.
"""
from __future__ import annotations
import heapq,itertools,math
from typing import Iterable
from .experimental_guard_cached import CachedRiskAwareRetentionGuard

class ForecastBudgetExceeded(RuntimeError):
    def __init__(self, limit):
        self.expansions = int(limit)
        super().__init__(f"Forecast search reached {limit} expansions; route is unknown")

def bounded_ordered_route(
    self,
    access_node: int,
    hosts: Iterable[int],
    required_bandwidth: float = 0.0,
    credit_edges: set[tuple[int, int]] | None = None,
    maximum_expansions: int = 4096,
) -> tuple[int, ...] | None:
    targets = tuple(hosts)
    # Consecutive VNFs may share one host. Returning to a previously
    # consumed host, however, would violate the loop-free service route.
    distinct_targets = tuple(key for key, _ in itertools.groupby(targets))
    if len(distinct_targets) != len(set(distinct_targets)):
        return None
    if access_node in distinct_targets and distinct_targets[0] != access_node:
        # At a downstream host already: visiting earlier hosts and then
        # returning to source cannot be a simple route. This exact proof
        # avoids enumerating every simple prefix in a large fog graph.
        return None
    targets = distinct_targets
    credit_edges = credit_edges or set()
    reverse = {node: [] for node in self.nodes}
    for edge, link in self.links.items():
        if edge in credit_edges or link.residual_mb_s + 1e-9 >= required_bandwidth:
            reverse[edge[1]].append((edge[0], link.delay_ms))

    def remaining_cost(path, index):
        """Admissible relaxed segment costs; unreachable segments prove failure.

        Known visited nodes and out-of-order target hosts are forbidden.
        Segment interiors are relaxed to overlap, so the sum never exceeds
        the cost of a feasible loop-free completion.
        """
        current = path[-1]
        while index < len(targets) and targets[index] == current:
            index += 1
        value = 0.0
        for step in range(index, len(targets)):
            goal = targets[step]
            origin = current if step == index else targets[step - 1]
            forbidden = ((set(path) - {origin}) | set(targets[:step]) |
                         set(targets[step + 1:])) - {origin, goal}
            distances = {goal: 0.0}
            queue = [(0.0, goal)]
            found = False
            while queue:
                distance, node = heapq.heappop(queue)
                if distance > distances[node]:
                    continue
                if node == origin:
                    value += distance
                    found = True
                    break
                for predecessor, delay in reverse[node]:
                    if predecessor in forbidden:
                        continue
                    candidate = distance + delay
                    if candidate < distances.get(predecessor, float('inf')):
                        distances[predecessor] = candidate
                        heapq.heappush(queue, (candidate, predecessor))
            if not found:
                return float('inf')
        return value

    counter = itertools.count()
    initial = remaining_cost((access_node,), 0)
    if not math.isfinite(initial):
        return None
    heap = [(initial, next(counter), 0.0, (access_node,), 0)]
    expanded = 0
    if maximum_expansions < 1:
        raise ValueError("maximum_expansions must be positive")
    while heap:
        if expanded >= maximum_expansions:
            raise ForecastBudgetExceeded(maximum_expansions)
        expanded += 1
        _, _, cost, path, target_index = heapq.heappop(heap)
        current = path[-1]
        while target_index < len(targets) and targets[target_index] == current:
            target_index += 1
        if target_index == len(targets):
            return path
        current_target = targets[target_index]
        future_targets = set(targets[target_index + 1:])
        for neighbor in self.adjacency[current]:
            if neighbor in path:
                continue
            if neighbor in future_targets and neighbor != current_target:
                continue
            edge = (current, neighbor)
            if edge not in credit_edges and self.links[edge].residual_mb_s + 1e-9 < required_bandwidth:
                continue
            next_cost = cost + self.links[edge].delay_ms
            next_path = path + (neighbor,)
            bound = remaining_cost(next_path, target_index)
            if math.isfinite(bound):
                heapq.heappush(heap, (next_cost + bound, next(counter),
                                     next_cost, next_path, target_index))
    return None

_UNKNOWN = object()

class BoundedRiskAwareRetentionGuard(CachedRiskAwareRetentionGuard):
    def __init__(self, policy, environment, maximum_expansions=4096):
        super().__init__(policy, environment)
        self.maximum_forecast_expansions=int(maximum_expansions)
        if self.maximum_forecast_expansions<1:
            raise ValueError("Forecast expansion budget must be positive")
        self.forecast_budget_exhaustions=0
        self.forecast_unknown_results=0

    def _predicted_delay(self, request, hosts, horizon):
        vehicle=self.env.vehicles.get(request.vehicle_id)
        if vehicle is None:
            return math.inf
        x=vehicle.x_m+horizon*vehicle.speed_m_s*math.cos(vehicle.heading_rad)
        y=vehicle.y_m+horizon*vehicle.speed_m_s*math.sin(vehicle.heading_rad)
        access=self.env.topology.access_node(x,y)
        if access is None:
            return math.inf
        key=(access,tuple(hosts))
        if key in self.prediction_routes:
            route=self.prediction_routes.pop(key)
            self.route_cache_hits+=1
        else:
            self.route_cache_misses+=1
            try:
                route=bounded_ordered_route(self.env.topology,access,hosts,
                    maximum_expansions=self.maximum_forecast_expansions)
            except ForecastBudgetExceeded:
                route=_UNKNOWN
                self.forecast_budget_exhaustions+=1
        self.prediction_routes[key]=route
        if len(self.prediction_routes)>8192:
            self.prediction_routes.popitem(last=False)
        if route is _UNKNOWN:
            self.forecast_unknown_results+=1
            return math.nan
        if route is None:
            return math.inf
        return self.env._delay_for(request,hosts,route)

    def _eligible(self, observation, retain):
        # The existing gate treats NaN as neither safe nor a proven SLA threat.
        # Retention remains feasible; uncertain targets get ordinary live screening.
        return super()._eligible(observation,retain)
