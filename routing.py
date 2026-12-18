import json

import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment


def read_json(path):
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def load_matrix(data, ids):
    matrix = np.asarray(np.load(data / "durations_uint16.npy", mmap_mode="r"))
    if matrix.shape != (len(ids), len(ids)) or matrix.dtype != np.uint16 or matrix.diagonal().any():
        raise ValueError("Некорректный формат матрицы")
    return matrix


@njit
def nearest_neighbor(nodes, d):
    r = np.zeros(len(nodes) + 2, np.int64)
    left = nodes.copy()
    for i in range(len(nodes)):
        j = i
        for k in range(i + 1, len(nodes)):
            if d[r[i], left[k]] < d[r[i], left[j]]:
                j = k
        r[i + 1] = left[j]
        left[i], left[j] = left[j], left[i]
    return r


@njit
def two_opt(r, d, steps=100):
    n = len(r) - 1
    # Разворот меняет направление всех внутренних дуг.
    prefix = np.zeros(n, np.int64)
    for _ in range(steps):
        for i in range(1, n):
            a, b = r[i - 1], r[i]
            prefix[i] = prefix[i - 1] + np.int64(d[b, a]) - np.int64(d[a, b])
        best = 0
        lo = hi = 0
        for i in range(1, n - 1):
            a, b = r[i - 1], r[i]
            base = prefix[i] + np.int64(d[a, b])
            for j in range(i + 1, n):
                c, e = r[j], r[j + 1]
                delta = (
                    prefix[j] - base + np.int64(d[a, c]) + np.int64(d[b, e]) - np.int64(d[c, e])
                )
                if delta < best:
                    best, lo, hi = delta, i, j
        if best == 0:
            break
        r[lo : hi + 1] = r[lo : hi + 1][::-1].copy()
    return r


@njit
def relocate(r, d):
    for _ in range(6):
        changed = False
        for size in (1, 2, 3, 5):
            for i in range(1, len(r) - size):
                a, b, c, e = r[i - 1], r[i], r[i + size - 1], r[i + size]
                cut = d[a, e] - d[a, b] - d[c, e]
                best = 0
                pos = i
                for j in range(1, len(r)):
                    if i <= j <= i + size:
                        continue
                    u, v = r[j - 1], r[j]
                    delta = cut + d[u, b] + d[c, v] - d[u, v]
                    if delta < best:
                        best, pos = delta, j
                if best < 0:
                    chain = r[i : i + size].copy()
                    if pos < i:
                        r[pos + size : i + size] = r[pos:i].copy()
                    else:
                        r[i : pos - size] = r[i + size : pos].copy()
                        pos -= size
                    r[pos : pos + size] = chain
                    changed = True
        if not changed:
            break
    return r


@njit
def insert_nodes(r, nodes, d):
    out = np.empty(len(r) + len(nodes), np.int64)
    out[: len(r)] = r
    n = len(r)
    for x in nodes:
        best = 10**9
        pos = 1
        for i in range(1, n):
            a, b = out[i - 1], out[i]
            extra = np.int64(d[a, x]) + np.int64(d[x, b]) - np.int64(d[a, b])
            if extra < best:
                best, pos = extra, i
        for j in range(n, pos, -1):
            out[j] = out[j - 1]
        out[pos] = x
        n += 1
    return out


def polish(r, durations):
    nodes = r[:-1]
    d = durations[np.ix_(nodes, nodes)].astype(np.int32)
    path = np.arange(len(r))
    path[-1] = 0
    for _ in range(2):
        two_opt(path, d)
        relocate(path, d)
    return nodes[path]


class Routing:

    def __init__(self, orders, staff, matrix, depot_seconds=0):
        self.ids = np.array(sorted(orders))
        self.warehouse = staff["Warehouse"]["ID"]
        if (
            self.ids[0] != 0
            or orders[0] != staff["Warehouse"]["MpId"]
            or self.warehouse in orders
        ):
            raise ValueError("Проверьте ID склада")
        self.d = matrix
        self.fee = depot_seconds
        shift = staff["CourierTimeWork"]
        self.limit = min(43200, shift["TSEnd"] - shift["TSStart"])
        if not 0 <= self.fee < self.limit:
            raise ValueError("Недопустимое время на складе")
        zones, inverse = np.unique([orders[i] for i in self.ids[1:]], return_inverse=True)
        self.mp = np.r_[-1, inverse]
        self.groups = [np.flatnonzero(self.mp == m) for m in range(len(zones))]
        self.counts = np.bincount(inverse)
        self.couriers = [c["ID"] for c in staff["Couriers"]]
        service = []
        for c in staff["Couriers"]:
            times = {s["MpID"]: s["ServiceTime"] for s in c["ServiceTimeInMps"]}
            service.append([times[m] for m in zones])
        self.service = np.asarray(service, dtype=np.int64)
        self.work = self.service * self.counts
        self.reps = np.array([self.medoid(g) for g in self.groups])
        self.direct = self.d[np.ix_(self.reps, self.reps)].astype(np.int32)
        self.near = (self.direct + self.direct.T) / 2

    def medoid(self, group):
        d = self.d[np.ix_(group, group)]
        return group[(d.sum(axis=0) + d.sum(axis=1)).argmin()]

    def polygons(self, r):
        return np.unique(self.mp[r[1:-1]])

    def travel(self, r):
        return int(self.d[r[:-1], r[1:]].sum(dtype=np.int64))

    def duration(self, r, c):
        if len(r) == 2:
            return 0
        return self.travel(r) + int(self.service[c, self.mp[r[1:-1]]].sum()) + self.fee

    def times(self, plan):
        return {c: self.duration(r, c) for c, r in plan.items()}

    def assign(self, paths):
        if not paths:
            return {}, []
        cost = np.column_stack(
            [
                self.travel(r) + self.fee + self.work[:, self.polygons(r)].sum(axis=1)
                for r in paths
            ]
        )
        value = cost - 3000 * np.array([len(r) - 2 for r in paths])
        # Приоритет назначений без превышения смены.
        priority = 1 + int(np.ptp(value)) * min(value.shape)
        rows, cols = linear_sum_assignment(value + priority * (cost > self.limit))
        plan = {int(c): paths[j] for c, j in zip(rows, cols)}
        pending = [m for j, r in enumerate(paths) if j not in cols for m in self.polygons(r)]
        return plan, pending

    def initial(self, clusters):
        paths = [
            nearest_neighbor(np.concatenate([self.groups[m] for m in cl]), self.d)
            for cl in clusters
        ]
        return self.fix_overtime(*self.assign(paths))

    def intra(self, plan):
        return self.assign([polish(r, self.d) for r in plan.values()])[0]

    def destination(self, plan, times, m, nodes, source=None, idle=False):
        best = None
        for c, r in plan.items():
            if c == source or times[c] + self.work[c, m] > self.limit:
                continue
            trial = insert_nodes(r, nodes, self.d)
            total = self.duration(trial, c)
            delta = total - times[c]
            if total <= self.limit and (best is None or delta < best[0]):
                best = delta, c, trial
        if idle and len(plan) < len(self.couriers):
            free = set(range(len(self.couriers))) - plan.keys()
            c = min(free, key=lambda i: (self.work[i, m], i))
            trial = polish(nearest_neighbor(nodes, self.d), self.d)
            total = self.duration(trial, c)
            if total <= self.limit and (best is None or total < best[0]):
                best = total, c, trial
        return best

    def fix_overtime(self, plan, pending):
        plan = plan.copy()
        pending = list(pending)
        for c, r in list(plan.items()):
            while self.duration(r, c) > self.limit:
                m = min(self.polygons(r), key=lambda i: self.duration(r[self.mp[r] != i], c))
                pending.append(m)
                r = r[self.mp[r] != m]
            if len(r) > 2:
                plan[c] = r
            else:
                del plan[c]
        for m in sorted(pending, key=lambda i: -self.counts[i]):
            choice = self.destination(plan, self.times(plan), m, self.groups[m], idle=True)
            if choice:
                _, c, trial = choice
                plan[c] = trial
        return plan

    def transfer(self, plan, keep_all=False):
        plan = plan.copy()
        times = self.times(plan)
        for c in sorted(plan, key=times.get):
            for m in self.polygons(plan[c]):
                r = plan[c]
                take = self.mp[r] == m
                rest = r[~take]
                new = self.duration(rest, c)
                if new > self.limit or (keep_all and len(rest) == 2):
                    continue
                choice = self.destination(plan, times, m, r[take], source=c)
                if choice and new + choice[0] < times[c]:
                    delta, b, updated = choice
                    plan[b] = updated
                    times[b] += delta
                    times[c] = new
                    if len(rest) == 2:
                        del plan[c]
                    else:
                        plan[c] = rest
        return self.intra(plan)

    def consolidate(self, plan):
        for c, t in sorted(self.times(plan).items(), key=lambda x: x[1]):
            if t > 0.72 * self.limit:
                break
            trial = plan.copy()
            r = trial.pop(c)
            times = self.times(trial)
            for m in sorted(self.polygons(r), key=lambda m: -self.work[c, m]):
                choice = self.destination(trial, times, m, r[self.mp[r] == m])
                if choice is None:
                    break
                delta, b, updated = choice
                trial[b] = updated
                times[b] += delta
            else:
                if sum(times.values()) < sum(self.times(plan).values()):
                    plan = trial
        return plan

    def exchange(self, plan):
        plan = plan.copy()
        owner = np.full(len(self.groups), -1)
        for c, r in plan.items():
            owner[self.polygons(r)] = c
        times = self.times(plan)
        for m, c in enumerate(owner):
            if c < 0:
                continue
            for n in np.argsort(self.near[m])[:12]:
                b = owner[n]
                if b < 0 or b == c:
                    continue
                r, s = plan[c], plan[b]
                x = insert_nodes(r[self.mp[r] != m], s[self.mp[s] == n], self.d)
                y = insert_nodes(s[self.mp[s] != n], r[self.mp[r] == m], self.d)
                tx, ty = self.duration(x, c), self.duration(y, b)
                if max(tx, ty) <= self.limit and tx + ty < times[c] + times[b]:
                    owner[m], owner[n] = b, c
                    plan[c], plan[b] = x, y
                    times[c], times[b] = tx, ty
                    break
        return plan

    def inter(self, plan, keep_all=False):
        for step in range(5):
            if step >= 3:
                if not keep_all:
                    plan = self.consolidate(plan)
                plan = self.exchange(plan)
            plan = self.transfer(plan, keep_all)
        return plan

    def balance(self, plan, target=1.4, growth=0.01):
        plan = plan.copy()
        times = self.times(plan)
        budget = sum(times.values()) * (1 + growth)
        for _ in range(150):
            if len(plan) < 2:
                break
            b = min(times, key=times.get)
            longest = max(times.values())
            ratio = longest / times[b]
            if ratio <= target:
                break
            zone = self.polygons(plan[b])
            options = []
            for c, r in plan.items():
                donor = self.polygons(r)
                if c != b and len(donor) > 1 and times[c] > times[b]:
                    for m in donor:
                        cost = self.near[m, zone].min() + self.work[b, m] - self.work[c, m]
                        options.append((cost, c, m))
            best = None
            for rank, (_, c, m) in enumerate(sorted(options)):
                if rank >= 200 and best is not None:
                    break
                r = plan[c]
                take = self.mp[r] == m
                rest = r[~take]
                trial = insert_nodes(plan[b], r[take], self.d)
                new = times.copy()
                new[c] = self.duration(rest, c)
                new[b] = self.duration(trial, b)
                score = sum(new.values())
                new_ratio = max(new.values()) / min(new.values())
                if max(new.values()) <= self.limit and new_ratio < ratio and score <= budget:
                    gain = min(new[b], new[c], longest / target) - times[b]
                    key = (score - sum(times.values())) / max(gain, 1), new_ratio
                    if best is None or key < best[0]:
                        best = key, c, rest, trial, new
            if best is None:
                break
            _, c, rest, trial, times = best
            plan[c], plan[b] = rest, trial
        return plan

    def export(self, plan):
        assigned = set()
        rows = []
        for c, r in sorted(plan.items()):
            if r[0] != 0 or r[-1] != 0:
                raise ValueError("Маршрут должен начинаться и заканчиваться на складе")
            stops = self.ids[r[1:-1]].tolist()
            assigned.update(stops)
            rows.append(
                {
                    "CourierID": self.couriers[c],
                    "Route": [self.warehouse, *stops, self.warehouse],
                }
            )
        return {
            "Routes": rows,
            "UnassignedOrders": sorted(set(self.ids[1:].tolist()) - assigned),
        }
