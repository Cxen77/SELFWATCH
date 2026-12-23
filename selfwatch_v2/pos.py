"""Till transactions and exit review.

A review entry means only that no payment record explains an item yet. It never
states that something was stolen. When the till feed was down, the answer is
"payment unknown", not "unpaid".
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

BLOCKED = 1e9

STATUSES = ("completed", "cancelled", "reversed")


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    revision: int
    register: str
    at_s: float
    lines: tuple  # (sku, quantity)
    status: str = "completed"

    def __post_init__(self):
        if (not self.transaction_id or self.revision < 0 or not math.isfinite(self.at_s) or self.status not in STATUSES
                or any(not sku or type(n) is not int or n < 1 for sku, n in self.lines)):
            raise ValueError("Invalid transaction")


class Till:
    """Latest revision of every transaction. Repeats and out-of-order delivery are safe."""
    def __init__(self):
        self.latest, self.outages = {}, []

    def receive(self, transaction):
        """Return True when this changes what is known."""
        known = self.latest.get(transaction.transaction_id)
        if known and transaction.revision == known.revision and transaction != known:
            raise ValueError(f"Conflicting revision of {transaction.transaction_id}")
        if known and transaction.revision <= known.revision:
            return False
        self.latest[transaction.transaction_id] = transaction
        return True

    def outage(self, start_s, end_s, register=None):
        if not start_s < end_s:
            raise ValueError("Invalid outage")
        self.outages.append((start_s, end_s, register))

    def down(self, start_s, end_s, register=None):
        return any(a <= end_s and b >= start_s and (r is None or register is None or r == register)
                   for a, b, r in self.outages)


def _pairs(cost):
    return [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < BLOCKED] if cost.size else []


def review(holdings, skus, till, now, *, window_s=300., grace_s=60., visit_gap_s=15., skew_s=5.):
    """Explain every item that reached a till or left the store.

    Items presented together at one register form a till visit, and a visit is
    explained by one transaction at that register: the nearest in time that
    contains any of its products. So one person may pay for a group, but an unpaid
    basket cannot borrow the next customer's payment. Within the visit each paid
    unit explains one item. An item that never reached a till can only use units
    nobody else needed, and is reported as a weak match for staff to see. A visit
    paid in two transactions is not handled: the second part goes to review.
    """
    done = sorted((t for t in till.latest.values() if t.status == "completed"), key=lambda t: (t.at_s, t.transaction_id))
    shown = sorted((h for h in holdings.values() if h.state in ("checkout", "exited")), key=lambda h: (h.since_s, h.item_id))
    visits = []
    for holding in sorted((h for h in shown if h.register), key=lambda h: (h.register, h.till_s, h.item_id)):
        if visits and visits[-1][0].register == holding.register and holding.till_s-visits[-1][-1].till_s <= visit_gap_s:
            visits[-1].append(holding)
        else:
            visits.append([holding])
    cost = np.full((len(visits), len(done)), BLOCKED)
    for i, visit in enumerate(visits):
        wanted = {skus.get(h.item_id) for h in visit}
        for j, transaction in enumerate(done):
            gap = transaction.at_s-visit[0].till_s  # payment follows scanning, allowing for clock skew
            if transaction.register == visit[0].register and -skew_s <= gap <= window_s and wanted & {sku for sku, _ in transaction.lines}:
                cost[i, j] = abs(gap)
    left = [dict(t.lines) for t in done]  # units not yet used, per transaction
    result, paid = {}, {}
    for i, j in _pairs(cost):
        for holding in visits[i]:
            sku = skus.get(holding.item_id)
            if left[j].get(sku, 0) > 0:
                left[j][sku] -= 1
                paid[holding.item_id] = "paid", done[j].transaction_id
    spare = [(t, sku) for t, units in zip(done, left) for sku, n in units.items() for _ in range(n)]
    walked = [h for h in shown if not h.register]
    cost = np.full((len(walked), len(spare)), BLOCKED)
    for i, holding in enumerate(walked):
        for j, (transaction, sku) in enumerate(spare):
            if sku == skus.get(holding.item_id) and abs(transaction.at_s-holding.since_s) <= window_s:
                cost[i, j] = abs(transaction.at_s-holding.since_s)
    for i, j in _pairs(cost):
        paid[walked[i].item_id] = "paid_weak_match", spare[j][0].transaction_id
    for holding in shown:
        sku = skus.get(holding.item_id)
        base = dict(person=holding.person, candidates=holding.candidates, sku=sku, evidence=holding.evidence)
        if holding.item_id in paid:
            result[holding.item_id] = dict(base, status=paid[holding.item_id][0], transaction_id=paid[holding.item_id][1])
        elif sku is None:
            result[holding.item_id] = dict(base, status="unknown_product")
        elif till.down(holding.since_s-window_s, holding.since_s+grace_s, holding.register):
            result[holding.item_id] = dict(base, status="payment_unknown")
        elif holding.state == "checkout" or now < holding.since_s+grace_s:
            result[holding.item_id] = dict(base, status="pending")
        else:
            result[holding.item_id] = dict(base, status="needs_review")
    return result
