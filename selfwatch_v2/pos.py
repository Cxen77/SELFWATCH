"""Till transactions and exit review.

A review entry means only that no payment record explains an item yet. It never
states that something was stolen. When the till feed was down, the answer is
"payment unknown", not "unpaid".
"""
from dataclasses import dataclass
import math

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


def review(holdings, skus, till, now, *, window_s=300., grace_s=60.):
    """Explain every item that reached a till or left the store.

    Matching is by product, register and time, not by person, so one person may
    pay for a group. Each paid unit explains one item only. Items that reached the
    till claim units first; an item that never did can only use what is left over,
    and is reported as a weak match for staff to see.
    """
    units = [(t, sku) for t in till.latest.values() if t.status == "completed" for sku, n in t.lines for _ in range(n)]
    result = {}
    order = sorted((h for h in holdings.values() if h.state in ("checkout", "exited")),
                   key=lambda h: (h.register is None, h.since_s, h.item_id))
    for holding in order:
        sku = skus.get(holding.item_id)
        options = [(abs(t.at_s-holding.since_s), t.transaction_id, i) for i, (t, unit) in enumerate(units)
                   if unit == sku and sku is not None and abs(t.at_s-holding.since_s) <= window_s
                   and holding.register in (None, t.register)]
        base = dict(person=holding.person, sku=sku, evidence=holding.evidence)
        if options:
            _, transaction, index = min(options)
            units.pop(index)
            result[holding.item_id] = dict(base, status="paid" if holding.register else "paid_weak_match",
                                           transaction_id=transaction)
        elif sku is None:
            result[holding.item_id] = dict(base, status="unknown_product")
        elif till.down(holding.since_s-window_s, holding.since_s+grace_s, holding.register):
            result[holding.item_id] = dict(base, status="payment_unknown")
        elif holding.state == "checkout" or now < holding.since_s+grace_s:
            result[holding.item_id] = dict(base, status="pending")
        else:
            result[holding.item_id] = dict(base, status="needs_review")
    return result
