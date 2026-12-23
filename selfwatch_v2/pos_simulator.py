"""A simulated shopping day for the custody ledger and till reconciliation.

Shoppers, baskets, tills and message delivery are invented, so the truth is known.
This checks the bookkeeping rules. It says nothing about how well cameras see
takes, tills or exits.
"""
import numpy as np

from .custody_ledger import CustodyLedger, LedgerEvent
from .pos import Till, Transaction, review

SKUS = ("milk", "tea", "rice", "soap", "bread", "juice")
KINDS = dict(pay=.44, group=.08, partial=.08, walkout=.08, cancel=.06, repay=.06, late=.08, put_back=.06, unseen_take=.06)
OUTAGE = (3000., 3600., "r2")


def simulate(seed, shoppers=300):
    rng = np.random.default_rng(seed)
    ledger, till, skus, truth, messages, serial = CustodyLedger(), Till(), {}, {}, [], iter(range(10**9))
    till.outage(*OUTAGE)
    kinds, shares = zip(*KINDS.items())
    now, free = 0., {"r1": 0., "r2": 0.}

    def person(number):
        track = ("cam", "e", number)
        ledger.assign(track, number, now)
        return track

    def basket(track, count, start, kind):
        names = []
        for _ in range(count):
            name = f"item-{next(serial)}"
            skus[name], truth[name] = str(rng.choice(SKUS)), kind
            ledger.add(LedgerEvent(f"take:{name}", "take", start+len(names), track, name))
            names.append(name)
        return names

    def send(transaction, delay=0.):
        messages.append((transaction.at_s+delay+rng.uniform(0, 5), transaction))
        if rng.random() < .1:  # tills repeat messages
            messages.append((transaction.at_s+delay+rng.uniform(5, 60), transaction))

    def lines(names):
        counts = {}
        for name in names:
            counts[skus[name]] = counts.get(skus[name], 0)+1
        return tuple(sorted(counts.items()))

    for number in range(shoppers):
        now += rng.exponential(25.)
        kind = str(rng.choice(kinds, p=shares))
        track = person(number)
        names = basket(track, int(rng.integers(1, 4)), now, kind)
        everyone = [(track, names)]
        if kind == "group":
            other = person(number+100_000)
            everyone.append((other, basket(other, int(rng.integers(1, 3)), now+5, kind)))
        register = str(rng.choice(("r1", "r2")))
        at_till = max(now+60, free[register])  # a till serves one customer at a time
        leave = at_till+40
        if kind == "walkout":
            leave = now+60
        if kind == "put_back":
            for name in names:
                ledger.add(LedgerEvent(f"return:{name}", "return", now+30, track, name))
        elif kind != "walkout":
            free[register] = at_till+45
            for owner, own in everyone:
                for name in own:
                    ledger.add(LedgerEvent(f"till:{name}", "checkout", at_till, owner, name, register))
            paid = [name for _, own in everyone for name in own]
            name = f"t{number}"
            if OUTAGE[0] <= at_till <= OUTAGE[1] and register == OUTAGE[2]:
                for item in paid:
                    truth[item] = "outage"
            elif kind == "partial" and len(paid) > 1:
                truth[paid[-1]] = "unpaid"
                send(Transaction(name, 0, register, at_till+20, lines(paid[:-1])))
            elif kind == "cancel":
                send(Transaction(name, 0, register, at_till+20, lines(paid)))
                send(Transaction(name, 1, register, at_till+20, lines(paid), "cancelled"), 10)
            elif kind == "repay":
                send(Transaction(name, 0, register, at_till+20, lines(paid)))
                send(Transaction(name, 1, register, at_till+20, lines(paid), "reversed"), 5)
                send(Transaction(name+"b", 0, register, at_till+30, lines(paid)), 5)
            elif kind == "unseen_take":  # the cameras missed one item that was paid for
                extra = (*lines(paid), (str(rng.choice(SKUS)), 1))
                merged = {}
                for sku, count in extra:
                    merged[sku] = merged.get(sku, 0)+count
                send(Transaction(name, 0, register, at_till+20, tuple(sorted(merged.items()))))
            else:
                send(Transaction(name, 0, register, at_till+20, lines(paid)), 900 if kind == "late" else 0)
        for owner, _ in everyone:
            ledger.add(LedgerEvent(f"exit:{owner[2]}", "exit", leave, owner))
    # Deliver in arrival order, which is not transaction order.
    corrected = 0
    for arrives, transaction in sorted(messages, key=lambda m: m[0]):
        before = review(ledger.holdings, skus, till, arrives) if truth_is_late(transaction, arrives) else None
        if till.receive(transaction) and before is not None:
            after = review(ledger.holdings, skus, till, arrives)
            corrected += sum(before[i]["status"] == "needs_review" and after[i]["status"] == "paid" for i in before)
    final = review(ledger.holdings, skus, till, now+10_000)
    return score(truth, final, corrected)


def truth_is_late(transaction, arrives):
    return arrives-transaction.at_s > 600


EXPECTED = dict(pay="paid", group="paid", repay="paid", late="paid", unseen_take="paid", partial="paid", unpaid="needs_review",
                walkout="needs_review", cancel="needs_review", outage="payment_unknown", put_back=None)


def score(truth, final, corrected=0):
    table, wrong = {}, 0
    for item, kind in truth.items():
        got = final.get(item, {}).get("status")
        row = table.setdefault(kind, {})
        row[str(got)] = row.get(str(got), 0)+1
        wrong += got != EXPECTED[kind]
    return dict(items=len(truth), wrong=wrong, late_corrections=corrected, by_case=table)
