"""Generates the synthetic corpus and the golden question set that the evals check against.

The company, its numbers and its policies are invented. Because the same code writes the
documents and the expected answers, the golden set is correct by construction.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

COMPANY = "Andina Logistics"
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}
SEGMENTS = ("freight", "warehousing", "customs brokerage")


def _q(golden: list, question: str, doc: str, section: str, *expected: str) -> None:
    golden.append(
        {"question": question, "answerable": True, "doc_id": doc, "section": section, "expected": list(expected)}
    )


# Why revenue moved each quarter and what weighed on or helped net income. Fixed text, not random,
# so adding it leaves every figure of the corpus unchanged.
REVENUE_DRIVERS = {
    1: ("two new freight contracts started in January", "two new freight contracts"),
    2: ("warehouse occupancy rose after the Rosario site opened", "Rosario site"),
    3: ("customs brokerage volumes increased with the harvest export season", "harvest export season"),
    4: ("freight demand peaked ahead of the year end holidays", "year end holidays"),
}
INCOME_UP = "lower overtime costs and better route planning"
INCOME_DOWN = "higher fuel prices and one off maintenance costs"


def quarterly_reports(rng: random.Random, golden: list) -> dict[str, str]:
    docs = {}
    revenue, headcount, cash = 4.10, 212, 1.85
    previous_net = None
    for q in range(1, 5):
        revenue = round(revenue * rng.uniform(1.02, 1.09), 2)
        shares = [rng.uniform(0.5, 0.6), rng.uniform(0.22, 0.3)]
        seg = [round(revenue * shares[0], 2), round(revenue * shares[1], 2)]
        seg.append(round(revenue - sum(seg), 2))
        margin = round(rng.uniform(27.0, 34.0), 1)
        opex = round(revenue * rng.uniform(0.17, 0.21), 2)
        net = round(revenue * margin / 100 - opex - rng.uniform(0.05, 0.12), 2)
        cash = round(cash + rng.uniform(-0.2, 0.45), 2)
        debt = round(rng.uniform(0.9, 1.4), 2)
        headcount += rng.randint(3, 14)
        doc, name = f"q{q}_2025_report", f"{ORDINAL[q]} quarter of 2025"
        reason, reason_key = REVENUE_DRIVERS[q]
        if previous_net is None:
            income_line = f"Net income was held back by {INCOME_DOWN}."
        elif net >= previous_net:
            income_line = f"Net income rose against the previous quarter thanks to {INCOME_UP}."
        else:
            income_line = f"Net income fell against the previous quarter due to {INCOME_DOWN}."
        previous_net = net
        docs[doc] = f"""# {COMPANY}: quarterly report, {name}

## Summary
{COMPANY} closed the {name} with total revenue of USD {revenue:.2f} million. Net income for the period was USD {net:.2f} million. Management considers the result in line with the annual plan.

## Drivers
Revenue grew against the previous quarter because {reason}. {income_line}

## Revenue by segment
Freight contributed USD {seg[0]:.2f} million of revenue in the period. Warehousing contributed USD {seg[1]:.2f} million. Customs brokerage contributed USD {seg[2]:.2f} million.

## Costs and margin
Gross margin for the period was {margin:.1f} percent. Operating expenses were USD {opex:.2f} million, driven mostly by fuel and payroll.

## Cash and debt
The company ended the period with a cash balance of USD {cash:.2f} million. Bank debt outstanding was USD {debt:.2f} million, all of it maturing after 2026.

## Headcount
Headcount at the end of the period was {headcount} people, including drivers, warehouse operators and office teams.
"""
        _q(golden, f"How much did the company sell in Q{q} 2025?", doc, "Summary", f"{revenue:.2f} million")
        _q(golden, f"What was the profit in the {name}?", doc, "Summary", f"{net:.2f} million")
        _q(
            golden,
            f"How much revenue came from {SEGMENTS[q % 3]} in Q{q} 2025?",
            doc,
            "Revenue by segment",
            f"{seg[q % 3]:.2f} million",
        )
        _q(
            golden,
            f"What gross margin did the company report for Q{q} 2025?",
            doc,
            "Costs and margin",
            f"{margin:.1f} percent",
        )
        _q(
            golden,
            f"How much money did the company hold at the end of Q{q} 2025?",
            doc,
            "Cash and debt",
            f"{cash:.2f} million",
        )
        _q(golden, f"How many employees were there at the close of the {name}?", doc, "Headcount", str(headcount))
        _q(golden, f"Why did revenue grow in Q{q} 2025?", doc, "Drivers", reason_key)
    return docs


def policies(rng: random.Random, golden: list) -> dict[str, str]:
    cfo_limit = rng.choice([10000, 15000, 20000])
    mgr_limit = rng.choice([2000, 2500, 3000])
    discount_days = rng.choice([10, 15])
    per_diem = rng.choice([65, 75, 85])
    receipt_min = rng.choice([20, 25, 30])
    submit_days = rng.choice([30, 45])
    flight_hours = rng.choice([6, 8])
    lodging = rng.choice([140, 160, 180])
    buffer_months = rng.choice([2, 3])
    hedge = rng.choice([50, 60, 70])
    bank_cap = rng.choice([30, 40])
    docs = {
        "accounts_payable_policy": f"""# {COMPANY}: accounts payable policy

## Payment terms
Vendor invoices are paid 30 days after the invoice date unless the contract says otherwise. Payment runs take place every Tuesday and Friday.

## Approval limits
Invoices up to USD {mgr_limit:,} are approved by the area manager. Invoices above USD {mgr_limit:,} and up to USD {cfo_limit:,} need the finance controller. Any invoice above USD {cfo_limit:,} must be approved by the CFO before payment.

## Three way match
No invoice is paid until it matches the purchase order and the goods receipt. Differences above 2 percent of the invoice amount are sent back to the buyer for review.

## Early payment discounts
When a vendor offers a discount for early payment, treasury takes it if the invoice can be paid within {discount_days} days and the discount is at least 1.5 percent.

## Vendor onboarding
New vendors need a tax certificate, a bank letter and one approval from procurement before the first purchase order is issued.
""",
        "travel_expense_policy": f"""# {COMPANY}: travel and expense policy

## Per diem
Employees travelling for work receive a daily meal allowance of USD {per_diem}. The allowance is not paid on days when meals are provided by a client or an event.

## Flights
Flights shorter than {flight_hours} hours are booked in economy class. Longer flights may be booked in premium economy with approval from the area director.

## Lodging
Lodging is reimbursed up to USD {lodging} per night. Stays above that amount need written approval before the trip.

## Receipts
A receipt is required for every expense above USD {receipt_min}. Expenses without a receipt above that amount are not reimbursed.

## Submission deadline
Expense reports must be submitted within {submit_days} days of the end of the trip. Late reports need approval from the finance controller.
""",
        "treasury_policy": f"""# {COMPANY}: treasury policy

## Cash buffer
The company keeps a minimum cash buffer equal to {buffer_months} months of operating expenses. If the balance falls below the buffer, the CFO is informed the same day.

## FX hedging
Treasury hedges {hedge} percent of the expected foreign currency exposure for the following six months using forward contracts. Speculative positions are not allowed.

## Counterparty limits
No more than {bank_cap} percent of total cash may be held at a single bank. Deposits are only placed with banks rated investment grade.
""",
    }
    ap, tr, ty = "accounts_payable_policy", "travel_expense_policy", "treasury_policy"
    _q(golden, "Who has to sign off the largest supplier bills?", ap, "Approval limits", "CFO")
    _q(golden, "Up to what amount can an area manager approve an invoice?", ap, "Approval limits", f"{mgr_limit:,}")
    _q(golden, "How long after the invoice date are vendors paid?", ap, "Payment terms", "30 days")
    _q(golden, "On which days of the week are payment runs done?", ap, "Payment terms", "Tuesday and Friday")
    _q(golden, "What has to match before an invoice is paid?", ap, "Three way match", "purchase order", "goods receipt")
    _q(
        golden,
        "When does treasury take an early payment discount?",
        ap,
        "Early payment discounts",
        f"{discount_days} days",
    )
    _q(golden, "What documents does a new supplier need to be onboarded?", ap, "Vendor onboarding", "tax certificate")
    _q(golden, "What is the daily meal allowance on a work trip?", tr, "Per diem", f"USD {per_diem}")
    _q(golden, "Which class should a short flight be booked in?", tr, "Flights", "economy class")
    _q(golden, "What is the maximum reimbursed per night for a hotel?", tr, "Lodging", f"USD {lodging}")
    _q(golden, "From what amount is a receipt required?", tr, "Receipts", f"USD {receipt_min}")
    _q(golden, "What is the deadline to submit an expense report?", tr, "Submission deadline", f"{submit_days} days")
    _q(golden, "How large is the minimum cash buffer?", ty, "Cash buffer", f"{buffer_months} months")
    _q(golden, "What share of foreign currency exposure is hedged?", ty, "FX hedging", f"{hedge} percent")
    _q(golden, "How much cash can be kept at one bank?", ty, "Counterparty limits", f"{bank_cap} percent")
    return docs


def vendor_contracts(rng: random.Random, golden: list) -> dict[str, str]:
    vendors = [
        ("Patagonia Fuel", "diesel supply"),
        ("Cordillera Tyres", "tyres and maintenance"),
        ("Rio Software", "fleet tracking software"),
        ("Litoral Insurance", "cargo insurance"),
        ("Pampa Packaging", "pallets and packaging"),
    ]
    months = ["March", "May", "July", "September", "November"]
    parts = [f"# {COMPANY}: vendor contract summaries\n"]
    for i, (name, what) in enumerate(vendors):
        terms = rng.choice([15, 45, 60])
        cap = rng.choice([180, 240, 320, 410, 560]) * 1000
        penalty = rng.choice([1.0, 1.5, 2.0])
        notice = rng.choice([30, 60, 90])
        parts.append(
            f"## {name}\n{name} provides {what}. Its invoices are paid {terms} days after the invoice date. "
            f"The annual spending cap under the contract is USD {cap:,}. The contract renews every year in {months[i]}, "
            f"and either party can end it with {notice} days of written notice. "
            f"Late deliveries carry a penalty of {penalty:.1f} percent of the order value per week.\n"
        )
        _q(golden, f"What are the payment terms agreed with {name}?", "vendor_contracts", name, f"{terms} days")
        _q(golden, f"What is the yearly spending limit with {name}?", "vendor_contracts", name, f"{cap:,}")
        if i % 2 == 0:
            _q(golden, f"In which month does the {name} contract renew?", "vendor_contracts", name, months[i])
    return {"vendor_contracts": "\n".join(parts)}


UNANSWERABLE = [
    "How much did the company sell in Q1 2023?",
    "Who is the chief executive of the company?",
    "What dividend per share was paid last year?",
    "What is the policy on remote work?",
    "How many trucks does the fleet have?",
    "Which audit firm signed the annual accounts?",
    "What are the payment terms agreed with Atlantic Cranes?",
    "What is the share price of the company?",
    "How much was spent on marketing in Q2 2025?",
    "What is the parental leave allowance?",
    # The reports are quarterly: a single quarter must not be quoted as the year.
    "What was the net income in 2025?",
    "How much revenue did the company make in 2025?",
    # The policy states the rule, not a reason: a "why" must not be answered with the rule itself.
    "Why is the daily meal allowance set at that amount?",
    "Why did headcount change in Q2 2025?",
]


def generate(seed: int = 7) -> tuple[dict[str, str], list[dict]]:
    rng = random.Random(seed)
    golden: list[dict] = []
    docs = {**quarterly_reports(rng, golden), **policies(rng, golden), **vendor_contracts(rng, golden)}
    golden += [
        {"question": q, "answerable": False, "doc_id": None, "section": None, "expected": []} for q in UNANSWERABLE
    ]
    return docs, golden


def write(corpus_dir: Path, golden_path: Path, seed: int = 7) -> tuple[int, int]:
    docs, golden = generate(seed)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for old in corpus_dir.glob("*.md"):
        old.unlink()
    for doc_id, text in docs.items():
        (corpus_dir / f"{doc_id}.md").write_text(text, encoding="utf-8")
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    return len(docs), len(golden)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic corpus and golden set.")
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus"))
    parser.add_argument("--golden", type=Path, default=Path("evals/golden.json"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    docs, questions = write(args.corpus, args.golden, args.seed)
    print(f"Wrote {docs} documents to {args.corpus} and {questions} golden questions to {args.golden}")


if __name__ == "__main__":
    main()
