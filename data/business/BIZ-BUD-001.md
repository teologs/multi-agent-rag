---
doc_id: BIZ-BUD-001
title: Budget Request Procedure
domain: business
version: 1
authority: official
effective_date: 2025-03-20
---
# Budget Request Procedure

This procedure applies when a team needs money that is not in its approved annual budget or in the current quarterly plan. Planned spend does not need a budget request; it needs only the approval from BIZ-APPR-001.

## Two kinds of request
- **Planned**: submitted during quarterly planning (BIZ-PLAN-001). The submission window opens 6 weeks before a quarter starts and closes 4 weeks before.
- **Unplanned**: submitted at any time, but only for a new legal duty, a security finding that cannot wait, a customer commitment or an incident-driven investment.

## Contents of a request
1. Amount in EUR, split into one-off and recurring costs, with the recurring cost shown per year.
2. The business case: benefit, payback period, and what happens if the request is rejected.
3. The cost centre and the business owner.
4. The intake reference from BIZ-INTAKE-001. A request without an accepted intake is not considered.
5. For infrastructure cost, a capacity estimate agreed with the platform team (for example autoscaling limits as in TECH-K8S-001).

## Who decides
The same thresholds as BIZ-APPR-001 apply to the total value. In addition:
- Unplanned requests above 10,000 EUR need the Finance Director to confirm that funds are available.
- Requests above 50,000 EUR go to the monthly Finance Review, held on the second Wednesday of each month.
- The contingency fund holds 5 percent of the annual budget of each department. It can be used only for unplanned requests and is released by the Finance Director.

## Timelines
Finance answers an unplanned request of up to 10,000 EUR within 3 working days. Larger requests wait for the next Finance Review unless the CFO accepts an urgent decision.

## After approval
Finance opens a purchase order. The team must report actual against requested cost monthly; an overrun above 10 percent needs a new approval at the level of the new total. Unused approved budget expires at the end of the financial year, 31 December, and does not roll over.

## Cost allocation
Shared platform costs are allocated to teams by resource usage reported from the Kubernetes clusters. A team that disputes an allocation raises it with Finance within 30 days of the monthly report.

## Related documents
- Travel and expense reimbursement is covered by BIZ-TRAVEL-001.
