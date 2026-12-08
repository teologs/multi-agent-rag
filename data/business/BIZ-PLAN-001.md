---
doc_id: BIZ-PLAN-001
title: Quarterly Planning Cycle
domain: business
version: 1
authority: official
effective_date: 2025-01-20
---
# Quarterly Planning Cycle

Acme Platform plans work and budget in quarters. The cycle makes sure that projects, budgets, capacity and risk are decided together, instead of by one-off requests during the quarter.

## Timeline
All weeks are counted back from the first day of the new quarter.
- **Week -8**: the Portfolio Board publishes the list of accepted and deferred intake requests (BIZ-INTAKE-001).
- **Week -6**: the budget window opens (BIZ-BUD-001). Teams submit planned requests with a business case.
- **Week -4**: the window closes. Finance consolidates the requests.
- **Week -3**: planning workshops per department. Dependencies between teams are written down.
- **Week -2**: the Portfolio Board and the CFO review the consolidated plan against the budget. Typically 70 percent of capacity is committed to planned projects, 20 percent to operations and reliability, and 10 percent kept free for unplanned work.
- **Week -1**: the plan is published; each project gets a business owner, a project manager and a delivery team.

## Inputs every team must bring
1. The Service Catalog entries of its services, with current owner and tier (BIZ-OWN-001, BIZ-SLA-001).
2. The error budget status of each Tier 1 and Tier 2 service. A service with more than 50 percent of the budget used must reserve capacity for reliability work.
3. Open security findings and their due dates under SEC-POL-005.
4. Workflows needing annual recertification (BIZ-DATA-002).
5. Contract renewals and vendor reviews due (BIZ-VEND-001).

## Rules for the plan
- No project starts without an accepted intake and an approved budget.
- Spend above 50,000 EUR needs the approvals in BIZ-APPR-001 before the plan is published.
- Work with legal deadlines, such as a regulatory change, is planned first.
- Changes planned for the last 3 working days of the quarter in Tier 1 services are moved, because of the change freeze in BIZ-CAB-001.

## During the quarter
Project managers report status every 2 weeks as red, amber or green. A red project is reviewed by the Portfolio Board within 5 working days. Scope changes above 10 percent of the budget go back through the budget procedure. At mid-quarter, in week 6, the Board may swap or stop projects, and unused capacity is reassigned.

## Quarter close
In the last week, owners record what was delivered and the actual cost. The results feed the next quarter's capacity estimate, and open items are carried over to the next plan or closed.
