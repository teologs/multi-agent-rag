# Evaluation: default on provisional:r2 (dev)

> **PROVISIONAL: the questions are not reviewed or frozen**
> **judge not validated: eval/judge_check.yaml does not exist**
> **code has uncommitted changes**

## Run

- Items 50, runs 50, repeats 1; failed runs 0; judge errors 0
- Code 40914ae+dirty; profile a3913287a6dc; dataset 6060acf984b1
- Judge gpt-5.4 (low): judge not validated: eval/judge_check.yaml does not exist
- Models, classifier: gpt-5.4-mini (low) -> gpt-5-nano (low)
- Models, grader: gpt-5.4-nano (low) -> gpt-5-nano (low)
- Models, generator: gpt-5.4-nano (none) -> gpt-5-nano (low)
- Models, conflict: gpt-5.4-mini (low) -> gpt-5-nano (low)
- Models, synthesis: gpt-5.4-nano (none) -> gpt-5-nano (low)

## Metrics

| Metric | Value |
|---|---|
| Routing: exact domains | 66% (n=50) |
| Routing: recall | 85% (n=47) |
| Retrieval: hit@5 | 84% (n=43) |
| Retrieval: MRR | 0.68 (n=43) |
| Answer: share of key facts | 0.62 (n=43) |
| Answer: sentences supported by their citations | 74% (n=43) |
| Citations: markers that exist | 100% (n=45) |
| Citations: uncited sentences per answer | 2.56 (n=45) |
| Behaviour: as expected | 94% (n=49) |
| Conflicts: reported (detection) | 25% (n=4) |
| Conflicts: right winner, when reported | 100% (n=1) |
| Unanswerable: answered at high or medium | 50% (n=4) |
| Runs that failed | 0% (n=50) |

## Cost and speed

|  | per question |
|---|---|
| Latency p50 / p95 | 8.5 s / 15.1 s |
| LLM calls | 5.0 |
| Tokens in / out (reasoning) | 4,452 / 951 (153) |
| Cost, system (prices of 2026-12-09) | $0.0036 |
| Judge in this process | 43 calls, $0.3429 |

### By qtype

| qtype | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| conflict | 3 | 100% | 100% | 0.51 | 50% | - |
| cross_domain_rule | 4 | 50% | 100% | 0.76 | 100% | - |
| exact_id | 4 | 50% | 50% | 0.71 | 100% | - |
| false_premise | 2 | 50% | 50% | 0.38 | 100% | - |
| multi_domain | 8 | 50% | 100% | 0.71 | 100% | - |
| negation | 2 | 0% | 100% | 0.58 | 100% | - |
| numeric | 2 | 100% | 100% | 0.50 | 100% | - |
| out_of_scope | 3 | 100% | - | - | 100% | - |
| paraphrase | 8 | 75% | 88% | 0.54 | 100% | - |
| procedural | 5 | 40% | 60% | 0.51 | 100% | - |
| unanswerable | 4 | 100% | - | - | 50% | 50% |
| vague | 5 | 80% | 80% | 0.75 | 100% | - |

### By behaviour

| behaviour | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| answer | 39 | 59% | 82% | 0.63 | 100% | - |
| conflict | 4 | 75% | 100% | 0.51 | 67% | - |
| no_evidence | 4 | 100% | - | - | 50% | 50% |
| out_of_scope | 3 | 100% | - | - | 100% | - |

### By domain

| domain | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| business | 10 | 80% | 78% | 0.55 | 90% | 0% |
| compliance | 14 | 50% | 75% | 0.54 | 92% | 50% |
| multiple | 13 | 54% | 100% | 0.70 | 100% | - |
| none | 3 | 100% | - | - | 100% | - |
| technical | 10 | 80% | 78% | 0.68 | 90% | 100% |

## The 10 worst items

### conflict-05 (conflict)

- Question: Who needs to approve purchases at different cost levels and how do we handle urgent buys?
- Expected: conflict; got: business answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['BIZ-APPR-001 (official, effective 2025-03-01) says: up to 2,000 EUR = Team lead; 2,001 to 10,000 EUR = Department head; 10,001 to 50,000 EUR = Department head and Finance Director; 50,001 to 250,000 EUR = Department head, Finance Director and CFO; above 250,000 EUR = CFO and CEO (CEO informs the board).', 'BIZ-APPR-001 says approvals must be recorded in the approval portal, and e-mail/chat approvals do not count.', 'BIZ-APPR-001 says if an approver does not respond within 3 working days, the portal escalates to the next level in the table; after 5 working days the requester may ask the Finance Director to decide.', 'The newer official policy BIZ-APPR-001 wins over the older memo BIZ-MEMO-001.']
- Unsupported sentences: ['## Purchase approval by cost level (total purchase price over full term, excluding VAT)', '## How to handle urgent purchases']

### unanswerable-01 (unanswerable)

- Question: how do we handle internal network outages between services?
- Expected: no_evidence; got: technical answered/medium; conflicts 0; escalation False

### unanswerable-06 (unanswerable)

- Question: How do we handle compliance for employee health data?
- Expected: no_evidence; got: compliance answered/medium; conflicts 1; escalation True

### false_premise-02 (false_premise)

- Question: Since vendors can start providing services once approved, can I skip legal checks?
- Expected: answer; got: compliance answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['No vendor may be paid, given system access or sent data until onboarding is complete.', 'Legal and commercial is step 6: Legal reviews the contract, including the exit clause and the liability cap, before the process is complete.', 'Only after steps 1 to 7 does IT grant access.']
- Unsupported sentences: ['No—you cannot skip legal/security checks. [1][2]', '- The Production Change and Deployment Compliance Policy requires mandatory security-related checks to pass at a compliance gate, and a failed gate blocks the release (so checks can’t be bypassed even after approval). [2]']

### hw-81a1711f (procedural)

- Question: How do I roll back a service after a bad deploy?
- Expected: answer; got: technical answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['Run `rollctl rollback <service> --to-previous` to roll back to the previous version.', 'Confirm in the dashboard that traffic is back on the previous version.', 'Open an incident record if customers were affected.', 'A rollback never needs a database restore because migrations must be backward compatible for one release.', 'The previous version stays deployed (scaled to zero) for 24 hours after a full rollout, so rollback takes under two minutes.']
- Unsupported sentences: none

### procedural-compliance-01 (procedural)

- Question: How do I report a security problem that wasn't fixed on time?
- Expected: answer; got: technical answered/medium; conflicts 0; escalation False
- Facts missing or contradicted: ['Security publishes a monthly report of open findings per service and age.', 'Findings over their deadline are escalated through the ladder in BIZ-OWN-001.', 'Overdue critical findings appear in the quarterly planning inputs in BIZ-PLAN-001.']
- Unsupported sentences: ['## Report a security problem that wasn’t fixed on time', '**Verify the guidance.** The details above should be verified. [1][2]']

### paraphrase-business-03 (paraphrase)

- Question: Who needs to be involved and what info do I have to provide to get a production change approved?
- Expected: answer; got: business answered/high, compliance answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['The CAB chair is the Head of Engineering.', 'Standing CAB members are the Head of Security, a Finance representative, the customer support lead, and one delegate from each product department.', "A CAB meeting needs a quorum of 3 members including the chair or the chair's deputy.", 'A submission must include: the change description, services and expected customer impact; the rollback plan with rollctl and the rollback window; evidence that compliance checks passed; the planned time; and the communication plan if customers are affected.']
- Unsupported sentences: ['## 1) Who needs to be involved (approvers/reviewers)', '- **Two-approval requirement (mandatory for every production change):**', '- **Workflow- and business-level approvals (for Minor changes):**', '- **Privacy approvals/reviews (handled by the DPO):**', '- **Security review sign-off and additional security approvers:**', '- **Security policy exception:** approved by **Head of Security** (valid **up to 90 days**) with a **compensating control** and recorded evidence. [5]', '- **Change Advisory Board / spend / tiered service approvals:**', '- **New processing of personal data (approval chain includes business + DPO):**', '- **Hotfix/urgent changes (still require two approvals, with flexibility for the second reviewer):**', '- **Exception to the two-approval rule (only by Head of Security):**', '- Requires **written approval of the Head of Security**, valid for **at most 90 days**,', '## 2) What information you must provide to get production change approval', '### A) Information needed to satisfy the mandatory repository approvals', 'To meet the production deployment requirements, you must ensure that:', '- **Two required approvals are recorded in the repository**:', '### B) Information required for audit logging', 'For the approvals to be auditable, the following must be written to the audit log (CMP-AUD-001):', '### C) Privacy and security inputs that determine whether additional reviews (DPO/DPIA/Security) are required', 'You must provide enough material for the privacy and security reviewers to perform their checks:', '- If you are requesting an **exception to a security policy**, approval is by **Head of Security**, supported by a **compensating control** with recorded evidence. [5]', '### D) Timing/eligibility dependencies (what to plan for)', '## 3) If you want, I can tailor this', 'Tell me whether the change is a **Minor change**, **Normal first production deployment**, **Tier 1**, involves **personal data**, **restricted data**, **new external vendor access**, or is a **hotfix/urgent change**—and I’ll list exactly which approvers you’ll need based on those categories. [3][4][5]']

### vague-compliance-01 (vague)

- Question: how do we keep api calls safe from being hacked?
- Expected: answer; got: technical answered/medium; conflicts 0; escalation False
- Facts missing or contradicted: ['External API clients must use OAuth 2.0 access tokens with a maximum lifetime of 15 minutes, with least-privilege scopes.', 'Service-to-service calls must use mTLS and an AuthorizationPolicy, and all external traffic must use TLS 1.2 or higher.']
- Unsupported sentences: ['To keep API calls safe from being hacked, follow these controls:', 'Please verify these recommendations because the underlying findings have medium confidence. [1]']

### conflict-03 (conflict)

- Question: How long should I keep customer support tickets before deleting them?
- Expected: conflict; got: compliance answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['CMP-RET-001 says support tickets with personal data are kept for 3 years starting from ticket closure.', 'The winning rule is CMP-RET-002, the support-specific official standard for support records.']
- Unsupported sentences: none

### multi_domain-04 (multi_domain)

- Question: How do we handle major outages for different service levels and who manages the communication and review afterwards?
- Expected: answer; got: business answered/high, technical answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['For a SEV-1 outage, Tier 2 response time is 30 minutes.', 'For a SEV-1 outage, Tier 3 response time is next business day.', 'The incident commander coordinates the incident.', 'The operations lead changes the systems.', 'After resolution, a post-incident review must be written within 5 working days.']
- Unsupported sentences: ['## Handling major outages by service level', '## Who manages communication and the post-outage review', '## Post-outage review ownership', '- **Not available** (no findings specified who performs the review afterwards).']

