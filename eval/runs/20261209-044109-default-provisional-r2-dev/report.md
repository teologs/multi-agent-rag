# Evaluation: default on provisional:r2 (dev)

> **PROVISIONAL: the questions are not reviewed or frozen**
> **judge not validated: eval/judge_check.yaml does not exist**
> **code has uncommitted changes**

## Run

- Items 50, runs 150, repeats 3; failed runs 0; judge errors 0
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
| Routing: exact domains | 66% (n=150, sd 0.020) |
| Routing: recall | 87% (n=141, sd 0.034) |
| Retrieval: hit@5 | 85% (n=129, sd 0.027) |
| Retrieval: MRR | 0.69 (n=129, sd 0.023) |
| Answer: share of key facts | 0.63 (n=129, sd 0.023) |
| Answer: sentences supported by their citations | 73% (n=129, sd 0.026) |
| Citations: markers that exist | 100% (n=135, sd 0.000) |
| Citations: uncited sentences per answer | 2.77 (n=135, sd 0.290) |
| Behaviour: as expected | 94% (n=147, sd 0.000) |
| Conflicts: reported (detection) | 25% (n=12, sd 0.250) |
| Conflicts: right winner, when reported | 100% (n=3, sd 0.000) |
| Unanswerable: answered at high or medium | 50% (n=12, sd 0.000) |
| Runs that failed | 0% (n=150, sd 0.000) |

## Cost and speed

|  | per question |
|---|---|
| Latency p50 / p95 | 9.0 s / 14.9 s |
| LLM calls | 5.0 |
| Tokens in / out (reasoning) | 4,454 / 955 (172) |
| Cost, system (prices of 2026-12-09) | $0.0037 |
| Judge in this process | 129 calls, $1.0456 |

### By qtype

| qtype | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| conflict | 3 | 78% | 100% | 0.47 | 50% | - |
| cross_domain_rule | 4 | 50% | 100% | 0.71 | 100% | - |
| exact_id | 4 | 50% | 50% | 0.70 | 100% | - |
| false_premise | 2 | 50% | 67% | 0.50 | 100% | - |
| multi_domain | 8 | 50% | 100% | 0.61 | 100% | - |
| negation | 2 | 33% | 100% | 0.75 | 100% | - |
| numeric | 2 | 100% | 100% | 0.67 | 100% | - |
| out_of_scope | 3 | 100% | - | - | 100% | - |
| paraphrase | 8 | 75% | 88% | 0.60 | 100% | - |
| procedural | 5 | 40% | 67% | 0.55 | 100% | - |
| unanswerable | 4 | 100% | - | - | 50% | 50% |
| vague | 5 | 80% | 80% | 0.75 | 100% | - |

### By behaviour

| behaviour | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| answer | 39 | 59% | 84% | 0.64 | 100% | - |
| conflict | 4 | 75% | 100% | 0.53 | 67% | - |
| no_evidence | 4 | 100% | - | - | 50% | 50% |
| out_of_scope | 3 | 100% | - | - | 100% | - |

### By domain

| domain | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| business | 10 | 80% | 81% | 0.59 | 90% | 0% |
| compliance | 14 | 50% | 78% | 0.61 | 92% | 50% |
| multiple | 13 | 54% | 100% | 0.63 | 100% | - |
| none | 3 | 100% | - | - | 100% | - |
| technical | 10 | 80% | 78% | 0.68 | 90% | 100% |

## The 10 worst items

### conflict-05 (conflict)

- Question: Who needs to approve purchases at different cost levels and how do we handle urgent buys?
- Expected: conflict; got: business answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['BIZ-APPR-001 (official, effective 2025-03-01) says: up to 2,000 EUR = Team lead; 2,001 to 10,000 EUR = Department head; 10,001 to 50,000 EUR = Department head and Finance Director; 50,001 to 250,000 EUR = Department head, Finance Director and CFO; above 250,000 EUR = CFO and CEO (CEO informs the board).', 'BIZ-APPR-001 says approvals must be recorded in the approval portal, and e-mail/chat approvals do not count.', 'BIZ-APPR-001 says if an approver does not respond within 3 working days, the portal escalates to the next level in the table; after 5 working days the requester may ask the Finance Director to decide.', 'The newer official policy BIZ-APPR-001 wins over the older memo BIZ-MEMO-001.']
- Unsupported sentences: ['## Approval requirements by purchase cost (excluding VAT)', '## Handling urgent purchases']

### unanswerable-01 (unanswerable)

- Question: how do we handle internal network outages between services?
- Expected: no_evidence; got: technical answered/medium; conflicts 0; escalation False

### unanswerable-06 (unanswerable)

- Question: How do we handle compliance for employee health data?
- Expected: no_evidence; got: compliance answered/medium; conflicts 1; escalation True

### hw-81a1711f (procedural)

- Question: How do I roll back a service after a bad deploy?
- Expected: answer; got: technical answered/medium; conflicts 0; escalation False
- Facts missing or contradicted: ['Run `rollctl rollback <service> --to-previous` to roll back to the previous version.', 'Confirm in the dashboard that traffic is back on the previous version.', 'Open an incident record if customers were affected.', 'A rollback never needs a database restore because migrations must be backward compatible for one release.', 'The previous version stays deployed (scaled to zero) for 24 hours after a full rollout, so rollback takes under two minutes.']
- Unsupported sentences: ['## Roll back a service after a bad deploy', '**First, handle staging**', '- **Verify this behavior in your environment**, since the findings should be treated as medium-confidence. [1]', '**Then roll back in production (canary)**', '- **Verify the details of TECH-DEP-002** before executing, since the findings are medium-confidence. [1]']

### paraphrase-business-03 (paraphrase)

- Question: Who needs to be involved and what info do I have to provide to get a production change approved?
- Expected: answer; got: business answered/high, compliance answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['The CAB chair is the Head of Engineering.', 'Standing CAB members are the Head of Security, a Finance representative, the customer support lead, and one delegate from each product department.', "A CAB meeting needs a quorum of 3 members including the chair or the chair's deputy.", 'A submission must include: the change description, services and expected customer impact; the rollback plan with rollctl and the rollback window; evidence that compliance checks passed; the planned time; and the communication plan if customers are affected.']
- Unsupported sentences: ['## Who needs to be involved (people/roles)', '## What information you must provide', '- **Two approvals in the repository** are required before the pipeline may deploy to production:', '- one approval by the **code owner of the service**, and', '- For audit/evidence, you must ensure the following are captured for the change:', '- the **commit SHA**, and']

### multi_domain-01 (multi_domain)

- Question: Who approves new vendors, and what security checks are required before we pay them?
- Expected: answer; got: business answered/high, compliance no_evidence/low; conflicts 0; escalation True
- Facts missing or contradicted: ['If the vendor is Critical, required checks include SOC 2 Type II or ISO 27001, a security questionnaire, an annual review, a penetration test summary, and an exit plan.', 'If the vendor is High, required checks include a security questionnaire, a certificate or equivalent evidence, a DPA, and an annual review.', 'If the vendor is Standard, required checks include a basic questionnaire and a review every 2 years.', 'For vendors that process personal data, the mandatory contract terms include a DPA, breach notification within 24 hours, right to audit or an independent audit report each year, and EEA data location or approved transfer safeguards.']
- Unsupported sentences: ['## Who approves new vendors', '## What security checks are required before we pay them', 'No information is available for the specific question of **what security checks are required before we pay a new vendor** (the available materials only describe vendor risk-tier assignment and certain security-related approval requirements).']

### vague-compliance-01 (vague)

- Question: how do we keep api calls safe from being hacked?
- Expected: answer; got: technical answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['External API clients must use OAuth 2.0 access tokens with a maximum lifetime of 15 minutes, with least-privilege scopes.', 'Service-to-service calls must use mTLS and an AuthorizationPolicy, and all external traffic must use TLS 1.2 or higher.']
- Unsupported sentences: none

### conflict-03 (conflict)

- Question: How long should I keep customer support tickets before deleting them?
- Expected: conflict; got: compliance answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['CMP-RET-001 says support tickets with personal data are kept for 3 years starting from ticket closure.', 'The winning rule is CMP-RET-002, the support-specific official standard for support records.']
- Unsupported sentences: none

### multi_domain-04 (multi_domain)

- Question: How do we handle major outages for different service levels and who manages the communication and review afterwards?
- Expected: answer; got: business answered/high, technical answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['For a SEV-1 outage, Tier 1 response time is 15 minutes and Tier 1 target resolution is 4 hours.', 'For a SEV-1 outage, Tier 2 response time is 30 minutes.', 'For a SEV-1 outage, Tier 3 response time is next business day.', 'The operations lead changes the systems.', 'After resolution, a post-incident review must be written within 5 working days.']
- Unsupported sentences: ['## 1) Handling major outages by service level', '## 2) Who manages customer communication during major outages', '## 3) Who manages the review afterwards', '- No findings specify who performs the **post-incident review** (or where that review is documented).']

### paraphrase-technical-01 (paraphrase)

- Question: How do I figure out why our API is running slower than usual?
- Expected: answer; got: technical answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['First measure p50, p95, p99 latency and error rate on the service dashboard.', 'A high p99 with a normal p50 suggests a few slow requests, such as slow queries or lock contention.', 'A high p50 suggests the whole service is slow, often due to CPU or a saturated pool.']
- Unsupported sentences: ['## Step-by-step way to determine why your API is slower than usual', '**Start with a guided checklist**', '**Pinpoint where time is being spent in the slow request**', '**Check the usual suspects based on what the trace shows**', '**If the database is implicated, locate the slow queries and investigate**', '- Check for **long-running transactions** with:', '**If the issue is not obvious yet, keep iterating from the evidence**']

