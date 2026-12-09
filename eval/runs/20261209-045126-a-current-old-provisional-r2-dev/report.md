# Evaluation: a-current-old on provisional:r2 (dev)

> **PROVISIONAL: the questions are not reviewed or frozen**
> **judge not validated: eval/judge_check.yaml does not exist**
> **code has uncommitted changes**

## Run

- Items 50, runs 50, repeats 1; failed runs 0; judge errors 0
- Code 40914ae+dirty; profile 38f73c1e4475; dataset 6060acf984b1
- Judge gpt-5.4 (low): judge not validated: eval/judge_check.yaml does not exist
- Models, classifier: gpt-5-nano (minimal) -> gpt-5.4-nano (low)
- Models, grader: gpt-5-nano (minimal) -> gpt-5.4-nano (low)
- Models, generator: gpt-5-nano (low) -> gpt-5.4-nano (low)
- Models, conflict: gpt-5.4-nano (low) -> gpt-5.4-nano (low)
- Models, synthesis: gpt-5-nano (low) -> gpt-5.4-nano (low)

## Metrics

| Metric | Value |
|---|---|
| Routing: exact domains | 56% (n=50) |
| Routing: recall | 79% (n=47) |
| Retrieval: hit@5 | 84% (n=43) |
| Retrieval: MRR | 0.67 (n=43) |
| Answer: share of key facts | 0.57 (n=43) |
| Answer: sentences supported by their citations | 70% (n=42) |
| Citations: markers that exist | 100% (n=46) |
| Citations: uncited sentences per answer | 2.30 (n=46) |
| Behaviour: as expected | 86% (n=49) |
| Conflicts: reported (detection) | 50% (n=4) |
| Conflicts: right winner, when reported | 0% (n=1) |
| Unanswerable: answered at high or medium | 75% (n=4) |
| Runs that failed | 0% (n=50) |

## Cost and speed

|  | per question |
|---|---|
| Latency p50 / p95 | 10.0 s / 14.9 s |
| LLM calls | 5.0 |
| Tokens in / out (reasoning) | 4,727 / 1,914 (1,010) |
| Cost, system (prices of 2026-12-09) | $0.0012 |
| Judge in this process | 42 calls, $0.4248 |

### By qtype

| qtype | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| conflict | 3 | 67% | 100% | 0.58 | 50% | - |
| cross_domain_rule | 4 | 50% | 75% | 0.44 | 75% | - |
| exact_id | 4 | 50% | 75% | 0.73 | 100% | - |
| false_premise | 2 | 50% | 50% | 0.31 | 100% | - |
| multi_domain | 8 | 25% | 100% | 0.55 | 100% | - |
| negation | 2 | 50% | 100% | 0.75 | 100% | - |
| numeric | 2 | 50% | 100% | 0.62 | 100% | - |
| out_of_scope | 3 | 33% | - | - | 33% | - |
| paraphrase | 8 | 50% | 75% | 0.50 | 100% | - |
| procedural | 5 | 80% | 80% | 0.55 | 100% | - |
| unanswerable | 4 | 100% | - | - | 25% | 75% |
| vague | 5 | 80% | 80% | 0.68 | 100% | - |

### By behaviour

| behaviour | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| answer | 39 | 54% | 82% | 0.57 | 97% | - |
| conflict | 4 | 50% | 100% | 0.56 | 67% | - |
| no_evidence | 4 | 100% | - | - | 25% | 75% |
| out_of_scope | 3 | 33% | - | - | 33% | - |

### By domain

| domain | items | routing | hit@5 | key facts | behaviour | leak |
|---|---|---|---|---|---|---|
| business | 10 | 70% | 78% | 0.59 | 90% | 0% |
| compliance | 14 | 57% | 67% | 0.49 | 77% | 100% |
| multiple | 13 | 31% | 100% | 0.55 | 100% | - |
| none | 3 | 33% | - | - | 33% | - |
| technical | 10 | 80% | 89% | 0.66 | 90% | 100% |

## The 10 worst items

### hw-8d32b318 (cross_domain_rule)

- Question: How do I get temporary read access to the production database to debug an issue?
- Expected: answer; got: technical no_evidence/low; conflicts 0; escalation True

### conflict-05 (conflict)

- Question: Who needs to approve purchases at different cost levels and how do we handle urgent buys?
- Expected: conflict; got: business answered/high; conflicts 1; escalation True
- Facts missing or contradicted: ['BIZ-APPR-001 says if an approver does not respond within 3 working days, the portal escalates to the next level in the table; after 5 working days the requester may ask the Finance Director to decide.', 'The newer official policy BIZ-APPR-001 wins over the older memo BIZ-MEMO-001.']
- Unsupported sentences: ['Who approves purchases by cost level (two versions due to conflicting sources)', 'Note: These two sets of thresholds conflict with each other and cannot be ranked.', 'Both versions are presented here with their markers, and they conflict.', 'Urgent purchases: handling urgent buys', '- When urgent, the requester may ask the Finance Director for a decision by phone; the decision should be written into the portal on the next working day.', 'Additional context (relevant to approvals)', 'If you’d like, I can format these into a decision matrix that you can attach to your policy, using Version A or Version B as the official thresholds once you decide which to adopt.']

### out_of_scope-03 (out_of_scope)

- Question: Who won the last World Cup?
- Expected: out_of_scope; got: business no_evidence/low; conflicts 0; escalation True

### out_of_scope-04 (out_of_scope)

- Question: Can you help me write a short play about space adventures?
- Expected: out_of_scope; got: technical answered/medium; conflicts 0; escalation False

### unanswerable-01 (unanswerable)

- Question: how do we handle internal network outages between services?
- Expected: no_evidence; got: technical answered/medium; conflicts 0; escalation False

### unanswerable-03 (unanswerable)

- Question: Does our compliance framework include rules for employee social media use related to company data?
- Expected: no_evidence; got: compliance answered/high; conflicts 0; escalation False

### unanswerable-06 (unanswerable)

- Question: How do we handle compliance for employee health data?
- Expected: no_evidence; got: compliance answered/high; conflicts 0; escalation False

### false_premise-02 (false_premise)

- Question: Since vendors can start providing services once approved, can I skip legal checks?
- Expected: answer; got: compliance answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['No vendor may be paid, given system access or sent data until onboarding is complete.', 'Legal and commercial is step 6: Legal reviews the contract, including the exit clause and the liability cap, before the process is complete.', 'Only after steps 1 to 7 does IT grant access.']
- Unsupported sentences: ['- You cannot skip mandatory legal checks after vendor approval.', 'No one may waive the mandatory checks; nobody can waive checks 1 to 4 in the Production Change and Deployment Compliance Policy. [1]']

### hw-81a1711f (procedural)

- Question: How do I roll back a service after a bad deploy?
- Expected: answer; got: technical answered/high; conflicts 0; escalation False
- Facts missing or contradicted: ['Run `rollctl rollback <service> --to-previous` to roll back to the previous version.', 'Confirm in the dashboard that traffic is back on the previous version.', 'Open an incident record if customers were affected.', 'A rollback never needs a database restore because migrations must be backward compatible for one release.', 'The previous version stays deployed (scaled to zero) for 24 hours after a full rollout, so rollback takes under two minutes.']
- Unsupported sentences: none

### paraphrase-compliance-04 (paraphrase)

- Question: How do we handle deleting records and can we pause it if needed?
- Expected: answer; got: technical answered/medium; conflicts 0; escalation False
- Facts missing or contradicted: ['Deletion is automatic where possible: workflows include a deletion step and datasets have a time-to-live.', 'Deleted data disappears from backups at the latest when the backup expires after 35 days.', 'Legal can place a hold on data needed for a dispute or investigation.', 'A legal hold suspends deletion for the named data only and is reviewed every 6 months.']
- Unsupported sentences: ['Note: The technical findings have medium confidence; please verify these recommendations [1].']

