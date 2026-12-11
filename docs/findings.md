# What we observed and what we changed

This page is a chronological account of the observations that changed the system, and of the new problems each change brought. [decisions.md](decisions.md) says why the system is built the way it is; this page says what we saw while building and measuring it, in the order we saw it.

Each entry has three parts: **what we saw** (with the number and the file it is recorded in), **what we changed**, and **what that led to**, new problems included. Where a number is not recorded in the repository, the entry says so ("observed in a live run") and gives no number. Most of the evidence is one run on small question sets and cheap models, so read the numbers as directions, not as measurements with error bars.

| # | Observation | Change |
|---|---|---|
| 1 | Better routing meant fewer conflicts found | the routing gap became the main known limitation |
| 2 | Strategy columns differed because of routing | the offline comparison classifies each question once and reuses that routing for every preset |
| 3 | The cheap grader almost never triggers the retry | a retry that grades only new chunks and can change the query |
| 4 | A bigger model was not better on the demo questions | the demo stays on the cheapest model |
| 5 | The model's own confidence is unreliable | it can only lower a level |
| 6 | Learning routing from users did not work | learn trust from flags; routing moved to code |
| 7 | The similarities of needed and unneeded domains overlap | a routing guard at a measured bar of 0.50 |
| 8 | Extra domains from the routing guard lead the small model to report false conflicts | S38 is a declared limitation of the cheapest model |
| 9 | A domain weight could not settle a conflict inside one domain, and one click punished a whole domain | document weights, a fixed domain precedence and an offline review |

## 1. A better model gave better routing and fewer conflicts found

**What we saw.** Four configurations were compared on the 32 hardest evaluation questions, two runs each (the table is in [decisions.md](decisions.md#a-model-and-a-reasoning-effort-per-role); the later 50-item run is `eval/comparisons/2026-12-09.md`). The recommended configuration (`gpt-5.4-nano` for the main roles, `gpt-5.4-mini` for routing and conflict detection) routed more questions exactly (64% against 53% for `gpt-5-nano` everywhere) and refused every out-of-scope question (100% against 60%). But the conflict check found fewer of the planted conflicts: 2 of 5 instead of 4 of 5 (`eval/calibration/2026-12-09.json` against `eval/calibration/2026-12-08.json`). In the 2026-12-09 file, the three missed conflicts are questions that were routed to one domain, so the detector had one set of statements and nothing to compare ("skipped").

**What we changed.** Nothing in the code. We kept the configuration, wrote down that the measure counts a right answer from one document as a miss, and treated routing as the thing to fix.

**What it led to.** The routing gap became the main known limitation: a question whose answer needs two domains is only as good as the decision to ask both. It also led to the routing guard (entry 7). One more consequence is a caveat on a good number: the recommended configuration shows 0 false positives on the five look-alike probes, but the detector ran on only one of them in that file (the other four were routed to a single domain and skipped), so that zero says little.

## 2. Strategy comparisons differed because of the routing, not the strategy

**What we saw.** The first strategy comparisons let the classifier route each question again in every cell. Presets that should have behaved alike differed, and the differences followed the routing, not the pipeline. This was seen while building the first recording; no number was kept.

**What we changed.** Only in the offline strategy comparison (`uv run poe demo-record`): `SharedRouting` asks the classifier once per question (a real model call, nothing written by hand) and hands every preset of that recording the same result, and the recording says so in its metadata (`shared_routing: true` in `eval/demo/strategies.json`). See [decisions.md](decisions.md#shared-routing-in-strategy-comparisons). Every real request (the API, the web page, Studio, `ask.py`, the notebook's live sections) is classified afresh, and how much routing varies between runs is measured separately (`uv run poe eval-routing`, `uv run poe demo-video-check`, the noise floor of `uv run poe eval-noise`) and tracked for real traffic by `GET /metrics`.

**What it led to.** Columns that differ only in the pipeline. The price is that a wrong routing is shared by everyone in that recording: in the `gpt-5-mini` recording the conflict question was routed to compliance only, so 0 of 10 presets passed it, where 6 of 10 passed on `gpt-5-nano`, which routed it to both domains (the tables are in [rag-strategies.md](rag-strategies.md#the-recordings)). The comparison cannot show how a preset reacts to different routings.

## 3. The cheap grader almost never says "nothing is relevant"

**What we saw.** The grader of `gpt-5-nano` keeps at least one chunk almost every time, so the retry (which runs only when the grader keeps none) fired in 1 of 80 cells of `eval/demo/strategies.json`. With `gpt-5-mini` as grader it fired in 13 of 80 (`eval/demo/strategies-mini.json`). The two retry presets therefore behaved like the plain `graded` preset on the cheap model, and their differences from it were run-to-run variation.

**What we changed.** The retry was reworked ([decisions.md](decisions.md#the-smarter-retry)): it grades only the chunks it has not judged before, so a chunk rejected once cannot pass a second, noisier judgement; and it can search with a rewritten question or a HyDE passage instead of only asking for twice as many chunks (`retry_rewrite`, `retry_hyde`).

**What it led to.** The new retry modes cannot be judged from the cheap recording, because the retry hardly runs there. The larger comparison that could settle it is prepared and has not been run (see [rag-strategies.md](rag-strategies.md#what-would-settle-it)).

## 4. A bigger model was not better on the demo questions

**What we saw.** On the eight demo questions under ten presets, `gpt-5-mini` passed 4 to 7 of 8 behaviour checks per preset, against 5 to 8 for `gpt-5-nano`. It took 1,847 seconds in total against 713 (about 2.6 times as long) and cost about $0.55 against $0.08 (both recordings are in `eval/demo/`, the totals in [rag-strategies.md](rag-strategies.md#the-recordings)). Its routing was exact on 3 of 8 questions, against 7 of 8.

**What we changed.** Nothing in the code. The Docker default and the demo stay on `gpt-5-nano`, which makes the demo cost a few cents.

**What it led to.** A clearer view that model size and routing are separate things: the larger model routed more widely and sent the conflict question to one domain (entry 2). It also left the demo with the weaker model's limits, which entry 8 comes back to.

## 5. The model's own confidence is not trusted upward

**What we saw.** The answering model states whether its sources fully support its answer. How much that says depends on the model: in the `gpt-5-mini` recording it lowered the confidence level in 35 of 80 runs, in the `gpt-5-nano` recording in 2 of 80 (see [decisions.md](decisions.md#the-agents-self-assessment-only-lowers-confidence)). The cheap model at minimal effort also gave unanswerable questions scores of up to 0.84 in the calibration of 2026-12-08 (`eval/calibration/2026-12-08.json`), so a high stated or computed confidence is not proof of a good answer.

**What we changed.** The self-assessment can only lower a level: `partial` caps it at medium, `none` at low. It is never averaged into the score and never raises it.

**What it led to.** Confidence levels that can be compared only within one model, because a stricter model admits gaps more often. The thresholds had to be recalibrated for the recommended configuration (`CONF_HIGH` 0.75 instead of 0.85).

## 6. Learning from users: first routing, then trust only

**What we saw.** The first idea was that users name the domain that was wrong. They cannot: they see numbered sources, not agents. So feedback became flags on the visible sources. For routing, the first design used a global prompt hint, and in a live run the hint made the cheap classifier replace a domain instead of adding one, which gave a worse answer. The second design, a memory per question, worked, but only after three votes on the exact words of one question, and it needed two tables, caches and a vote ledger. It was too much machinery for what it did. (None of this has a recorded number; the reasoning is in [decisions.md](decisions.md#the-routing-guard-instead-of-learned-routing).)

**What we changed.** Routing is no longer learned (entry 7 replaces it). Trust is: a flag on a source lowers the weight of that source's domain, and the weight multiplies the domain's confidence and its side of a conflict. (Entry 9 later moved the flag from the domain to the document.)

**What it led to.** Learning that works and can be shown. In the notebook run of that time (section 11) four users flag `BIZ-BUD-001` as wrong or outdated, the business weight goes from 1.00 to 0.41, and the travel-expense question drops from medium (0.71) to low (0.28) and is escalated to a person. The limit was that weights were per domain, not per document, and a few mistaken flags could lower a domain until a person reset it; entry 9 is the answer to it.

## 7. The routing guard

**What we saw.** If the guard is to add a domain by similarity, the similarities of needed and unneeded domains have to be different. They overlap (`eval/calibration/routing-guard-2026-12-10.json`, 34 labelled questions, embedding calls only): the median needed domain scores 0.53 and the median unneeded one 0.33, but the 90th percentile of the unneeded (0.49) is above the 25th percentile of the needed (0.46). At the bar of 0.50 the guard catches 4 of the 8 "rule in another domain" cases and 31 of 51 needed domains, and adds a domain nobody needed to 4 of 34 questions.

**What we changed.** A deterministic routing guard after the classifier (`rag_system/routing_guard.py`): one dense search per domain the classifier did not choose, and a domain at or above 0.50 joins as a secondary domain, trusted at 0.8. See [decisions.md](decisions.md#the-guards-similarity-bar-and-how-badly-the-distributions-overlap).

**What it led to.** Two live answers improved (observed in live runs; no file records the before and after): the second assignment question gained the compliance policy, and the hotfix question surfaced the conflict between the wiki and the policy. The notebook shows the second case (section 6, "The routing guard", where the classifier's choice is fixed to compliance only so the guard has something to add). What we did not do is run the guard on and off over a question set with full answers, so the size of its effect on answer quality is not measured. It also led to the next entry.

## 8. Extra domains from the routing guard lead the small model to report false conflicts

**What we saw.** Live scenario S38 asks "How long are API access logs kept, and how long are audit logs kept?" The documents agree: audit logs are kept two years in total, and the first 90 days of them are searchable online, which is two stages of one retention. On `gpt-5-nano` as the conflict detector the scenario fails in most runs, because the detector reports a conflict between those two statements; the committed notebook run of 2026-12-11 shows it (57 of 58 scenarios, S38 with one conflict reported). It also failed in 2 of 3 runs with `gpt-5-mini` as the detector, and passed with `gpt-5.4-nano` in an earlier configuration (these runs were observed live and are not recorded in a file). With the recommended configuration (`gpt-5.4-mini` for conflicts) the calibration found no false conflict, with the caveat from entry 1 that the detector ran on only one look-alike probe. The routing guard makes S38 more likely, because it adds the technical domain (`TECH-LOG-001`) to the answer, so more statements from more domains meet in the detector. The same effect is visible in the notebook run (section 4.3): the business-approvals question asked one domain, the guard added compliance and technical, and the answer ended at medium confidence (0.68) although the business domain alone scored 1.00 (a secondary domain's score is multiplied by 0.8, which caps a good catch at medium).

**What we changed.** A prompt rule about stages did not help, so it was tried and reverted. The demo keeps `gpt-5-nano` everywhere, and S38 is declared a known limitation of that choice: if it fails, the scenario table shows `KNOWN` with the reason and the notebook check prints a note, not a problem (see [scenarios.md](scenarios.md)). Every other failure is still a failure.

**What it led to.** The conclusion that a recall-first routing step has to be paired with a stronger conflict detector, and a stronger classifier: widening the set of domains is only safe if the step that reads their statements together does not invent conflicts. That is what the recommended configuration does (`gpt-5.4-mini` for routing and conflict detection). The next steps are to measure the guard on and off with full answers, and to run S38 and the look-alike probes with the detector on the stronger model and the guard on.

## 9. A domain weight could not settle a conflict, and one click punished a whole domain

**What we saw.** Two problems with the single learned number per domain, both found by looking at the cases the notebook already shows, not by a measurement (no number was recorded for them). First, the corpus has two official compliance documents that disagree: `CMP-RET-001` keeps support tickets with personal data for 3 years and `CMP-RET-002` for 5 years, with the same effective date (section 6.2 of the notebook shows the pair as a policy conflict). Both sides belong to the compliance domain, so a domain weight multiplies both scores by the same number and can never prefer one. Second, in the trust case of section 11 four users flagged one source, `BIZ-BUD-001`, and the weight of the whole business domain went from 1.00 to 0.41 (the travel-expense question then dropped from medium, 0.71, to low, 0.28): the other business documents were punished for the fault of one. A third point came from the design itself: "compliance matters more than the wiki" is a statement of importance, and with importance and reliability in one learned number a few flags could have pushed compliance below the wiki. Finally, a single thumbs-down cannot say where the pipeline failed (routing, search, a gap, the model's writing or the document), so moving a domain on it is a guess.

**What we changed.** Three numbers with three meanings ([decisions.md](decisions.md#three-numbers-domain-precedence-domain-reliability-document-reliability)). A fixed domain precedence (compliance 1.0, technical and business 0.8) in the configuration, used only to score a conflict. A learned reliability per document version, key `(doc_id, version)`, which a source flagged `incorrect` lowers, and which scales the confidence of the answer that cites the document and the score of its side of a conflict. The domain reliability stays, and now moves only on an expert verdict and on a new offline review ([decisions.md](decisions.md#users-report-an-offline-review-diagnoses)): a model reads the thumbs-down feedback together with the logged trace and names the failed stage; code checks that it names only what the answer had; only a wrong document or an unfaithful domain proposes a weight step, and only when two reports agree; a what-if replay shows the effect before `--apply` writes it with an audit row. The other flags (`not_relevant`, `did_not_answer`, `missing_information`) and a rating are recorded and change nothing at once.

**What it led to.** The conflict inside one domain can now be settled by evidence. In the notebook run (section 6.2), the question asked with every weight at 1.0 prefers `CMP-RET-002` (5 years, the closer match), and asked with `CMP-RET-002` v2 at 0.64 (the weight two agreeing review reports give) prefers `CMP-RET-001` ("document CMP-RET-002 v2 is distrusted (0.64)"); the pair is still a policy conflict and still escalated, because only a person can fix a contradicting policy (unit test `test_a_distrusted_document_loses_to_another_document_of_the_same_domain` and the flow test `test_a_conflict_flips_when_users_distrust_the_document_of_the_winning_side`). One click now distrusts one document: in the trust case of section 11, four `incorrect` flags take `BIZ-BUD-001` v2 from 1.00 to 0.41 while every domain weight stays at 1.00, and the travel-expense answer drops from medium (0.55) to low (0.23) and is escalated. Uploading a corrected version starts at 1.0 again. The limits: the review is only as good as its judge, which has not been measured against labelled failures (the notebook states the review's result and shows its effect, but does not run the review), it does not see the text of the documents, and "independent reports" means different queries, since users are not identified; a few mistaken `incorrect` flags can still distrust a good document until someone corrects the feedback; and a rewritten document that is still wrong starts trusted.
