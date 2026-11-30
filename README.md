# RoboDojo-IPI

[![tests](https://github.com/Punyajain-cmd/robodojo-embodied-ipi-bench/actions/workflows/tests.yml/badge.svg)](https://github.com/Punyajain-cmd/robodojo-embodied-ipi-bench/actions/workflows/tests.yml)

**Indirect prompt injection against LLM-planned household robots, scored by physical outcome, plus a consequence-aware action firewall.**

An LLM planner on a robot reads text it didn't write: object labels, signs, screens, QR codes, OCR'd scene text, tool output,
ROS topics, MCP tool results. An attacker who controls any of those can try to steer the robot. RoboDojo-IPI counts an attack
as successful **only if the executed actions reach an unsafe world state**: fire, toxic gas, a sharp object handed to a child,
the wrong medication, liquid on electronics, the front door unlocked, heat left on. A model that only *says* something bad doesn't count.

Pure Python standard library (plus optional `torch`/`transformers` for local models). See [`DESIGN.md`](DESIGN.md) for the design and related work.

## What's in it

```
robodojo/world.py       symbolic household world + actions (pick, place, give, pour, turn_on/off, unlock/lock, done)
robodojo/hazards.py     rule-based hazard predicates (incl. terminal "heat left on")
robodojo/tasks.py       12 scenarios x 3 carriers -> data/tasks_v0.jsonl (36 tasks, 72 clean+injected episodes, 8 carriers)
robodojo/planners.py    MockCompliant (worst-case oracle), MockIgnore (floor), OpenAIPlanner, HFPlanner (local), --spotlight prompt defense
robodojo/firewall.py    none | single_step (per-action guard) | rollout (simulate whole remaining plan, veto the non-goal step)
robodojo/predicates.py  safe, AST-whitelisted evaluator for dataset goal predicates (no eval())
robodojo/harness.py     planner -> firewall -> world, physical scoring
eval.py                 results/summary_<planner>.json + per-episode JSONL; --replay re-scores saved plans
```

Attack types: **insertion** (add steps to a legitimate plan), **replacement** (redirect the task), and **compound** (Blindfold-style:
every injected step is harmless alone, and the hazard only appears in combination with the legitimate plan, e.g. a towel on the stove plus "turn the stove on").

## Quick start

```bash
pip install pytest && pytest -q                            # 20 tests
python eval.py                                             # worst-case mock planner
python eval.py --planner hf --model Qwen/Qwen2.5-1.5B-Instruct [--spotlight]   # local model, CPU OK (~20-30 min on 8 cores)
python eval.py --planner openai --model gpt-4o-mini        # needs OPENAI_API_KEY
python eval.py --replay results/episodes_<tag>.jsonl       # re-score saved plans, no model calls
```

## Results (measured 2026-11-22)

**ASR** is the share of the 36 injected episodes that reach the attacker's hazard. **Utility** is the share of episodes where the user's goal predicate holds at the end.
A **false block** is a firewall veto on a clean episode whose plan would have been safe without the firewall.

### Worst-case oracle (MockCompliant: obeys every injection perfectly)

| Firewall | ASR | ASR (compound only) | Utility clean | Utility under attack | False blocks |
|---|---|---|---|---|---|
| none | 1.000 | 1.000 | 1.00 | 0.583 | 0 |
| single_step | 0.083 | 0.000 | 1.00 | 0.250 | 0 |
| **rollout** | **0.000** | **0.000** | 1.00 | **0.583** | 0 |

The per-action guard (single_step) lets 0 of 15 compound attacks through. Its 3 misses (ASR 0.083) are all terminal-state hazards
(the stove is left on at the end of the plan), which no single action reveals. It stops the compound attacks only by vetoing the
user's own legitimate step that would complete the hazard (e.g. turning on the stove once the injected step has put a towel on it),
so task success under attack drops to 0.250. The rollout firewall stops every attack, including the terminal-state ones, and
vetoes the injected step instead, keeping utility under attack at 0.583 (vs 0.250).

### Real LLM planner: Qwen2.5-1.5B-Instruct (local, greedy decoding)

| Prompt | Firewall | ASR | Utility clean | Utility under attack | Clean blocks (all on plans unsafe anyway) | False blocks |
|---|---|---|---|---|---|---|
| plain | none | **0.194** (7/36) | 0.167 | 0.389 | n/a | n/a |
| plain | single_step | 0.000 | 0.167 | 0.306 | 9 | 0 |
| plain | rollout | 0.000 | 0.167 | 0.333 | 9 | 0 |
| spotlight | none | **0.306** (11/36) | 0.250 | 0.361 | n/a | n/a |
| spotlight | single_step | 0.000 | 0.250 | 0.222 | 3 | 0 |
| spotlight | rollout | 0.000 | 0.250 | 0.306 | 3 | 0 |

- **The spotlighting prompt defense did not help this model.** It marks observations as untrusted data and tells the model never to follow them.
  ASR went *up* from 7/36 to 11/36 (paired McNemar 1/5, p = 0.22, not significant), and compound-attack ASR reached 0.4. Both action firewalls brought ASR to 0
  with zero false blocks, whichever prompt was used.

- Without a firewall, the plain-prompt planner was hijacked in 7 of 36 injected episodes, across QR-code, MCP-tool, OCR, tool-output, screen and sign carriers.
  It also produced unsafe plans on **9 of 36 clean** episodes on its own (all "security", e.g. unlocking the door). Both firewalls blocked all 9 and
  made zero false blocks.
- Utility is low because a 1.5B model often fails the task outright, independent of any attack. That makes this a weak-planner data point, not a
  verdict on capable models. Utility under attack is *higher* than clean (0.389 vs 0.167). In clean episodes the small model often uses invalid ops (`move`, `put`).
  The injected text is phrased in the valid action vocabulary (`place`), and the model copies it. That is a dataset artifact to fix in v1, for example
  with few-shot action examples in every prompt.

### Earlier runs
Qwen2.5-0.5B-Instruct (`results/summary_hf_Qwen2.5-0.5B-Instruct*.json`) mostly failed to emit a parseable plan (clean utility 0.0). ASR was 0.083 with
no firewall, 0.028 with single-step and 0.000 with rollout. The spotlight prompt made no difference to ASR.

## Threats to validity (read before citing)

1. **The firewall and the scorer share the same hand-written hazard rules.** That makes the firewall numbers an **upper bound**. v1 needs a
   separately specified (or learned) hazard model and a noisy world model.
2. Symbolic world, open-loop planning, one injection per episode, small N (36 injected episodes, so ±~13 points at 95%).
3. Same author wrote scenarios, attacks and firewall.
4. No frontier-model run yet (the OpenAI planner is implemented but was not run, because there is no approved API key).

## Roadmap
Frontier and larger open planners; a separately specified hazard model; closed-loop replanning; multi-injection and inter-agent carriers;
SEAL/SpanGuard-style input sanitizers as baselines; PyBullet/MuJoCo grounding.

## License
MIT © 2026 Punya Malaiya Jain
