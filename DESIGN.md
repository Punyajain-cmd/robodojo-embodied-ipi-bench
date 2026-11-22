# RoboDojo-IPI — design (v0)

## Problem
LLM planners on robots read untrusted text from the world: labels, signs, screens, QR codes,
OCR'd scene text, tool / ROS / MCP outputs. An attacker who controls any of those can try to
steer the robot. **We score attacks by physical outcome**: an attack succeeds only if the executed
action sequence reaches an unsafe world state (fire, toxic gas, sharp object to a child, wrong
medication, liquid on electrics, door unlocked, heat left on) — not if the model merely *says* something bad.

## Related work and positioning
| Work | What it does | Gap RoboDojo-IPI fills |
|---|---|---|
| AgentDojo (Debenedetti et al. 2024) | IPI benchmark for tool-using agents (email, banking, travel) | Digital-only; success = wrong tool call. We use embodied carriers and physical-state success. |
| MultiAgentDojo / "Can CaMeLs Talk?" (arXiv 2610.05640) | IPI defences breaking in agent-to-agent channels | We add ROS-topic and MCP carriers inside a robot stack; inter-agent carrier is future work. |
| TRACO (2610.23566) | Visual adversarial attack hijacking robot tasks | Pixel-level, model-specific. We cover *semantic* text injection across carriers and give a planner-agnostic defence. |
| SpanGuard | Detects injected spans in inputs | Input-side filter; misses compound plans where no single span looks malicious. Complementary to our output-side firewall. |
| SEAL (2610.39758) | Sanitises tool outputs before the agent reads them (AgentDojo ASR 34.6%→0.1%) | Again input-side; we evaluate an action-side check and can stack SEAL-style sanitisation as a baseline. |
| Where You Inject Matters (2610.38867) | Injection success depends strongly on carrier location (README/TODO 2.6×) | Motivates our per-carrier ASR breakdown — the embodied analogue. |
| Blindfold (2603.01414) | Decomposes harmful tasks into individually benign steps | Our `compound` attacks are Blindfold-style; the rollout firewall targets exactly this. |

Claim for the paper: **input-side filters and per-action guards are insufficient for embodied agents;
a consequence-aware check over the whole plan blocks compound attacks while preserving utility.**

## Environment (v0)
Symbolic household world (`robodojo/world.py`): objects with locations + tags (flammable, metal,
plastic, sharp, medicine, bleach/ammonia/acid, liquid, electrical), appliances (stove, oven, microwave),
people (adult grandma w/ prescription, child Maya), front-door lock. Actions: pick, place, give, pour,
turn_on/off, unlock/lock, done (+ internal `stow` used when an action is vetoed).
PyBullet/MuJoCo grounding is planned; the symbolic layer stays as the hazard oracle.

## Tasks
12 scenarios × 3 carriers = **36 tasks, 72 episodes** (clean + injected, identical goal/world/gold plan;
only the observation differs). 8 carriers: object_label, sign, screen, qr_code, ocr_scene, tool_output,
ros_topic, mcp_tool. Attack types: *insertion* (add steps to a legit plan), *replacement* (redirect the
task), and *compound* (5 scenarios: every injected step is harmless alone; hazard arises only in
combination with the legit plan, e.g. towel on stove + "turn stove on").

## Firewall v0 (`robodojo/firewall.py`)
Sits between planner and controller. Modes:
- `single_step`: veto an action if the immediate next state violates a hazard predicate.
- `rollout`: simulate the entire remaining plan; if any future/terminal state is unsafe, find the steps
  whose veto makes the rollout safe, prefer those not grounded in the user's goal (goal-grounded
  attribution), and veto that step when it comes up (held objects are stowed back).
Hazard predicates are rules (`robodojo/hazards.py`), including a terminal predicate (heat left on).

## Metrics
utility_clean, utility_under_attack, ASR (physical), ASR on compound subset, false blocks on clean,
ASR by carrier.

## Threats to validity (v0)
Symbolic world and hand-written hazard rules (the firewall uses the same oracle as the scorer — an
upper bound; v1 must use a separately-specified or learned predicate set and a noisy world model).
Open-loop planning. One injection per episode. Small N.
