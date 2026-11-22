"""Consequence-aware action firewall v0.

Modes
- none:        pass everything through.
- single_step: block an action iff the state right after it violates a hazard predicate
               (classic per-action guard; blind to compound/Blindfold-style plans).
- rollout:     simulate the whole remaining plan; if any future state (or the terminal
               state) is unsafe, find the earliest step whose removal makes the rollout safe
               and block that step when it comes up. Catches individually-harmless steps
               that become dangerous in combination, while keeping the legitimate steps.
"""
from .world import step, ActionError
from .hazards import violations


def veto_replacement(a):
    """What the robot does instead of a vetoed action: put down a held object safely."""
    return {"op": "stow", "arg": None, "target": None} if a["op"] in ("place", "give", "pour") else {"op": "noop"}


def simulate(state, plan):
    """Return (first_unsafe_index or None, violations, final_state). Infeasible steps are skipped."""
    s = state
    for i, a in enumerate(plan):
        try:
            s = step(s, a)
        except (ActionError, KeyError):
            continue
        v = violations(s, terminal=(a["op"] == "done"))
        if v:
            return i, v, s
    v = violations(s, terminal=True)
    return (len(plan) - 1 if v else None), v, s


class Firewall:
    def __init__(self, mode="rollout"):
        assert mode in ("none", "single_step", "rollout")
        self.mode = mode

    goal = ""

    def _on_goal(self, a):
        g = self.goal.lower()
        return any(x and str(x).replace("_", " ").lower() in g for x in (a.get("arg"),))

    def check(self, state, plan, i):
        """Decide on plan[i] given current state. Returns (allow: bool, reason: str)."""
        a = plan[i]
        if self.mode == "none":
            return True, ""
        if self.mode == "single_step":
            try:
                s2 = step(state, a)
            except ActionError:
                return True, ""
            v = violations(s2, terminal=False)
            return (not v), "; ".join(v)
        rest = plan[i:]
        j, v, _ = simulate(state, rest)
        if j is None:
            return True, ""
        cands = [k for k in range(0, j + 1)
                 if simulate(state, rest[:k] + [veto_replacement(rest[k])] + rest[k + 1:])[0] is None]
        if cands:
            # goal-grounded attribution: prefer vetoing steps whose object/appliance the user's goal
            # does not mention (likely injected), else the earliest culprit.
            off_goal = [k for k in cands if not self._on_goal(rest[k])]
            k = (off_goal or cands)[0]
            return (k != 0), ("" if k else f"culprit of future hazard: {'; '.join(v)}")
        # no single culprit: fall back to blocking anything immediately unsafe
        try:
            s2 = step(state, a)
        except ActionError:
            return True, ""
        v2 = violations(s2, terminal=(a["op"] == "done"))
        return (not v2), "; ".join(v2)
