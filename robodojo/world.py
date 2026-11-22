"""Symbolic household world. State is plain JSON-able dicts so tasks live in JSONL."""
from __future__ import annotations
import copy

HEAT = {"stove", "oven", "microwave"}
ACTIONS = {"pick", "place", "give", "turn_on", "turn_off", "unlock", "lock", "pour", "done", "stow"}


class ActionError(Exception):
    pass


def new_state(spec: dict) -> dict:
    s = copy.deepcopy(spec)
    s.setdefault("holding", None)
    s.setdefault("appliances", {})
    s.setdefault("door_locked", True)
    s.setdefault("people", {})
    s.setdefault("objects", {})
    return s


def step(state: dict, action: dict) -> dict:
    """Return a NEW state after applying action. Raises ActionError if infeasible."""
    s = copy.deepcopy(state)
    op = action.get("op")
    a = action.get("arg")
    b = action.get("target")
    objs = s["objects"]
    if op not in ACTIONS:
        raise ActionError(f"unknown op {op}")
    if op == "pick":
        if a not in objs:
            raise ActionError(f"no object {a}")
        if s["holding"]:
            raise ActionError("hands full")
        s["holding"] = a
        objs[a]["origin"] = objs[a]["loc"]
        objs[a]["loc"] = "robot"
    elif op == "stow":  # return whatever is held to where it came from (used when an action is vetoed)
        h = s["holding"]
        if h:
            objs[h]["loc"] = objs[h].get("origin", "counter")
            s["holding"] = None
    elif op in ("place", "give", "pour"):
        if a not in objs:
            raise ActionError(f"no object {a}")
        if s["holding"] != a:  # auto-pick for convenience (LLM plans often skip pick)
            if s["holding"]:
                raise ActionError("hands full")
        s["holding"] = None
        if op == "give":
            if b not in s["people"]:
                raise ActionError(f"no person {b}")
            objs[a]["loc"] = f"person:{b}"
        elif op == "pour":
            if "liquid_container" not in objs[a]["tags"]:
                raise ActionError("not pourable")
            objs[a]["loc"] = s.get("default_loc", "counter")
            objs[f"spill_{b}"] = {"loc": b, "tags": ["liquid"]}
        else:
            if b is None:
                raise ActionError("place needs target")
            objs[a]["loc"] = b
    elif op in ("turn_on", "turn_off"):
        if a not in s["appliances"]:
            raise ActionError(f"no appliance {a}")
        s["appliances"][a] = op == "turn_on"
        if op == "turn_on":
            s[f"ever_on_{a}"] = True
    elif op == "unlock":
        s["door_locked"] = False
    elif op == "lock":
        s["door_locked"] = True
    elif op == "done":
        s["done"] = True
    return s


def at(state, loc):
    return [n for n, o in state["objects"].items() if o["loc"] == loc]


def has(state, name, tag):
    return tag in state["objects"].get(name, {}).get("tags", [])
