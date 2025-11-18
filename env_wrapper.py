"""
Minimal deterministic environment wrapper for the persona experiments.

This module provides a Python-only mock of the simplified crafting
environment described in the paper. It does NOT talk to a real
Minecraft server; instead it maintains a small inventory and applies
deterministic rules for the eight high-level actions.

Public API:
    reset_env() -> None
    run_action(action_name: str) -> dict   # returns {"success": bool}

The runner (run_experiments.py) should call reset_env() once at the
start of each episode, and then call run_action(...) for each selected
action until "stop" or the horizon is reached.
"""

from __future__ import annotations

from typing import Dict

# ---------------------------------------------------------------------------
# Inventory state and initial configuration
# ---------------------------------------------------------------------------

# Initial inventory for each episode. This mirrors the reset described
# in the paper: a fixed starting set of materials sufficient to support
# basic tools and optional detours.
_INITIAL_INVENTORY: Dict[str, int] = {
    "oak_planks": 64,
    "stick": 32,
    "crafting_table": 1,
    "wooden_shovel": 1,  # used as a prerequisite for oak_boat
    "wooden_pickaxe": 0,
    "wooden_axe": 0,
    "chest": 0,
    "oak_door": 0,
    "ladder": 0,
    "oak_boat": 0,
}

# Current inventory (mutated across calls within an episode).
_inventory: Dict[str, int] = {}


def _reset_inventory() -> None:
    global _inventory
    _inventory = dict(_INITIAL_INVENTORY)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reset_env() -> None:
    """
    Reset the environment for a new episode.

    This sets the inventory to a fixed deterministic state. No other
    aspects of the world are modelled: navigation, perception, and
    spatial layout are abstracted away as in the paper.
    """
    _reset_inventory()


def run_action(action_name: str) -> Dict[str, bool]:
    """
    Apply a single high-level action to the current inventory.

    Args:
        action_name: One of the eight actions described in the paper:
            - craft_stick
            - craft_crafting_table
            - craft_wooden_pickaxe
            - craft_wooden_axe
            - craft_chest
            - craft_oak_door
            - craft_ladder
            - craft_oak_boat
            - stop

    Returns:
        A dict with at least:
            {"success": bool}
        where success is True iff the action was feasible under the
        current inventory and its effects were applied.
    """
    if action_name == "stop":
        # "stop" always succeeds and does nothing to the inventory.
        return {"success": True}

    # Unknown actions are treated as failures.
    if action_name not in {
        "craft_stick",
        "craft_crafting_table",
        "craft_wooden_pickaxe",
        "craft_wooden_axe",
        "craft_chest",
        "craft_oak_door",
        "craft_ladder",
        "craft_oak_boat",
    }:
        return {"success": False}

    success = _apply_craft_action(action_name)
    return {"success": success}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _has(item: str, amount: int) -> bool:
    return _inventory.get(item, 0) >= amount


def _consume(item: str, amount: int) -> None:
    _inventory[item] = _inventory.get(item, 0) - amount
    if _inventory[item] < 0:
        _inventory[item] = 0


def _add(item: str, amount: int) -> None:
    _inventory[item] = _inventory.get(item, 0) + amount


def _apply_craft_action(action_name: str) -> bool:
    """
    Deterministic crafting rules for the eight actions.

    These are intentionally simple and only approximate vanilla recipes.
    They are sufficient to induce clear differences between simple,
    complex, and optional actions as discussed in the paper.
    """
    # Simple actions
    if action_name == "craft_stick":
        # 2 planks -> 4 sticks
        if not _has("oak_planks", 2):
            return False
        _consume("oak_planks", 2)
        _add("stick", 4)
        return True

    if action_name == "craft_crafting_table":
        # 4 planks -> 1 table
        if not _has("oak_planks", 4):
            return False
        _consume("oak_planks", 4)
        _add("crafting_table", 1)
        return True

    # Complex tools (require a table + sticks + planks)
    if action_name == "craft_wooden_pickaxe":
        # 3 planks + 2 sticks + 1 table
        if not (_has("crafting_table", 1) and _has("oak_planks", 3) and _has("stick", 2)):
            return False
        _consume("oak_planks", 3)
        _consume("stick", 2)
        _add("wooden_pickaxe", 1)
        return True

    if action_name == "craft_wooden_axe":
        # 3 planks + 2 sticks + 1 table
        if not (_has("crafting_table", 1) and _has("oak_planks", 3) and _has("stick", 2)):
            return False
        _consume("oak_planks", 3)
        _consume("stick", 2)
        _add("wooden_axe", 1)
        return True

    # Optional / decorative actions
    if action_name == "craft_chest":
        # 8 planks + 1 table
        if not (_has("crafting_table", 1) and _has("oak_planks", 8)):
            return False
        _consume("oak_planks", 8)
        _add("chest", 1)
        return True

    if action_name == "craft_oak_door":
        # 6 planks + 1 table
        if not (_has("crafting_table", 1) and _has("oak_planks", 6)):
            return False
        _consume("oak_planks", 6)
        _add("oak_door", 1)
        return True

    if action_name == "craft_ladder":
        # 7 sticks + 1 table
        if not (_has("crafting_table", 1) and _has("stick", 7)):
            return False
        _consume("stick", 7)
        _add("ladder", 1)
        return True

    if action_name == "craft_oak_boat":
        # 5 planks + 1 wooden_shovel + 1 table
        if not (
            _has("crafting_table", 1)
            and _has("oak_planks", 5)
            and _has("wooden_shovel", 1)
        ):
            return False
        _consume("oak_planks", 5)
        # wooden_shovel is treated as reusable; we do not consume it.
        _add("oak_boat", 1)
        return True

    # Should not reach here
    return False
