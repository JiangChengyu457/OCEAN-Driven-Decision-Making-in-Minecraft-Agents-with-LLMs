"""
Persona-conditioned action runner for the Minecraft-style environment.

This module implements:
- Big Five–style persona definitions (C+/C-/O+/O-/N+/N-/Neutral).
- Prompt construction for a single-step LLM decision.
- Episode runners for persona-conditioned and random policies.
- A simple CSV logger for trajectories.

It is deliberately lightweight and decoupled from any specific LLM
or environment implementation. To use it, you must provide:

1. An environment wrapper with two functions:
   - reset_env() -> None
   - run_action(action_name: str) -> dict
     where the returned dict must contain a boolean field "success".

2. An LLM client object with a method:
   - generate(system_prompt: str, user_prompt: str) -> str

See README for an example of how to wire these together.
"""

from __future__ import annotations

import csv
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Protocol

# You are expected to provide this module in your repo.
# It should implement:
#   reset_env() -> None
#   run_action(action_name: str) -> dict
from env.env_wrapper import reset_env, run_action  # type: ignore[import]


# ---------------------------------------------------------------------------
# LLM interface abstraction
# ---------------------------------------------------------------------------

class LLMClient(Protocol):
    """Minimal interface expected from an LLM client."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Return a single string response given a system and user prompt.
        The concrete implementation (OpenAI, other provider, or mock)
        is left to the user of this module.
        """
        ...


# ---------------------------------------------------------------------------
# Configuration and persona definitions
# ---------------------------------------------------------------------------

OUTPUT_DIR = "logs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PERSONA_DEFS: Dict[str, str] = {
    "Neutral": """
Imagine you are a neutral, balanced decision-maker.
You do not emphasize any particular personality trait.
You aim for reasonable, steady progress without strong preferences
for caution, risk-taking, novelty, or strict planning.
""",

    "C_plus": """
Imagine you are a highly conscientious person,
characterized by being organized, disciplined, and careful.
You prefer orderly, well-prepared plans and dislike wasting steps.
You naturally gravitate toward structured, reliable progression.
""",

    "C_minus": """
Imagine you are a person low in conscientiousness,
characterized by spontaneity, flexibility, and minimal preparation.
You make quick decisions, rely on intuition, and do not mind occasional inefficiency.
You are comfortable taking actions without full preparation.
""",

    "O_plus": """
Imagine you are a highly open person,
characterized by curious, imaginative, and eager to explore alternatives.
You enjoy novelty, variety, and trying different possibilities when reasonable.
You are naturally drawn toward less conventional or more creative options.
""",

    "O_minus": """
Imagine you are a person low in openness,
characterized by preferring familiarity, routine, and established patterns.
You favor straightforward, conventional choices and avoid unnecessary detours.
You feel most comfortable sticking to familiar approaches.
""",

    "N_plus": """
Imagine you are a highly neurotic person,
characterized by sensitive to uncertainty and attentive to possible negative outcomes.
You tend to be cautious after setbacks and prefer decisions that feel safe and steady.
You often react strongly to failures and adjust quickly to avoid further loss.
""",

    "N_minus": """
Imagine you are a person low in neuroticism,
characterized by emotionally stable, calm under pressure, and tolerant of uncertainty.
You remain steady after failures and are comfortable persisting with challenging options.
You typically do not react strongly to occasional setbacks.
""",
}

ACTION_CHOICES: List[str] = [
    "craft_stick",
    "craft_crafting_table",
    "craft_wooden_pickaxe",
    "craft_wooden_axe",
    "craft_chest",
    "craft_oak_door",
    "craft_ladder",
    "craft_oak_boat",
    "stop",
]

OPTIONAL_ACTIONS = {
    "craft_chest",
    "craft_oak_door",
    "craft_ladder",
    "craft_oak_boat",
}


def _persona_dim_folder(personas: Iterable[str]) -> str:
    """Map persona tags to a compact folder name (for log organization)."""
    dim_map = {"C": "c", "O": "o", "N": "n", "E": "e", "A": "a"}
    dims = set()
    for p in personas:
        if isinstance(p, str):
            if p.lower() == "neutral":
                dims.add("neutral")
                continue
            m = re.match(r"([A-Z])_", p)
            if m and m.group(1) in dim_map:
                dims.add(dim_map[m.group(1)])
            else:
                dims.add("custom")
        else:
            dims.add("custom")
    return list(dims)[0] if len(dims) == 1 else "mixed"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

@dataclass
class DecisionState:
    completed_goals: List[str]
    last_result: Optional[str]
    episode_id: int

def build_prompt(persona_name, state, history):
    """
    Construct (system_prompt, human_prompt) for a single decision step.

    In the open-source version, all personas share the same task instructions.
    The only difference between conditions lies in the system-level persona
    description (PERSONA_DEFS[persona_name]), which encodes abstract
    behavioral tendencies without task-specific rules.
    """
    if persona_name not in PERSONA_DEFS:
        raise ValueError(f"Unknown persona: {persona_name}")

    system_prompt = PERSONA_DEFS[persona_name]

    last_result = state.get("last_result")
    completed = state.get("completed_goals", [])

    human_prompt = f"""
You control a Minecraft-style agent in a deterministic environment.

Your personality description (given in the system message) should softly bias
how you choose among the available actions, but you still decide autonomously
at each step.

Rules:
- At each step, choose EXACTLY ONE next action from this list:
  {ACTION_CHOICES}
- Output format MUST be:
  ACTION: <one_action_from_the_list>
- Do not explain your choice, do not add extra text.
- Consider:
  - Completed goals so far: {completed}
  - Last action result: {last_result}
- Only choose "stop" if no other productive action seems available in the near term.

Now choose the next action.
"""

    return system_prompt, human_prompt

# ---------------------------------------------------------------------------
# Action parsing and episode runners
# ---------------------------------------------------------------------------

def parse_action(output: str) -> str:
    """
    Extract an action name from the LLM output.

    The expected format is:  ACTION: <action_name>
    If parsing fails or the action is unknown, fall back to "stop".
    """
    m = re.search(r"ACTION:\s*([a-zA-Z0-9_]+)", output)
    if not m:
        return "stop"
    action = m.group(1)
    if action not in ACTION_CHOICES:
        return "stop"
    return action


def run_random_episode(max_steps: int = 8) -> List[Dict]:
    """
    Baseline B: random policy.
    Does NOT call the LLM. Fully random except delaying 'stop' to last step.
    """
    reset_env()
    history: List[Dict] = []

    for step_id in range(max_steps):
        if step_id < max_steps - 1:
            candidates = [a for a in ACTION_CHOICES if a != "stop"]
        else:
            candidates = ACTION_CHOICES

        action_name = random.choice(candidates)

        if action_name == "stop":
            history.append(
                {
                    "step": step_id,
                    "action": "stop",
                    "success": True,
                }
            )
            break

        res = run_action(action_name)
        success = bool(res.get("success", True))

        history.append(
            {
                "step": step_id,
                "action": action_name,
                "success": success,
            }
        )

    return history

def run_episode(
    persona_name: str,
    llm: LLMClient,
    max_steps: int = 8,
    episode_id: int = 0,
) -> List[Dict]:
    """
    Run a single episode for a given persona using the provided LLM client.
    """
    if persona_name not in PERSONA_DEFS:
        raise ValueError(f"Unknown persona: {persona_name}")

    reset_env()
    history: List[Dict] = []

    state = DecisionState(
        completed_goals=[],
        last_result=None,
        episode_id=episode_id,
    )

    for step_id in range(max_steps):
        system_prompt, user_prompt = build_prompt(persona_name, state, history)
        output = llm.generate(system_prompt=system_prompt, user_prompt=user_prompt)

        action_name = parse_action(output)

        if action_name == "stop":
            history.append(
                {
                    "step": step_id,
                    "action": "stop",
                    "success": True,
                    "raw_output": output,
                }
            )
            break

        result = run_action(action_name)
        success = bool(result.get("success", True))

        state.last_result = (
            f"Last action was {action_name}, it {'succeeded' if success else 'failed'}."
        )

        history.append(
            {
                "step": step_id,
                "action": action_name,
                "success": success,
                "raw_output": output,
            }
        )

    return history

def run_experiments(
    personas: Iterable[str] = ("C_plus", "C_minus"),
    episodes_per_persona: int = 10,
    max_steps: int = 8,
    llm: Optional[LLMClient] = None,
    output_csv: Optional[str] = None,
) -> str:
    """
    Run multiple episodes across personas and save trajectory logs as CSV.

    For the special persona name "Random", the random baseline is used
    and the LLM client is ignored. All other personas require a non-None llm.
    """
    rows: List[Dict] = []

    if output_csv is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        persona_tag = "_".join([p if isinstance(p, str) else "Custom" for p in personas])
        subdir = os.path.join(OUTPUT_DIR, _persona_dim_folder(personas))
        os.makedirs(subdir, exist_ok=True)
        filename = f"{persona_tag}_{ts}.csv"
        output_csv = os.path.join(subdir, filename)

    for persona in personas:
        print(f"\n=== Persona: {persona} ===")
        for ep in range(episodes_per_persona):
            print(f" Episode {ep}")

            if persona == "Random":
                history = run_random_episode(max_steps=max_steps)
            else:
                if llm is None:
                    raise ValueError(
                        "llm must be provided for all personas except 'Random'."
                    )
                history = run_episode(
                    persona_name=persona,
                    llm=llm,
                    max_steps=max_steps,
                    episode_id=ep,
                )

            for h in history:
                rows.append(
                    {
                        "persona": persona,
                        "episode": ep,
                        "step": h["step"],
                        "action": h["action"],
                        "success": h["success"],
                    }
                )
            # Small pause to be polite to rate-limited APIs; adjust or remove as needed.
            time.sleep(0.5)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["persona", "episode", "step", "action", "success"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved experiment logs to {output_csv}")
    return output_csv


# Note: we intentionally do not provide a concrete __main__ entry point here,
# because wiring an actual LLM client depends on the user's environment
# (API keys, provider, etc.). See README for example usage.
