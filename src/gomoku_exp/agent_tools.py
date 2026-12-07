import json
import re
import subprocess
import base64
from pathlib import Path

'''
Existing models:
claude-opus-4-8
claude-fable-5
claude-fable-5-1
claude-haiku-4-5
'''

class PiCallError(RuntimeError):
    """Pi could not complete a request; this is not an invalid game action."""

def query_pi(prompt, *, system_prompt, provider, model, images=(), timeout=90, thinking="medium"):
    """Return Pi's final text, without saving a session or enabling tools.

    Uses existing authentication and inherited configuration; it does not change
    either. Pass an exact model ID and provider name. Optional image paths are
    attached to the prompt. No shell is invoked.
    """
    image_args = []
    for image in images:
        path = Path(image)
        if not path.is_file():
            raise PiCallError(f"Image file not found: {path}")
        image_args.append(f"@{path.resolve()}")

    command = [
        "pi", "--print", "--mode", "text",
        "--no-session", "--no-tools", "--no-extensions", "--no-skills",
        "--no-prompt-templates", "--no-context-files", "--no-approve",
        "--provider", provider, "--model", model,
        "--system-prompt", system_prompt,
        "--thinking", thinking,
        *image_args,
    ]
    try:
        result = subprocess.run(
            command, input=prompt, capture_output=True, text=True,
            timeout=timeout, check=False,
        )
    except FileNotFoundError:
        raise PiCallError(
            "Pi executable not found. Install Pi and check that 'pi --version' works."
        ) from None
    except subprocess.TimeoutExpired:
        raise PiCallError(
            f"Pi exceeded the {timeout}-second timeout. This helper did not retry it."
        ) from None
    except OSError:
        raise PiCallError("Could not start Pi. Check its installation and permissions.") from None
    if result.returncode != 0:
        # Do not include diagnostics that might contain account or credential data.
        raise PiCallError(
            f"Pi exited with status {result.returncode}. Check authentication, "
            "provider/model selection, and available usage before trying again."
        )
    return result.stdout


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Repeated JSON keys are not allowed.")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-JSON numeric constant {value} is not allowed.")

def parse_action(reply, n_actions):
    """Parse exactly {\"action\": INTEGER}, with a 1-based legal action index.

    Whitespace around JSON is allowed. Markdown fences, extra fields, repeated
    keys, booleans, fractional numbers, and out-of-range indices are rejected.
    """
    if type(n_actions) is not int or n_actions < 1:
        raise ValueError("n_actions must be a positive integer.")
    if not isinstance(reply, str):
        raise ValueError("The action response must be text.")
    try:
        value = json.loads(
            reply, object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except json.JSONDecodeError:
        raise ValueError("Expected one JSON object containing only the action field.") from None
    if not isinstance(value, dict) or set(value) != {"action"}:
        raise ValueError("Expected exactly one JSON field named action.")
    action = value["action"]
    if type(action) is not int or not 1 <= action <= n_actions:
        raise ValueError(f"action must be an integer from 1 to {n_actions}.")
    return action

def parse_action_with_AB(reply, n_actions):
    """Parse exactly {\"action\": INTEGER}, with a 1-based legal action index.

    Whitespace around JSON is allowed. Markdown fences, extra fields, repeated
    keys, booleans, fractional numbers, and out-of-range indices are rejected.
    """
    if type(n_actions) is not int or n_actions < 1:
        raise ValueError("n_actions must be a positive integer.")
    if not isinstance(reply, str):
        raise ValueError("The action response must be text.")
    try:
        value = json.loads(
            reply, object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except json.JSONDecodeError:
        raise ValueError("Expected one JSON object containing only the action field.") from None
    if not isinstance(value, dict) or set(value) != {"action"}:
        raise ValueError("Expected exactly one JSON field named action.")
    action = value["action"]
    if action not in ['A', 'B']:
        raise ValueError("action must be 'A' or 'B'.")
    return action


_COORD_RE = re.compile(r"^([A-Oa-o])(1[0-5]|[1-9])$")
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def _strip_code_fence(reply):
    """Allow one surrounding ```json ... ``` fence (models add it often);
    anything else around the JSON is still rejected."""
    text = reply.strip()
    match = _FENCE_RE.match(text)
    return match.group(1) if match else text


def _strict_json(reply):
    try:
        return json.loads(
            _strip_code_fence(reply), object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except json.JSONDecodeError:
        raise ValueError("Expected a single JSON object.") from None


def _coord(value, field="move"):
    if not isinstance(value, str) or not _COORD_RE.match(value.strip()):
        raise ValueError(f"{field} must be a coordinate from A1 to O15, e.g. \"H8\".")
    return value.strip().upper()


_OBJECT_RE = re.compile(r"\{[^{}]*\}")


def extract_last_json_object(reply):
    """Return the last {...} block in a reply that may contain other text
    (for example a few sentences of reasoning before the answer), or None."""
    if not isinstance(reply, str):
        return None
    blocks = _OBJECT_RE.findall(reply)
    return blocks[-1] if blocks else None


def parse_move_lenient(reply):
    """Like parse_move, but accepts text around the JSON object and uses the
    last object in the reply. Returns (move, confidence, had_extra_text)."""
    try:
        move, confidence = parse_move(reply)
        return move, confidence, False
    except ValueError:
        block = extract_last_json_object(reply)
        if block is None:
            raise ValueError("No JSON object found in the reply.") from None
        move, confidence = parse_move(block)
        return move, confidence, True


def parse_move(reply):
    """Parse exactly {"move": "H8", "confidence": 0.62} -> ("H8", 0.62).

    The move must be a coordinate A1-O15 (letter = column A-O, number = row 1-15).
    Confidence must be a number in [0, 1]; booleans are rejected. Extra or
    repeated fields are rejected. Whether the point is empty is checked by the
    caller, which owns the board.
    """
    if not isinstance(reply, str):
        raise ValueError("The move response must be text.")
    value = _strict_json(reply)
    if not isinstance(value, dict) or set(value) != {"move", "confidence"}:
        raise ValueError('Expected exactly two JSON fields: "move" and "confidence".')
    move = _coord(value["move"])
    confidence = value["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be a number from 0 to 1.")
    return move, float(confidence)


def parse_transcription(reply):
    """Parse exactly {"black": ["H8", ...], "white": [...]} -> (set, set)."""
    if not isinstance(reply, str):
        raise ValueError("The transcription response must be text.")
    value = _strict_json(reply)
    if not isinstance(value, dict) or set(value) != {"black", "white"}:
        raise ValueError('Expected exactly two JSON fields: "black" and "white".')
    out = []
    for key in ("black", "white"):
        stones = value[key]
        if not isinstance(stones, list):
            raise ValueError(f"{key} must be a list of coordinates.")
        out.append({_coord(s, key) for s in stones})
    return out[0], out[1]


class GomokuParser:
    def __init__(self, player, turn, response):
        self.player = player
        self.t = turn
        self.response = response

def test_pi_agent():
    return query_pi(prompt="How many 'r's in strawberry?",
        system_prompt="You are an expert linguist.",
        provider="anthropic",
        model="claude-opus-4-8",
        timeout=120
    )

def test_pi_agent_with_image():
    return query_pi(
        prompt="What fruit is in the image?",
        system_prompt="You are an apple farmer in California.",
        provider="anthropic",
        model="claude-opus-4-8",
        images=[
            "./apple.jpeg"
        ],
        timeout=120,
        thinking="high"
    )

if __name__ == '__main__':
    print(test_pi_agent())
    print(test_pi_agent_with_image())