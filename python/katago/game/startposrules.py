"""
Validation of start position json lines, mirroring what KataGo's C++ does with them: the optional "rules",
"encorePhase", and "exactStart" fields (Rules::parseRules, Sgf::PositionSample::tryGetRulesAndEncorePhase, and
GameInitializer::isAllowedRules), and the board and moves (Sgf::PositionSample::ofJsonLine).

The parser accepts the same three formats as Rules::parseRules: named rulesets like "japanese", rules json,
and the compact format like "koSIMPLEscoreTERRITORYtaxSEKIsui0". It is meant never to accept anything the C++
rejects. friendlyPassOk and whiteHandicapBonus are parsed but not validated, since self-play replaces them
with its own values.
"""

import json
import math
import re
from typing import Any, Dict, List, Optional

KO_RULES = ["SIMPLE", "POSITIONAL", "SITUATIONAL", "SPIGHT"]
SCORING_RULES = ["AREA", "TERRITORY"]
TAX_RULES = ["NONE", "SEKI", "ALL"]
WHB_RULES = ["0", "N", "N-1"]

def _rules(ko, scoring, tax, suicide, button, whb, fpok):
    return {"ko": ko, "scoring": scoring, "tax": tax, "suicide": suicide, "button": button, "whb": whb, "fpok": fpok}

_NAMED_RULES = {}
def _add_named(names, rules):
    for name in names:
        _NAMED_RULES[name] = rules
_add_named(["japanese", "korean"], _rules("SIMPLE", "TERRITORY", "SEKI", False, False, "0", False))
_add_named(["chinese"], _rules("SIMPLE", "AREA", "NONE", False, False, "N", True))
_add_named(["chineseogs", "chinese_ogs", "chinese-ogs", "chinesekgs", "chinese_kgs", "chinese-kgs"],
           _rules("POSITIONAL", "AREA", "NONE", False, False, "N", True))
_add_named(["ancientarea", "ancient-area", "ancient_area", "ancient area",
            "stonescoring", "stone-scoring", "stone_scoring", "stone scoring"],
           _rules("SIMPLE", "AREA", "ALL", False, False, "0", True))
_add_named(["ancientterritory", "ancient-territory", "ancient_territory", "ancient territory"],
           _rules("SIMPLE", "TERRITORY", "ALL", False, False, "0", False))
_add_named(["agabutton", "aga-button", "aga_button", "aga button"],
           _rules("SITUATIONAL", "AREA", "NONE", False, True, "N-1", True))
_add_named(["aga", "bga", "french"], _rules("SITUATIONAL", "AREA", "NONE", False, False, "N-1", True))
_add_named(["nz", "newzealand", "new zealand", "new-zealand", "new_zealand"],
           _rules("SITUATIONAL", "AREA", "NONE", True, False, "0", True))
_add_named(["tromp-taylor", "tromp_taylor", "tromp taylor", "tromptaylor"],
           _rules("POSITIONAL", "AREA", "NONE", True, False, "0", False))
_add_named(["goe", "ing"], _rules("POSITIONAL", "AREA", "NONE", True, False, "0", True))

def _tromp_taylorish():
    return _rules("POSITIONAL", "AREA", "NONE", True, False, "0", False)

def _parse_json_rules(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("rules json is not an object")
    rules = _tromp_taylorish()
    tax_specified = False
    # nlohmann json objects iterate in sorted key order, which matters when both "score" and "scoring" are given.
    for key, value in sorted(obj.items()):
        if key in ("ko", "score", "scoring", "tax", "whiteHandicapBonus"):
            allowed = {"ko": KO_RULES, "score": SCORING_RULES, "scoring": SCORING_RULES, "tax": TAX_RULES, "whiteHandicapBonus": WHB_RULES}[key]
            if not isinstance(value, str) or value not in allowed:
                raise ValueError("invalid value for %s: %r" % (key, value))
            field = {"ko": "ko", "score": "scoring", "scoring": "scoring", "tax": "tax", "whiteHandicapBonus": "whb"}[key]
            rules[field] = value
            tax_specified = tax_specified or key == "tax"
        elif key in ("suicide", "hasButton", "friendlyPassOk"):
            if not isinstance(value, bool):
                raise ValueError("invalid value for %s: %r" % (key, value))
            rules[{"suicide": "suicide", "hasButton": "button", "friendlyPassOk": "fpok"}[key]] = value
        elif key == "komi":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("invalid komi: %r" % (value,))
            # Check the range first, since math.isfinite and float conversion overflow on huge python ints.
            if abs(value) > 400 or not math.isfinite(value) or (value * 2) != int(value * 2):
                raise ValueError("komi is not a half-integer or is too extreme: %r" % (value,))
        else:
            raise ValueError("unknown rules option: %s" % key)
    if not tax_specified:
        rules["tax"] = "SEKI" if rules["scoring"] == "TERRITORY" else "NONE"
    return rules

_COMPACT_FIELDS = [
    ("ko", "ko", [(v, v) for v in KO_RULES]),
    ("scoring", "scoring", [(v, v) for v in SCORING_RULES]),
    ("score", "scoring", [(v, v) for v in SCORING_RULES]),
    ("tax", "tax", [(v, v) for v in TAX_RULES]),
    ("sui", "suicide", [("1", True), ("0", False)]),
    ("button", "button", [("1", True), ("0", False)]),
    ("whb", "whb", [("0", "0"), ("N-1", "N-1"), ("N", "N")]),
    ("fpok", "fpok", [("1", True), ("0", False)]),
]
# ASCII digits only. Python's \d and float() also accept other unicode digits, which the C++ rejects.
_KOMI_RE = re.compile(r"^[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)$")
_WHITESPACE = " \t\r\n\v\f"

def _is_ascii_alpha(c):
    return ("A" <= c <= "Z") or ("a" <= c <= "z")

def _parse_compact_rules(s_orig: str) -> Dict[str, Any]:
    rules = _tromp_taylorish()
    s = s_orig.strip(_WHITESPACE)
    if len(s) == 0:
        raise ValueError("empty rules")
    tax_specified = False
    while len(s) > 0:
        if s.startswith("komi"):
            s = s[4:].strip(_WHITESPACE)
            end = 0
            while end < len(s) and not _is_ascii_alpha(s[end]) and s[end] not in _WHITESPACE:
                end += 1
            if not _KOMI_RE.match(s[:end]):
                raise ValueError("could not parse komi in rules: " + s_orig)
            komi = float(s[:end])
            if abs(komi) > 400 or (komi * 2) != int(komi * 2):
                raise ValueError("komi is not a half-integer or is too extreme in rules: " + s_orig)
            s = s[end:].strip(_WHITESPACE)
            continue
        for prefix, field, values in _COMPACT_FIELDS:
            # Like the C++, "ko" is checked after "komi", and "scoring" before "score".
            if s.startswith(prefix):
                s = s[len(prefix):].strip(_WHITESPACE)
                for text, value in values:
                    if s.startswith(text):
                        s = s[len(text):].strip(_WHITESPACE)
                        rules[field] = value
                        tax_specified = tax_specified or field == "tax"
                        break
                else:
                    raise ValueError("could not parse rules: " + s_orig)
                break
        else:
            raise ValueError("could not parse rules: " + s_orig)
    if not tax_specified:
        rules["tax"] = "SEKI" if rules["scoring"] == "TERRITORY" else "NONE"
    return rules

def parse_rules(rules: Any) -> Dict[str, Any]:
    """Parse the "rules" field of a start position line. Raises ValueError if KataGo would fail to parse it."""
    if isinstance(rules, dict):
        return _parse_json_rules(rules)
    if not isinstance(rules, str):
        raise ValueError("rules must be a string or a json object, got %r" % (rules,))
    lowered = rules.strip(_WHITESPACE).lower() if rules.isascii() else None
    if lowered in _NAMED_RULES:
        return dict(_NAMED_RULES[lowered])
    if rules.startswith("{"):
        try:
            obj = json.loads(rules)
        except ValueError:
            raise ValueError("could not parse rules json: " + rules)
        return _parse_json_rules(obj)
    return _parse_compact_rules(rules)

def read_allowed_rules_from_config(path: str) -> Dict[str, List[Any]]:
    """Read koRules, scoringRules, taxRules, multiStoneSuicideLegals, hasButtons from a KataGo selfplay config."""
    values = {}
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line.startswith("@include"):
                raise ValueError("config includes other files, not supported here: " + path)
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = [v.strip() for v in value.split(",") if v.strip() != ""]
    def bools(key):
        return [v.lower() in ("true", "1") for v in values[key]]
    return {
        "ko": values["koRules"],
        "scoring": values["scoringRules"],
        "tax": values["taxRules"],
        "suicide": bools("multiStoneSuicideLegals"),
        "button": bools("hasButtons"),
    }

def validate_startpos_rules(pos: Dict[str, Any], allowed: Optional[Dict[str, List[Any]]] = None) -> Optional[str]:
    """
    Check the "rules", "encorePhase", and "exactStart" fields of a parsed start position line. If allowed is given
    (from read_allowed_rules_from_config), also check that the rules are ones that run can choose.
    Returns None if fine, otherwise an error message.
    """
    rules = pos.get("rules")
    parsed = None
    # Like the C++, null and the empty string both mean unspecified.
    if rules is not None and rules != "":
        try:
            parsed = parse_rules(rules)
        except ValueError as e:
            return str(e)
        if allowed is not None:
            for field in ("ko", "scoring", "tax", "suicide"):
                if parsed[field] not in allowed[field]:
                    return "rules %s: %s %s is not allowed by the config" % (rules, field, parsed[field])
            if parsed["button"] and (parsed["scoring"] != "AREA" or True not in allowed["button"]):
                return "rules %s: button is not allowed with these rules and config" % (rules,)
            if not parsed["button"] and parsed["scoring"] == "AREA" and False not in allowed["button"]:
                return "rules %s: no button is not allowed by the config" % (rules,)

    encore_phase = pos.get("encorePhase")
    if encore_phase is not None:
        if isinstance(encore_phase, bool) or not isinstance(encore_phase, int) or encore_phase not in (0, 1, 2):
            return "encorePhase must be 0, 1, or 2, got %r" % (encore_phase,)
        if encore_phase > 0 and parsed is not None and parsed["scoring"] != "TERRITORY":
            return "encorePhase %d requires territory scoring, but rules are %s" % (encore_phase, rules)

    exact_start = pos.get("exactStart")
    if exact_start is not None and not isinstance(exact_start, bool):
        return "exactStart must be true or false, got %r" % (exact_start,)
    return None

_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_PLAYERS = ("b", "w", "black", "white")

def _is_json_int(value):
    return isinstance(value, int) and not isinstance(value, bool)

def _split_like_cpp(s, delim):
    """Global::split in the C++, which splits with getline: no token after a trailing delimiter, none for ""."""
    parts = s.split(delim)
    if s == "" or s.endswith(delim):
        parts = parts[:-1]
    return parts

def _parse_letter_coordinate(c):
    if "A" <= c <= "H":
        return ord(c) - ord("A")
    if "a" <= c <= "h":
        return ord(c) - ord("a")
    if "J" <= c <= "Z":
        return ord(c) - ord("A") - 1
    if "j" <= c <= "z":
        return ord(c) - ord("a") - 1
    return None

def _is_valid_loc(loc, x_size, y_size):
    """Whether Location::tryOfString in the C++ accepts loc on a board of this size."""
    s = loc.strip(_WHITESPACE)
    if len(s) < 2:
        return False
    if s.lower() in ("pass", "pss"):
        return True
    if s[0] == "(":
        if s[-1] != ")":
            return False
        pieces = _split_like_cpp(s[1:-1], ",")
        if len(pieces) != 2 or not all(_INT_RE.match(p.strip(_WHITESPACE)) for p in pieces):
            return False
        x, y = int(pieces[0]), int(pieces[1])
        return 0 <= x < x_size and 0 <= y < y_size
    x = _parse_letter_coordinate(s[0])
    if x is None:
        return False
    if _is_ascii_alpha(s[1]):
        x1 = _parse_letter_coordinate(s[1])
        if x1 is None:
            return False
        x = (x + 1) * 25 + x1
        s = s[2:]
    else:
        s = s[1:]
    s = s.strip(_WHITESPACE)
    if not _INT_RE.match(s):
        return False
    y = y_size - int(s)
    return 0 <= x < x_size and 0 <= y < y_size

def _board_error(board, x_size, y_size):
    """Mirrors Board::parseBoard with '/' between rows. Returns None if fine, otherwise an error message."""
    lines = _split_like_cpp(board.strip(_WHITESPACE), "/")
    if len(lines) == y_size + 1 and lines[0].startswith("A"):
        lines = lines[1:]
    if len(lines) != y_size:
        return "board has %d rows, expected %d" % (len(lines), y_size)
    colors = []
    for line in lines:
        line = line.strip(_WHITESPACE).lstrip("0123456789").strip(_WHITESPACE)
        if len(line) == x_size:
            chars = line
        elif len(line) == 2 * x_size - 1:
            chars = line[::2]
        else:
            return "board row %r does not have %d points" % (line, x_size)
        row = []
        for c in chars:
            if c in ".*,` ":
                row.append(0)
            elif c in "xX":
                row.append(1)
            elif c in "oO":
                row.append(2)
            else:
                return "could not parse board character %r" % (c,)
        colors.append(row)
    # The C++ places the stones one by one and fails on a group without liberties. Checking only the final
    # position is equivalent, since a group without liberties can never gain one from later stones.
    seen = [[False] * x_size for _ in range(y_size)]
    for y0 in range(y_size):
        for x0 in range(x_size):
            if colors[y0][x0] == 0 or seen[y0][x0]:
                continue
            color = colors[y0][x0]
            stack = [(x0, y0)]
            seen[y0][x0] = True
            has_liberty = False
            while stack:
                x, y = stack.pop()
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < x_size and 0 <= ny < y_size:
                        if colors[ny][nx] == 0:
                            has_liberty = True
                        elif colors[ny][nx] == color and not seen[ny][nx]:
                            seen[ny][nx] = True
                            stack.append((nx, ny))
            if not has_liberty:
                return "board has a group without liberties at row %d column %d" % (y0 + 1, x0 + 1)
    return None

def validate_startpos_structure(pos: Dict[str, Any], max_board_len: int) -> Optional[str]:
    """
    Check the fields of a parsed start position line that Sgf::PositionSample::ofJsonLine needs, and that the board
    fits in max_board_len, which a contribute client requires of every start position in a task.
    Returns None if fine, otherwise an error message.
    """
    x_size = pos.get("xSize")
    y_size = pos.get("ySize")
    if not _is_json_int(x_size) or not _is_json_int(y_size) or not (1 <= x_size <= max_board_len and 1 <= y_size <= max_board_len):
        return "xSize and ySize must be integers from 1 to %d, got %r and %r" % (max_board_len, x_size, y_size)
    board = pos.get("board")
    if not isinstance(board, str):
        return "board must be a string"
    # The C++ reads the board as bytes, so any non-ASCII character puts a byte on a point it cannot parse.
    if not board.isascii():
        return "board must contain only ASCII characters"
    error = _board_error(board, x_size, y_size)
    if error is not None:
        return error
    next_pla = pos.get("nextPla")
    if not isinstance(next_pla, str) or next_pla.lower() not in _PLAYERS:
        return "nextPla must be B or W, got %r" % (next_pla,)
    move_locs = pos.get("moveLocs")
    move_plas = pos.get("movePlas")
    if not isinstance(move_locs, list) or not isinstance(move_plas, list) or len(move_locs) != len(move_plas):
        return "moveLocs and movePlas must be lists of the same length"
    for loc in move_locs:
        if not isinstance(loc, str) or not _is_valid_loc(loc, x_size, y_size):
            return "invalid move location %r for a %dx%d board" % (loc, x_size, y_size)
    for pla in move_plas:
        if not isinstance(pla, str) or pla.lower() not in _PLAYERS:
            return "invalid move player %r" % (pla,)
    if not _is_json_int(pos.get("initialTurnNumber")):
        return "initialTurnNumber must be an integer, got %r" % (pos.get("initialTurnNumber"),)
    hint_loc = pos.get("hintLoc")
    if not isinstance(hint_loc, str):
        return "hintLoc must be a string, got %r" % (hint_loc,)
    if hint_loc.strip(_WHITESPACE).lower() not in ("", "''", '""', "null", "'null'", '"null"') and not _is_valid_loc(hint_loc, x_size, y_size):
        return "invalid hintLoc %r for a %dx%d board" % (hint_loc, x_size, y_size)
    if "metadata" in pos and not isinstance(pos["metadata"], str):
        return "metadata must be a string"
    return None
