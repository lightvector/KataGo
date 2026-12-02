"""
Validation of the optional "rules", "encorePhase", and "exactStart" fields of start position json lines,
mirroring what KataGo's C++ does with them (Rules::parseRules, Sgf::PositionSample::tryGetRulesAndEncorePhase, and
GameInitializer::isAllowedRules).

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
            if not _KOMI_RE.match(s[:end]) or abs(float(s[:end])) > 1e5:
                raise ValueError("could not parse komi in rules: " + s_orig)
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
