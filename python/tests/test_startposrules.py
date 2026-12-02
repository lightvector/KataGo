"""
Unit tests for katago.game.startposrules, the Python check of the "rules" and "encorePhase" fields of start
position lines. The expected results match what KataGo's C++ Rules::parseRules and
Sgf::PositionSample::tryGetRulesAndEncorePhase do with the same input.
"""

import pytest

from katago.game.startposrules import parse_rules, validate_startpos_rules


def summary(rules):
    return (rules["ko"], rules["scoring"], rules["tax"], rules["suicide"], rules["button"], rules["whb"], rules["fpok"])


@pytest.mark.parametrize("rules,expected", [
    ("japanese", ("SIMPLE", "TERRITORY", "SEKI", False, False, "0", False)),
    (" Japanese\t", ("SIMPLE", "TERRITORY", "SEKI", False, False, "0", False)),
    ("chinese", ("SIMPLE", "AREA", "NONE", False, False, "N", True)),
    ("aga-button", ("SITUATIONAL", "AREA", "NONE", False, True, "N-1", True)),
    ("tromp-taylor", ("POSITIONAL", "AREA", "NONE", True, False, "0", False)),
    ("koSIMPLEscoreTERRITORYtaxSEKIsui0", ("SIMPLE", "TERRITORY", "SEKI", False, False, "0", False)),
    ("koSITUATIONALscoringAREAtaxALLsui1button1whbN-1fpok1komi7.5",
     ("SITUATIONAL", "AREA", "ALL", True, True, "N-1", True)),
    # Unspecified tax defaults by scoring rule, other unspecified fields come from tromp-taylor.
    ("scoreTERRITORY", ("POSITIONAL", "TERRITORY", "SEKI", True, False, "0", False)),
    ('{"ko":"SIMPLE","suicide":false}', ("SIMPLE", "AREA", "NONE", False, False, "0", False)),
    ({"scoring": "TERRITORY", "komi": 6.5}, ("POSITIONAL", "TERRITORY", "SEKI", True, False, "0", False)),
    # nlohmann json objects iterate in sorted key order, so "scoring" is applied after "score".
    ('{"scoring":"TERRITORY","score":"AREA"}', ("POSITIONAL", "TERRITORY", "SEKI", True, False, "0", False)),
])
def test_accepted(rules, expected):
    assert summary(parse_rules(rules)) == expected


@pytest.mark.parametrize("rules", [
    "",
    "  ",
    "notarules",
    "koSIMPLE scoreAREA x",
    "koBOGUS",
    "komi",
    "koSIMPLEkomi٧.٥",
    "koSIMPLEkomi７",
    '{"komi":7.25}',
    '{"komi":401}',
    '{"komi":true}',
    '{"suicide":1}',
    '{"bogus":"x"}',
    "{",
    {"komi": 10**400},
    5,
])
def test_rejected(rules):
    with pytest.raises(ValueError):
        parse_rules(rules)


ALLOWED = {
    "ko": ["SIMPLE", "POSITIONAL", "SITUATIONAL"],
    "scoring": ["AREA", "TERRITORY"],
    "tax": ["NONE", "SEKI", "ALL"],
    "suicide": [False, True],
    "button": [False, True],
}


@pytest.mark.parametrize("pos", [
    {},
    {"rules": None},
    {"rules": ""},
    {"rules": "chinese"},
    {"rules": "japanese", "encorePhase": 2},
    {"encorePhase": 1},
    {"rules": "tromp-taylor", "encorePhase": 0},
    {"exactStart": True},
    {"exactStart": False},
    {"exactStart": None},
])
def test_valid_lines(pos):
    assert validate_startpos_rules(pos, ALLOWED) is None


@pytest.mark.parametrize("pos", [
    {"rules": "notarules"},
    {"rules": {"komi": 10**400}},
    {"rules": "tromp-taylor", "encorePhase": 1},
    {"encorePhase": 3},
    {"encorePhase": 1.0},
    {"encorePhase": True},
    {"rules": "koSPIGHTscoreAREAtaxNONEsui1"},
    {"rules": "koSIMPLEscoreTERRITORYtaxSEKIsui1button1"},
    {"exactStart": "yes"},
    {"exactStart": 1},
])
def test_invalid_lines(pos):
    assert validate_startpos_rules(pos, ALLOWED) is not None
