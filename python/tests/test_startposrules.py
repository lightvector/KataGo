"""
Unit tests for katago.game.startposrules, the Python check of the "rules" and "encorePhase" fields of start
position lines. The expected results match what KataGo's C++ Rules::parseRules and
Sgf::PositionSample::tryGetRulesAndEncorePhase do with the same input.
"""

import pytest

from katago.game.startposrules import parse_rules, validate_startpos_rules, validate_startpos_structure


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
    "koSIMPLEkomi7.25",
    "koSIMPLEkomi7.3",
    "koSIMPLEkomi401",
    "koSIMPLEkomi1e400",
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


def make_pos(**overrides):
    pos = {
        "board": "...../..X../.XO../...../...../", "xSize": 5, "ySize": 5, "nextPla": "B",
        "moveLocs": ["D4", "pass"], "movePlas": ["B", "W"], "initialTurnNumber": 3, "hintLoc": "",
        "weight": 1.0,
    }
    pos.update(overrides)
    return pos


@pytest.mark.parametrize("pos", [
    make_pos(),
    make_pos(moveLocs=["(4,0)", "A1"], hintLoc="C3"),
    make_pos(hintLoc="null"),
    make_pos(board="A B C D E/5 . . . . ./4 . . X . ./3 . X O . ./2 . . . . ./1 . . . . ./", metadata="x"),
    make_pos(board="O..../...../...../...../....X/", xSize=5, ySize=5),
])
def test_valid_structure(pos):
    assert validate_startpos_structure(pos, 19) is None


@pytest.mark.parametrize("pos", [
    make_pos(xSize=25, ySize=25, board="/".join(["." * 25] * 25)),
    make_pos(xSize=0),
    make_pos(xSize=5.0),
    make_pos(board="...../...../...../...../"),
    make_pos(board="....../...../...../...../...../"),
    make_pos(board="...q./...../...../...../...../"),
    make_pos(board=".\u00e9.\u00e9.\u00e9.\u00e9./..X../.XO../...../...../"),
    make_pos(board="XO.../O..../...../...../...../"),
    make_pos(nextPla="X"),
    make_pos(moveLocs=["Z9", "pass"]),
    make_pos(moveLocs=["I4", "pass"]),
    make_pos(moveLocs=["(5,0)", "pass"]),
    make_pos(moveLocs=["D4"]),
    make_pos(movePlas=["B", "Q"]),
    make_pos(hintLoc="T19"),
    make_pos(initialTurnNumber="3"),
    make_pos(metadata=5),
])
def test_invalid_structure(pos):
    assert validate_startpos_structure(pos, 19) is not None
