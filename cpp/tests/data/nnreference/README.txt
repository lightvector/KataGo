Reference neural net outputs for runnnreferencetest.sh (in the cpp directory), which checks a build's outputs on
these positions with the small models in tests/models.

positions.txt has 60 positions, one start position json per line. Each line's "rules" field is used as given,
including komi, and "metadata" says where the position came from and why it was chosen. Most are from the
built-in game datasets that testgpuerror uses (9x9, 13x13, 19x19, 10x14, and various rectangular boards). For each
board size they were chosen to cover extremes as judged by a strong net: lowest and highest winrate, largest
score lead, lowest and highest policy entropy, most confident move, highest pass probability, a pass in the
history, the empty or handicap board at the start of a game, and a spread of policy entropies. The built-in
datasets all use the same rules and komi, so 13 lines are copies of other positions with different rules
(territory scoring, stone scoring, button, no suicide) or extreme komi.

The other files are the outputs of the Eigen backend for each model and neural net size, written by
"./runnnreferencetest.sh regenerate". testgpuerror skips positions on boards larger than the neural net size,
and checks that each reference output was computed from the same neural net inputs as its position.
