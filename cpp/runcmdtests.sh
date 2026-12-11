#!/bin/bash -eu

mkdir -p tests/results/gtp
rm -f tests/results/gtp/*
for CMDFILE in tests/gtp/*
do
    echo $CMDFILE
    BASENAME=$(basename "$CMDFILE")
    ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/$BASENAME.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false" < $CMDFILE 1> tests/results/gtp/$BASENAME.stdout 2> tests/results/gtp/$BASENAME.stderr
done

# Same as above, but allowing the cleanup phases, for passes for ko, games that begin in a cleanup phase, and how
# rule changes, undo and moves or searches out of turn treat them.
for CMDFILE in tests/gtpcleanupallowed/*
do
    echo $CMDFILE
    BASENAME=$(basename "$CMDFILE")
    ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/$BASENAME.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, preventCleanupPhase=false" < $CMDFILE 1> tests/results/gtp/$BASENAME.stdout 2> tests/results/gtp/$BASENAME.stderr
done

# Same as the first loop, but with the neural net always at its maximum size, so that boards smaller than the
# net exercise the output paths whose board indexing differs from the net's.
for CMDFILE in tests/gtpforcemaxnn/*
do
    echo $CMDFILE
    BASENAME=$(basename "$CMDFILE")
    ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/forcemaxnn_$BASENAME.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, gtpForceMaxNNSize=true" < $CMDFILE 1> tests/results/gtp/forcemaxnn_$BASENAME.stdout 2> tests/results/gtp/forcemaxnn_$BASENAME.stderr
done

# Territory scoring only reaches a real game end (rather than a search-estimated score) when the
# cleanup phases are allowed, so this one needs preventCleanupPhase=false and cannot be a plain
# tests/gtp/ file sharing the config above. Scores a seki whose ko mouth at F6 is a point for black
# only under rules version 2, so flipping excludeTerritoryAdjacentToAtari moves the score by one.
echo tests/results/gtp/excludeterritoryscore
echo -e 'boardsize 7\nkata-set-rules {"ko":"SIMPLE","scoring":"TERRITORY","tax":"NONE","suicide":false,"hasButton":false,"friendlyPassOk":false,"whiteHandicapBonus":"0"}\nkomi 0\nset_position w d7 b e7 b f7 b g7 w a6 w b6 w c6 w d6 b e6 b g6 b a5 b b5 b c5 b d5 w e5 b f5 b g5 w a4 b c4 w d4 w e4 w f4 w g4 w a3 w b3 b c3 w d3 b e3 w g3 w a2 b b2 b c2 w d2 b f2 w g2 w a1 b c1 w d1 w e1 b f1 b g1\nplay b pass\nplay w pass\nplay b pass\nplay w pass\nplay b pass\nplay w pass\nfinal_score\nprintsgf -\nkata-set-param excludeTerritoryAdjacentToAtari true\nfinal_score\nprintsgf -\nkata-set-param excludeTerritoryAdjacentToAtari false\nfinal_score' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/excludeterritoryscore.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, preventCleanupPhase=false, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false" 1> tests/results/gtp/excludeterritoryscore.stdout 2> tests/results/gtp/excludeterritoryscore.stderr

echo tests/results/gtp/defaultkomitt
echo 'genmove_debug b' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/defaultkomitt.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, rules=, scoringRule=AREA,koRule=POSITIONAL,multiStoneSuicideLegal=false,taxRule=NONE,hasButton=false" 1> tests/results/gtp/defaultkomitt.stdout 2> tests/results/gtp/defaultkomitt.stderr
echo tests/results/gtp/defaultkomiterr
echo 'genmove_debug b' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/defaultkomiterr.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, rules=, scoringRule=TERRITORY,koRule=POSITIONAL,multiStoneSuicideLegal=false,taxRule=NONE,hasButton=false" 1> tests/results/gtp/defaultkomiterr.stdout 2> tests/results/gtp/defaultkomiterr.stderr
echo tests/results/gtp/defaultkomibutton
echo 'genmove_debug b' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/defaultkomibutton.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, rules=, scoringRule=AREA,koRule=POSITIONAL,multiStoneSuicideLegal=false,taxRule=NONE,hasButton=true" 1> tests/results/gtp/defaultkomibutton.stdout 2> tests/results/gtp/defaultkomibutton.stderr
echo tests/results/gtp/forcedkomi
echo -e 'genmove_debug b\nkomi 3.5\ngenmove_debug w\nclear_board\nkomi 4.5\ngenmove_debug b\nkata-set-rules chinese\ngenmove_debug w' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/forcedkomi.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, rules=, scoringRule=AREA,koRule=POSITIONAL,multiStoneSuicideLegal=false,taxRule=NONE,hasButton=true,ignoreGTPAndForceKomi=5.5" 1> tests/results/gtp/forcedkomi.stdout 2> tests/results/gtp/forcedkomi.stderr
echo tests/results/gtp/avoidcorners
echo -e 'genmove_debug b\ngenmove_debug w\ngenmove_debug b\ngenmove_debug w\n' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/avoidcorners.log, logDir=, logTimeStamp=false, maxVisits=1500, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, avoidSgfPatternUtility=0.3, avoidSgfPatternLambda=0.0, avoidSgfPatternMinTurnNumber=0, avoidSgfPatternMaxFiles=100, avoidSgfPatternAllowedNames=, avoidSgfPatternDirs=tests/data/cornermoves.sgf, rootPolicyTemperature=1.5, cpuctUtilityStdevScale=0.4" 1> tests/results/gtp/avoidcorners.stdout 2> tests/results/gtp/avoidcorners.stderr
echo tests/results/gtp/rootsymprune
echo -e 'genmove_debug b\ngenmove_debug w\ngenmove_debug b' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/rootsymprune.log, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=true, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, logSearchInfoForChosenMove = true" 1> tests/results/gtp/rootsymprune.stdout 2> tests/results/gtp/rootsymprune.stderr
echo tests/results/gtp/nologconfig
echo -e 'genmove_debug b\ngenmove_debug w\ngenmove_debug b' | ./katago gtp -config configs/gtp_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/gtp/nologconfig.log, logConfigContents=false, logDir=, logTimeStamp=false, maxVisits=100, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false" 1> tests/results/gtp/nologconfig.stdout 2> tests/results/gtp/nologconfig.stderr
echo tests/results/gtp/genmoveanalyze
echo -e 'kata-genmove_analyze b\nkomi 5\nkata-genmove_analyze w rootInfo true\nkata-genmove_analyze b rootInfo true noResultValue true' | ./katago gtp -config configs/gtp_example.cfg -model models/b18c384nbt-uec.bin.gz -override-config "logFile=tests/results/gtp/genmoveanalyze.log, logConfigContents=false, logDir=, logTimeStamp=false, maxVisits=30, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, defaultBoardSize = 9" 1> tests/results/gtp/genmoveanalyze.stdout 2> tests/results/gtp/genmoveanalyze.stderr
echo tests/results/gtp/searchcancellable
echo -e 'kata-search_analyze b\nkata-genmove_analyze b\nkomi 5\nkata-search_analyze_cancellable w rootInfo true\nkata-search_cancellable w' | ./katago gtp -config configs/gtp_example.cfg -model models/b18c384nbt-uec.bin.gz -override-config "logFile=tests/results/gtp/searchcancellable.log, logConfigContents=false, logDir=, logTimeStamp=false, maxVisits=500, maxPlayouts=10000, numSearchThreads=1, nnRandomize=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, defaultBoardSize = 9" 1> tests/results/gtp/searchcancellable.stdout 2> tests/results/gtp/searchcancellable.stderr
echo tests/results/gtp/humansl
echo -e 'genmove b\ngenmove w\ngenmove b\ngenmove w\ngenmove b\ngenmove w\ngenmove b\ngenmove w\ngenmove b\ngenmove w\nkata-raw-human-nn 0\nkata-get-params\nkata-get-param humanSLProfile\nkata-set-param humanSLProfile preaz_5d\ngenmove b\ngenmove w\ngenmove b\ngenmove w\ngenmove b\ngenmove w\ngenmove b\ngenmove w\nkata-get-param humanSLProfile' | ./katago gtp -config configs/gtp_human5k_example.cfg -model models/b18c384nbt-uec.bin.gz -human-model models/b18c384nbt-humanv0.bin.gz -override-config "logFile=tests/results/gtp/humansl.log, logConfigContents=false, logDir=, logTimeStamp=false, numSearchThreads=1, nnRandomize=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, defaultBoardSize = 19, humanSLProfile = preaz_12k" 1> tests/results/gtp/humansl.stdout 2> tests/results/gtp/humansl.stderr
echo tests/results/gtp/humansl2
echo -e 'loadsgf tests/data/humanslbigdiff.sgf\nkata-search_analyze w' | ./katago gtp -config configs/gtp_human5k_example.cfg -model models/b18c384nbt-uec.bin.gz -human-model models/b18c384nbt-humanv0.bin.gz -override-config "logFile=tests/results/gtp/humansl2.log, logConfigContents=false, logDir=, logTimeStamp=false, numSearchThreads=1, nnRandomize=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, defaultBoardSize = 19, humanSLProfile = preaz_12k, humanSLRootExploreProbWeightless = 0.8, humanSLCpuctPermanent = 2.0, maxVisits=30" 1> tests/results/gtp/humansl2.stdout 2> tests/results/gtp/humansl2.stderr

sed 's/^Time taken:.*/Time taken: ###/g' -i tests/results/gtp/*

mkdir -p tests/results/cmd
rm -f tests/results/cmd/*
./katago analysis -help > tests/results/cmd/analysis_help.stdout
./katago benchmark -help > tests/results/cmd/benchmark_help.stdout
./katago contribute -help > tests/results/cmd/contribute_help.stdout
./katago genconfig -help > tests/results/cmd/genconfig_help.stdout
./katago gtp -help > tests/results/cmd/gtp_help.stdout
./katago gatekeeper -help > tests/results/cmd/gatekeeper_help.stdout
./katago match -help > tests/results/cmd/match_help.stdout
./katago selfplay -help > tests/results/cmd/selfplay_help.stdout


mkdir -p tests/results/analysis
rm -f tests/results/analysis/*
for CMDFILE in tests/analysis/*.txt
do
    echo $CMDFILE
    BASENAME=$(basename "$CMDFILE")
    ./katago analysis -config configs/analysis_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/analysis/$BASENAME.log, logDir=, logTimeStamp=false, logAllRequests=true, logAllResponses=true, logSearchInfo=true, maxVisits=100, maxPlayouts=10000, numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=analysisTest, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false" < $CMDFILE 1> tests/results/analysis/$BASENAME.stdout 2> tests/results/analysis/$BASENAME.stderr
done

cat tests/analysis/basic.txt | ./katago analysis -config configs/analysis_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/analysis/basic_sidetomove.txt.log, logDir=, logTimeStamp=false, logAllRequests=true, logAllResponses=true, logSearchInfo=true, maxVisits=100, maxPlayouts=10000, numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=analysisTest, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, reportAnalysisWinratesAs=SIDETOMOVE" 1> tests/results/analysis/basic_sidetomove.stdout 2> tests/results/analysis/basic_sidetomove.stderr

cat tests/analysis/symmetry.txt | ./katago analysis -config configs/analysis_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/analysis/symmetry_with_pruning.txt.log, logDir=, logTimeStamp=false, logAllRequests=true, logAllResponses=true, logSearchInfo=true, maxVisits=100, maxPlayouts=10000, numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, rootSymmetryPruning=true, nnRandSeed=analysisTest, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false" 1> tests/results/analysis/symmetry_with_pruning.stdout 2> tests/results/analysis/symmetry_with_pruning.stderr

cat tests/analysis/pvvisits.txt | ./katago analysis -config configs/analysis_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -override-config "logFile=tests/results/analysis/pvvisits_nograph.txt.log, logDir=, logTimeStamp=false, logAllRequests=true, logAllResponses=true, logSearchInfo=true, numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=analysisTest, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, useGraphSearch=false" 1> tests/results/analysis/pvvisits_nograph.stdout 2> tests/results/analysis/pvvisits_nograph.stderr

cat tests/analysis/humansl.txt.noauto | ./katago analysis -config configs/analysis_example.cfg -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz -human-model models/b18c384nbt-humanv0.bin.gz -override-config "logFile=tests/results/analysis/humansl_sidetomove.txt.log, logDir=, logTimeStamp=false, logAllRequests=true, logAllResponses=true, logSearchInfo=true, maxVisits=100, maxPlayouts=10000, numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=analysisTest, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, reportAnalysisWinratesAs=SIDETOMOVE, humanSLProfile = preaz_18k" 1> tests/results/analysis/humansl_sidetomove.stdout 2> tests/results/analysis/humansl_sidetomove.stderr

(
    rm -rf tmp/evalcachecmdtest/
    mkdir -p tmp/evalcachecmdtest/
    mkfifo tmp/evalcachecmdtest/input
    mkfifo tmp/evalcachecmdtest/feedback
    ./katago analysis -config configs/analysis_example.cfg -model tests/models/g170e-b10c128-s1141046784-d204142634.bin.gz -override-config "logFile=tests/results/analysis/eval_cache.txt.log, logDir=, logTimeStamp=false, logAllRequests=true, logAllResponses=true, logSearchInfo=true, numAnalysisThreads=1, numSearchThreadsPerAnalysisThread=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=analysisTest, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, useGraphSearch=true, useEvalCache=true, evalCacheMinVisits=10" < tmp/evalcachecmdtest/input > tmp/evalcachecmdtest/feedback &
    { head -1 tests/analysis/evalcache.txt; tail -n +2 tests/analysis/evalcache.txt | while read -r L; do read -r _ < tmp/evalcachecmdtest/feedback; echo "$L"; done; } > tmp/evalcachecmdtest/input
    rm -r tmp/evalcachecmdtest/
) > /dev/null 2> /dev/null

echo "checkbook"
./katago checkbook -book-file tests/data/test.katabook > tests/results/checkbook.txt

echo "match"
rm -f tests/results/matchsgfs/*
rm -f tests/results/matchsgfs2/*
rm tests/results/match.txt

./katago match -config tests/data/configs/matchtest.cfg -sgf-output-dir tests/results/matchsgfs/ >> tests/results/match.txt
mv tests/results/matchsgfs/* tests/results/matchsgfs/games.sgfs
./katago match -config tests/data/configs/matchtest2.cfg -sgf-output-dir tests/results/matchsgfs2/ >> tests/results/match.txt
mv tests/results/matchsgfs2/* tests/results/matchsgfs2/games.sgfs

function countSides() {
    echo $1 >> tests/results/match.txt
    (
        echo "Black AAA "; grep 'PB\[AAA\]' $1 | wc -l
        echo "Black BBB "; grep 'PB\[BBB\]' $1 | wc -l
        echo "Black CCC "; grep 'PB\[CCC\]' $1 | wc -l
        echo "Black DDD "; grep 'PB\[DDD\]' $1 | wc -l
        echo "Black EEE "; grep 'PB\[EEE\]' $1 | wc -l
        echo "Black FFF "; grep 'PB\[FFF\]' $1 | wc -l
        echo "Black GGG "; grep 'PB\[GGG\]' $1 | wc -l
        echo "Black HHH "; grep 'PB\[HHH\]' $1 | wc -l
    ) >> tests/results/match.txt
    (
        echo "White AAA "; grep 'PW\[AAA\]' $1 | wc -l
        echo "White BBB "; grep 'PW\[BBB\]' $1 | wc -l
        echo "White CCC "; grep 'PW\[CCC\]' $1 | wc -l
        echo "White DDD "; grep 'PW\[DDD\]' $1 | wc -l
        echo "White EEE "; grep 'PW\[EEE\]' $1 | wc -l
        echo "White FFF "; grep 'PW\[FFF\]' $1 | wc -l
        echo "White GGG "; grep 'PW\[GGG\]' $1 | wc -l
        echo "White HHH "; grep 'PW\[HHH\]' $1 | wc -l
    ) >> tests/results/match.txt
}
grep -v 'Avg move time used' tests/results/match.txt > tests/results/match.txt.tmp
mv tests/results/match.txt.tmp tests/results/match.txt
sed -i -E 's/nnRandSeed[0-9,]* = .*$/nnRandSeed = ###/g' tests/results/match.txt
sed -i 's/Git revision: .*$/Git revision: ###/g' tests/results/match.txt
countSides tests/results/matchsgfs/games.sgfs
countSides tests/results/matchsgfs2/games.sgfs

# Match checks. The games differ from run to run, so only properties that must hold in every run go into
# tests/results/matchchecks/summary.txt. The logs and sgfs next to it are for inspection and are not tracked.
echo "matchchecks"
MC=tests/results/matchchecks
rm -rf $MC
mkdir -p $MC

# Games that start from a hint position, between two distinct bots.
./katago match -config tests/data/configs/matchhint.cfg -log-file $MC/hint.log -sgf-output-dir $MC/hintsgfs > $MC/hint.stdout 2>&1 \
    && echo "hint: match completed" >> $MC/summary.txt || echo "hint: match FAILED" >> $MC/summary.txt
echo "hint: games recorded $(cat $MC/hintsgfs/*.sgfs 2>/dev/null | wc -l)" >> $MC/summary.txt

# Komi bidding with policy initialization: the komi each game is played with is the logged bid komi.
./katago match -config tests/data/configs/matchkomibid.cfg -log-file $MC/komibid.log -sgf-output-dir $MC/komibidsgfs > $MC/komibid.stdout 2>&1 \
    && echo "komibid: match completed" >> $MC/summary.txt || echo "komibid: match FAILED" >> $MC/summary.txt
echo "komibid: bid lines $(grep -c 'Komi bid:' $MC/komibid.log || true)" >> $MC/summary.txt
NUMMISMATCH=0
while read -r HASH KOMI; do
    SGFKOMI=$(grep -h "gameHash=$HASH" $MC/komibidsgfs/*.sgfs | grep -o 'KM\[[^]]*\]' | head -1 | sed 's/KM\[\(.*\)\]/\1/')
    if ! awk -v a="$SGFKOMI" -v b="$KOMI" 'BEGIN { exit !(a != "" && a+0 == b+0) }'; then
        NUMMISMATCH=$((NUMMISMATCH+1))
    fi
done < <(grep 'Komi bid:' $MC/komibid.log | sed -E 's/.*, komi ([^,]*),.*gameHash ([0-9A-F]*).*/\2 \1/')
echo "komibid: games whose sgf komi differs from the logged bid komi: $NUMMISMATCH" >> $MC/summary.txt

# Dynamic self-komi without resignation: the komi that each bot searches with changes during the games.
./katago match -config tests/data/configs/matchdynkomi.cfg -log-file $MC/dynkomi.log -sgf-output-dir $MC/dynkomisgfs > $MC/dynkomi.stdout 2>&1 \
    && echo "dynkomi: match completed" >> $MC/summary.txt || echo "dynkomi: match FAILED" >> $MC/summary.txt
NUMSEARCHKOMIS=$(grep -o '^Rules: .*komi[-0-9.]*' $MC/dynkomi.log | sed 's/.*komi//' | sort -u | wc -l)
if [ "$NUMSEARCHKOMIS" -gt 1 ]; then
    echo "dynkomi: search komi varies" >> $MC/summary.txt
else
    echo "dynkomi: search komi never varies" >> $MC/summary.txt
fi

# Komi bidding in handicap games that are never made fair: as with komiAuto, the bids are made on the empty board,
# so the komi stays near an even-game komi and black keeps the handicap advantage. Bids on the 3-stone handicap
# position would give a komi of 20 or more.
./katago match -config tests/data/configs/matchkomibidhandicap.cfg -log-file $MC/komibidhandicap.log -sgf-output-dir $MC/komibidhandicapsgfs > $MC/komibidhandicap.stdout 2>&1 \
    && echo "komibidhandicap: match completed" >> $MC/summary.txt || echo "komibidhandicap: match FAILED" >> $MC/summary.txt
echo "komibidhandicap: handicap games $(cat $MC/komibidhandicapsgfs/*.sgfs 2>/dev/null | grep -c 'HA\[[1-9]')" >> $MC/summary.txt
echo "komibidhandicap: games with komi above 15 $(cat $MC/komibidhandicapsgfs/*.sgfs 2>/dev/null | grep -o 'KM\[[^]]*\]' | sed 's/KM\[\(.*\)\]/\1/' | awk '$1 > 15' | wc -l)" >> $MC/summary.txt

rm -f tests/results/sampletest-vf/*.log
rm -f tests/results/sampletest-vf/*.txt
./katago samplesgfs \
         -sgfdir tests/data/sampletest/ \
         -outdir tests/results/sampletest-vf/ \
         -sample-prob 1 \
         -min-turn-number-board-area-prop 0.15 \
         -force-sample-weight 10.0 \
         -value-fluctuation-model tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
         -value-fluctuation-turn-scale 4.0 \
         -hash-comments \
         -training-weight 0.46 \
         -min-weight 0.01 \
         -turn-weight-lambda 0 \
         -for-testing

rm -f tests/results/sampletest-basic/*.log
rm -f tests/results/sampletest-basic/*.txt
./katago samplesgfs \
         -sgfdir tests/data/sampletest/ \
         -outdir tests/results/sampletest-basic/ \
         -sample-prob 1 \
         -min-turn-number-board-area-prop 0.15 \
         -force-sample-weight 10.0 \
         -hash-comments \
         -training-weight 0.36 \
         -min-weight 0.01 \
         -turn-weight-lambda 0.01 \
         -for-testing

rm -f tests/results/sampletest2-basic/*.log
rm -f tests/results/sampletest2-basic/*.txt
./katago samplesgfs \
         -sgfdir tests/data/sampletest2/ \
         -outdir tests/results/sampletest2-basic/ \
         -sample-prob 1 \
         -force-sample-weight 10.0 \
         -hash-comments \
         -training-weight 0.36 \
         -min-weight 0.01 \
         -turn-weight-lambda 0.01 \
         -flip-if-pass \
         -for-testing

rm -f tests/results/sampletest-hint/*.log
rm -f tests/results/sampletest-hint/*.txt
./katago dataminesgfs \
         -config configs/gtp_example.cfg \
         -override-config "logTimeStamp=false, maxVisits=50, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, koRules=SIMPLE, scoringRules=AREA, taxRules=NONE, hasButtons=false, multiStoneSuicideLegals=false, bSizes=9, bSizeRelProbs=1, komiAuto=true" \
         -sgfdir tests/data/sampletest/ \
         -outdir tests/results/sampletest-hint/ \
         -threads 1 \
         -tree-mode \
         -min-hint-weight 0.25 \
         -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
         -auto-komi \
         -for-testing

rm -f tests/results/sampletest2-hint/*.log
rm -f tests/results/sampletest2-hint/*.txt
./katago dataminesgfs \
         -config configs/gtp_example.cfg \
         -override-config "logTimeStamp=false, maxVisits=50, numSearchThreads=1, nnRandomize=false, rootSymmetryPruning=false, nnRandSeed=forTesting, searchRandSeed=forTesting, forDeterministicTesting=true, cudaUseFP16 = false, trtUseFP16 = false, openclUseFP16 = false, cudaUseNHWC = false, koRules=SIMPLE, scoringRules=AREA, taxRules=NONE, hasButtons=false, multiStoneSuicideLegals=false, bSizes=9, bSizeRelProbs=1, komiAuto=true" \
         -sgfdir tests/data/sampletest2/ \
         -outdir tests/results/sampletest2-hint/ \
         -threads 1 \
         -tree-mode \
         -min-hint-weight 0.25 \
         -model tests/models/g170-b6c96-s175395328-d26788732.bin.gz \
         -auto-komi \
         -flip-if-pass \
         -for-testing

echo "Done"




