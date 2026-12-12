#!/bin/bash -eux
# Without pipefail, the `| tee` on every test entry would mask testgpuerror's exit code and
# every entry would appear to pass.
set -o pipefail

# Optional first argument: extra config overrides appended (comma-separated) to the
# -override-config of every test entry below. E.g. ./rungpuerrortest.sh "useFP16=true, useNHWC=true"
EXTRA_OVERRIDE=""
if [ -n "${1:-}" ]; then
    EXTRA_OVERRIDE=", $1"
fi

# On NVIDIA Ampere and newer GPUs, the fp32 evaluator of the CUDA and TensorRT backends and of ONNX's
# CUDA and TensorRT providers uses TF32 by default, so its errors vs the reference files are far larger than real FP32
# (but within the limits). Run with NVIDIA_TF32_OVERRIDE=0 in the environment to check real FP32.

# Katago binary to test, overridable so that alternate builds can be run through the same suite.
KATAGO_BIN="${KATAGO_BIN:-./katago}"

# OpenCL's FP16 tensor-core kernels accumulate the 3x3 convolutions in FP16, which puts the old g170e
# net at or slightly over the FP16 limits (up to 1.15x of the policy KL limit on an RTX A5000 and 1.0025x
# on an RTX PRO 5000, with its other entries at 0.6-0.9x). The g170e entries get modestly widened FP16
# limits on OpenCL builds only.
OPENCL_G170E_FP16_TOLERANCE=""
case "$("$KATAGO_BIN" version)" in
    *"Using OpenCL backend"*) OPENCL_G170E_FP16_TOLERANCE="-fp16-tolerance-factor 1.5" ;;
esac

REFERENCEDIR="tests/results/gpu_error_reference_files"
RESULTSDIR="tests/results/gpu_error_results"

mkdir -p "$REFERENCEDIR"
mkdir -p "$RESULTSDIR"
mkdir -p models/

wget --no-clobber -P models/ https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s5832081920-d3223508649.bin.gz
wget --no-clobber -P models/ https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz
wget --no-clobber -P models/ https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b28c512nbt-s8326494464-d4628051565.bin.gz
wget --no-clobber -P models/ https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz
wget --no-clobber -P models/ https://media.katagotraining.org/uploaded/networks/models_extra/b5c192nbt-v16test.bin.gz
wget --no-clobber -P models/ https://github.com/lightvector/KataGo/releases/download/v1.17.1/b10c384h6nbttflrs.bin.gz
wget --no-clobber -P models/ https://github.com/lightvector/KataGo/releases/download/v1.17.1/b11c768h12nbt3tflrs-fson-silu.bin.gz
wget --no-clobber -P models/ https://media.katagotraining.org/uploaded/networks/models_extra/b15c512h8nbttflrs-fson-silu.bin.gz

# runtest <name> <testgpuerror args...>
# Runs one entry against reference file $REFERENCEDIR/<name>, teeing output to
# $RESULTSDIR/<name>. A failing entry is recorded and the sweep continues, so the summary at
# the end shows whether one entry or many regressed, and the script exits nonzero if any failed.
FAILURES=()
runtest() {
    local name="$1"
    shift
    if ! "$KATAGO_BIN" testgpuerror "$@" -reference-file "$REFERENCEDIR/$name" | tee "$RESULTSDIR/$name"; then
        FAILURES+=("$name")
    fi
}

# runtestref <name> <reference-name> <testgpuerror args...>
# Like runtest, but checks against the reference file of a different entry, for variations
# whose reference outputs are the same as that entry's (e.g. numNNServerThreadsPerModel, which
# does not change what any single evaluation should compute). The entry must use the same
# model, -boardsize, -quick flag, and any overrides that affect evaluation outputs.
runtestref() {
    local name="$1"
    local refname="$2"
    shift 2
    if ! "$KATAGO_BIN" testgpuerror "$@" -reference-file "$REFERENCEDIR/$refname" | tee "$RESULTSDIR/$name"; then
        FAILURES+=("$name")
    fi
}

MODEL1=tests/models/run4-s67105280-d24430742-b6c96.txt.gz  # version 3
MODEL2=tests/models/grun50-b6c96-s156348160-d118286860.txt.gz  # version 4
MODEL3=tests/models/g103-b6c96-s103408384-d26419149.txt.gz  # version 5
MODEL4=tests/models/g170e-b10c128-s1141046784-d204142634.bin.gz  # version 8
MODEL5=models/kata1-b18c384nbt-s5832081920-d3223508649.bin.gz  # version 11
MODEL6=models/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz  # version 14
MODEL7=models/kata1-b28c512nbt-s8326494464-d4628051565.bin.gz  # version 15
MODEL8=models/b18c384nbt-humanv0.bin.gz # human SL model
MODEL9=models/b5c192nbt-v16test.bin.gz  # version 16 model very slightly trained
MODEL10=tests/models/b7c96h3tfrs-test5-cnorm.bin.gz  # small transformer, rope, rmsnorm tip
MODEL11=tests/models/b4c256h4nbttflrs-fson-silu-rsnh.bin.gz # small nbt transformer, learnable rope, spatial rmsnorm tip
MODEL12=tests/models/b7c96h6kv3qk32v16tflrs-fson-bnh.bin.gz # small gqa transformer, relu, learnable rope, batchnorm tip

MODELBASE1=$(basename "$MODEL1")
MODELBASE2=$(basename "$MODEL2")
MODELBASE3=$(basename "$MODEL3")
MODELBASE4=$(basename "$MODEL4")
MODELBASE5=$(basename "$MODEL5")
MODELBASE6=$(basename "$MODEL6")
MODELBASE7=$(basename "$MODEL7")
MODELBASE8=$(basename "$MODEL8")
MODELBASE9=$(basename "$MODEL9")
MODELBASE10=$(basename "$MODEL10")
MODELBASE11=$(basename "$MODEL11")
MODELBASE12=$(basename "$MODEL12")

runtest "$MODELBASE1"_size9.txt -model "$MODEL1" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"
runtest "$MODELBASE1"_size19.txt -model "$MODEL1" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=16${EXTRA_OVERRIDE}"

runtest "$MODELBASE2"_size13.txt -model "$MODEL2" -config configs/gtp_example.cfg -boardsize 13 \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"
runtest "$MODELBASE2"_size19.txt -model "$MODEL2" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True, nnMaxBatchSize=19${EXTRA_OVERRIDE}"

runtest "$MODELBASE3"_size9.txt -model "$MODEL3" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=32${EXTRA_OVERRIDE}"
runtest "$MODELBASE3"_size19.txt -model "$MODEL3" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=2${EXTRA_OVERRIDE}"

runtest "$MODELBASE4"_size9.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize 9  $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=True, nnMaxBatchSize=3${EXTRA_OVERRIDE}"
runtest "$MODELBASE4"_size13.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize 13  $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=27${EXTRA_OVERRIDE}"
runtest "$MODELBASE4"_size19.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize 19  $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"
runtest "$MODELBASE4"_size10x14.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize 10x14  $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=True, nnMaxBatchSize=13${EXTRA_OVERRIDE}"
runtest "$MODELBASE4"_sizerect.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize rectangle  $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"

runtest "$MODELBASE4"_size13_rectbuffer.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize 13 $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=18,maxBoardYSizeForNNBuffer=19${EXTRA_OVERRIDE}"

runtest "$MODELBASE5"_sizerect.txt -model "$MODEL5" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"
runtest "$MODELBASE5"_size19.txt -model "$MODEL5" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True, nnMaxBatchSize=16${EXTRA_OVERRIDE}"

runtest "$MODELBASE6"_size9.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"
runtest "$MODELBASE6"_size13.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize 13 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=28${EXTRA_OVERRIDE}"
runtest "$MODELBASE6"_size19.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=8${EXTRA_OVERRIDE}"
runtest "$MODELBASE6"_size10x14.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize 10x14 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=15${EXTRA_OVERRIDE}"
runtest "$MODELBASE6"_sizerect.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"

runtest "$MODELBASE7"_size9.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=4${EXTRA_OVERRIDE}"
runtest "$MODELBASE7"_size13.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize 13 \
         -override-config "requireMaxBoardSize=True, nnMaxBatchSize=29${EXTRA_OVERRIDE}"
runtest "$MODELBASE7"_size19.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"
runtest "$MODELBASE7"_size10x14.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize 10x14 \
         -override-config "requireMaxBoardSize=True, nnMaxBatchSize=5${EXTRA_OVERRIDE}"
runtest "$MODELBASE7"_sizerect.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"

runtest "$MODELBASE7"_size9_rectbuffer.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11, nnMaxBatchSize=9${EXTRA_OVERRIDE}"

runtest "$MODELBASE8"_sizerect.txt -model "$MODEL8" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=11${EXTRA_OVERRIDE}"
runtest "$MODELBASE8"_size19.txt -model "$MODEL8" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"


runtest "$MODELBASE7"_sizerect_weirdsettings.txt -model "$MODEL7" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False,policyOptimism=0.65,playoutDoublingAdvantage=0.3,nnPolicyTemperature=1.1${EXTRA_OVERRIDE}"

runtest "$MODELBASE9"_sizerect.txt -model "$MODEL9" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=11${EXTRA_OVERRIDE}"
runtest "$MODELBASE9"_size19.txt -model "$MODEL9" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"

runtest "$MODELBASE10"_sizerect.txt -model "$MODEL10" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=11${EXTRA_OVERRIDE}"
runtest "$MODELBASE10"_size19.txt -model "$MODEL10" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"

runtest "$MODELBASE11"_sizerect.txt -model "$MODEL11" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=11${EXTRA_OVERRIDE}"
runtest "$MODELBASE11"_size19.txt -model "$MODEL11" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"

runtest "$MODELBASE12"_sizerect.txt -model "$MODEL12" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=12${EXTRA_OVERRIDE}"
runtest "$MODELBASE12"_size19.txt -model "$MODEL12" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"

runtest "$MODELBASE11"_size9_rectbuffer.txt -model "$MODEL11" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=15,policyOptimism=0.70${EXTRA_OVERRIDE}"

# Small boards in a 19x19 neural net buffer, as in GTP or analysis with a smaller board. The size9 and
# size13 entries above use a buffer of the board's own size, so these cover the masking of the large
# off-board region, and with OpenCL FP16 tensor cores the padding of each spatial plane.
runtest "$MODELBASE4"_size9_buf19.txt -model "$MODEL4" -config configs/gtp_example.cfg -boardsize 9 $OPENCL_G170E_FP16_TOLERANCE \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=19,maxBoardYSizeForNNBuffer=19,nnMaxBatchSize=9${EXTRA_OVERRIDE}"
runtest "$MODELBASE6"_size9_buf19.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=19,maxBoardYSizeForNNBuffer=19,nnMaxBatchSize=16${EXTRA_OVERRIDE}"
runtest "$MODELBASE11"_size13_buf19.txt -model "$MODEL11" -config configs/gtp_example.cfg -boardsize 13 \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=19,maxBoardYSizeForNNBuffer=19,nnMaxBatchSize=7${EXTRA_OVERRIDE}"
runtest "$MODELBASE12"_size9_buf19.txt -model "$MODEL12" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=19,maxBoardYSizeForNNBuffer=19,nnMaxBatchSize=12${EXTRA_OVERRIDE}"

# Larger transformer models, downloaded by the wget lines above. Like all
# reference files, the references are machine-local (tests/results/gpu_error_reference_files/
# is not in git): generate them by running these same commands with an Eigen-backend build of
# katago (e.g. KATAGO_BIN=path/to/eigen-build/katago), which writes the reference file
# instead of checking against it. The _quick suffix marks the -quick position subsample
# (large models are slow on CPU) - the flag must match between reference generation and
# checking.

MODEL13=models/b10c384h6nbttflrs.bin.gz  # v17 transformer, 6 heads, learnable rope, rmsnorm trunk tip
MODEL14=models/b15c512h8nbttflrs-fson-silu.bin.gz  # v17 transformer, 8 heads, learnable rope, silu
MODEL15=models/b11c768h12nbt3tflrs-fson-silu.bin.gz  # v17 transformer, 12 heads, learnable rope, silu, largest
MODELBASE13=$(basename "$MODEL13")
MODELBASE14=$(basename "$MODEL14")
MODELBASE15=$(basename "$MODEL15")

runtest "$MODELBASE13"_size19_quick.txt -model "$MODEL13" -config configs/gtp_example.cfg -boardsize 19 -quick \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"
runtest "$MODELBASE13"_sizerect_quick.txt -model "$MODEL13" -config configs/gtp_example.cfg -boardsize rectangle -quick \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"
runtest "$MODELBASE13"_size9_rectbuffer_quick.txt -model "$MODEL13" -config configs/gtp_example.cfg -boardsize 9 -quick \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=9${EXTRA_OVERRIDE}"
runtest "$MODELBASE13"_size10x14_quick.txt -model "$MODEL13" -config configs/gtp_example.cfg -boardsize 10x14 -quick \
         -override-config "requireMaxBoardSize=True${EXTRA_OVERRIDE}"
runtest "$MODELBASE13"_size9_buf19_quick.txt -model "$MODEL13" -config configs/gtp_example.cfg -boardsize 9 -quick \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=19,maxBoardYSizeForNNBuffer=19,nnMaxBatchSize=8${EXTRA_OVERRIDE}"

runtest "$MODELBASE14"_size19_quick.txt -model "$MODEL14" -config configs/gtp_example.cfg -boardsize 19 -quick \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"

runtest "$MODELBASE15"_size19_quick.txt -model "$MODEL15" -config configs/gtp_example.cfg -boardsize 19 -quick \
         -override-config "requireMaxBoardSize=False${EXTRA_OVERRIDE}"

# Two NN server threads on the same GPU, checked against the reference files of the matching
# single-threaded entries above. These cover two compute handles executing concurrently on one
# device, which real configs enable via numNNServerThreadsPerModel and which the benchmark now
# recommends when it measures faster. Each entry's overrides match its reference entry exactly,
# apart from the added thread count.
runtestref "$MODELBASE6"_sizerect_2thr.txt "$MODELBASE6"_sizerect.txt -model "$MODEL6" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False,numNNServerThreadsPerModel=2${EXTRA_OVERRIDE}"
runtestref "$MODELBASE11"_size19_2thr.txt "$MODELBASE11"_size19.txt -model "$MODEL11" -config configs/gtp_example.cfg -boardsize 19 \
         -override-config "requireMaxBoardSize=True,numNNServerThreadsPerModel=2${EXTRA_OVERRIDE}"
runtestref "$MODELBASE12"_sizerect_2thr.txt "$MODELBASE12"_sizerect.txt -model "$MODEL12" -config configs/gtp_example.cfg -boardsize rectangle \
         -override-config "requireMaxBoardSize=False, nnMaxBatchSize=12,numNNServerThreadsPerModel=2${EXTRA_OVERRIDE}"
runtestref "$MODELBASE11"_size9_rectbuffer_2thr.txt "$MODELBASE11"_size9_rectbuffer.txt -model "$MODEL11" -config configs/gtp_example.cfg -boardsize 9 \
         -override-config "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=15,policyOptimism=0.70,numNNServerThreadsPerModel=2${EXTRA_OVERRIDE}"
runtestref "$MODELBASE13"_size19_quick_2thr.txt "$MODELBASE13"_size19_quick.txt -model "$MODEL13" -config configs/gtp_example.cfg -boardsize 19 -quick \
         -override-config "requireMaxBoardSize=False,numNNServerThreadsPerModel=2${EXTRA_OVERRIDE}"

set +x
if [ "${#FAILURES[@]}" -ne 0 ]; then
    echo "FAILED entries:"
    printf '  %s\n' "${FAILURES[@]}"
    exit 1
fi
echo "All gpu error test entries passed"
