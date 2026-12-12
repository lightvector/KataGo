#!/bin/bash -eu
# Checks neural net outputs on a small curated set of positions against committed reference outputs from the
# Eigen (CPU) backend, using the small models in tests/models. Run from the cpp directory:
#
#   ./runnnreferencetest.sh [TOLERANCE_FACTOR] [EXTRA_OVERRIDES]
#       Check the build against the reference outputs. TOLERANCE_FACTOR multiplies the allowed fp32 errors of
#       testgpuerror. It defaults to a tight 0.02 for Eigen builds, which should match their own earlier outputs
#       up to float rounding differences. For other backends it defaults to 2: testgpuerror's 99th percentile
#       limits assume thousands of positions, and over this small set, which is mostly extreme positions, the 99th
#       percentile is close to the worst position. EXTRA_OVERRIDES are config overrides appended to every entry,
#       e.g. "useFP16=false". On NVIDIA Ampere and newer GPUs, FP32 in the CUDA and TensorRT backends and ONNX's
#       CUDA and TensorRT providers uses TF32 by default. Set NVIDIA_TF32_OVERRIDE=0 in the environment to check real FP32.
#
#   ./runnnreferencetest.sh regenerate
#       Eigen builds only. Rewrite the reference outputs, e.g. after adding positions or models, or after an
#       intended change to neural net outputs. Regenerate with a build that is known to be correct.
#
# The positions are in tests/data/nnreference/positions.txt, one start position json per line with rules
# including komi. Each model is run at several neural net sizes, and each run uses the positions whose boards fit.
set -o pipefail

KATAGO_BIN="${KATAGO_BIN:-./katago}"
DATADIR="tests/data/nnreference"
POSITIONS="$DATADIR/positions.txt"
RESULTSDIR="tmp/nnreference_results"
mkdir -p "$RESULTSDIR"

IS_EIGEN=0
if "$KATAGO_BIN" version | grep -q "Eigen"; then
    IS_EIGEN=1
fi

MODE=check
if [ "${1:-}" = "regenerate" ]; then
    MODE=regenerate
    if [ "$IS_EIGEN" -ne 1 ]; then
        echo "Reference outputs can only be regenerated with an Eigen build"
        exit 1
    fi
    TOLERANCE_FACTOR=1
    EXTRA_OVERRIDE=""
else
    if [ "$IS_EIGEN" -eq 1 ]; then
        TOLERANCE_FACTOR="${1:-0.02}"
    else
        TOLERANCE_FACTOR="${1:-2}"
    fi
    EXTRA_OVERRIDE=""
    if [ -n "${2:-}" ]; then
        EXTRA_OVERRIDE=", $2"
    fi
fi

# Pin the settings that testgpuerror reads from the config and that affect outputs, so that edits to the example
# config do not invalidate the reference outputs. Nonzero policy optimism covers each backend's policy blending.
OVERRIDE="nnMaxBatchSize=8, policyOptimism=0.25, playoutDoublingAdvantage=0.0, rootPolicyTemperature=1.0"

MODELS=(
    tests/models/g170-b6c96-s175395328-d26788732.bin.gz  # version 8 convnet, relu, 5x5 initial conv
    tests/models/b1c6nbt.bin.gz  # version 11 nested bottleneck convnet, mish, only 6 channels
    tests/models/b7c96h3tfrs-test5-cnorm.bin.gz  # small transformer, fixed rope, rmsnorm tip
    tests/models/b4c256h4nbttflrs-fson-silu-rsnh.bin.gz  # small nbt transformer, learnable rope, spatial rmsnorm tip
    tests/models/b7c96h6kv3qk32v16tflrs-fson-bnh.bin.gz  # small gqa transformer, relu, learnable rope, batchnorm tip
)
NNSIZES=(19 13 9 10x14)

FAILURES=()
for MODEL in "${MODELS[@]}"; do
    MODELBASE=$(basename "$MODEL" .bin.gz)
    for NNSIZE in "${NNSIZES[@]}"; do
        NAME="${MODELBASE}_nn${NNSIZE}"
        REF="$DATADIR/$NAME.txt.gz"
        if [ "$MODE" = regenerate ]; then
            echo "Regenerating $REF"
            if ! "$KATAGO_BIN" testgpuerror -model "$MODEL" -config configs/gtp_example.cfg -boardsize "$NNSIZE" \
                 -positions-file "$POSITIONS" -reference-file "$RESULTSDIR/$NAME.txt" \
                 -override-config "$OVERRIDE" > "$RESULTSDIR/$NAME.log" 2>&1; then
                FAILURES+=("$NAME")
                continue
            fi
            gzip -n -9 -c "$RESULTSDIR/$NAME.txt" > "$REF"
        else
            echo "Checking $NAME"
            if ! "$KATAGO_BIN" testgpuerror -model "$MODEL" -config configs/gtp_example.cfg -boardsize "$NNSIZE" \
                 -positions-file "$POSITIONS" -reference-file "$REF" -load-reference \
                 -fp32-tolerance-factor "$TOLERANCE_FACTOR" \
                 -override-config "${OVERRIDE}${EXTRA_OVERRIDE}" > "$RESULTSDIR/$NAME.log" 2>&1; then
                FAILURES+=("$NAME")
            fi
            grep "closest margin" "$RESULTSDIR/$NAME.log" | sed 's/^: */    /' || true
        fi
    done
done

if [ "${#FAILURES[@]}" -ne 0 ]; then
    echo "FAILED entries (logs in $RESULTSDIR):"
    printf '  %s\n' "${FAILURES[@]}"
    exit 1
fi
if [ "$MODE" = regenerate ]; then
    echo "Regenerated all reference outputs"
else
    echo "All entries passed with tolerance factor $TOLERANCE_FACTOR"
fi
