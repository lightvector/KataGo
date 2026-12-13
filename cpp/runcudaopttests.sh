#!/bin/bash -eu
# Exercises the CUDA backend's optimization control knobs and code-path combinations.
#
# Each positive case runs testgpuerror on a model/board-dataset combination with a specific set
# of config overrides, checked against the machine-local Eigen-generated reference file (see
# rungpuerrortest.sh for how those are generated). A case passes only if testgpuerror passes its
# numerical error thresholds AND the backend's one-time path-selection log lines confirm that the
# expected code paths were engaged (and that disabled ones were not) - guarding against a knob
# silently failing to switch paths. Negative cases assert that invalid option combinations fail
# at startup with a clear error instead of running with a wrong configuration. A few cases run a
# short benchmarknn instead, for startup and threading scenarios that testgpuerror does not reach.
#
# Each testgpuerror run internally covers both the configured (usually FP16) evaluator and an
# FP32 evaluator with the same knobs, and both unbatched and randomly-batched evaluation, so
# every case also exercises the FP32 variants of the selected paths and batch-size variation.
#
# Environment/arguments:
#   KATAGO_BIN       binary to test (default ./katago), must be a CUDA-backend build
#   EXPECT_FUSED_FFN set to 0 for a build without the CUTLASS fused FFN kernel
#                    (-DNO_CUTLASS_FUSED_FFN=1, or a toolchain that cannot build it),
#                    or a pre-sm_80 GPU where the kernel never engages in Auto mode:
#                    the fused FFN markers become forbidden instead of expected
#                    The INT8 path (cudaUseInt8) has the same requirements, so this also
#                    switches its cases to the expected-failure case.
#   INT8_TOLERANCE   fp16 tolerance factor for the cudaUseInt8 cases on trained nets, which add
#                    INT8 quantization error to the FP16 error (default 6, which left at least
#                    1.5x headroom on every such case on an L4 and an A100)
#   INT8_SMALLNET_TOLERANCE  the same for the cudaUseInt8 cases on the small rsnh test net, whose
#                    INT8 error is about 12x its FP16 error at 19x19 (default 12)
#   EXPECT_SDPA      set to 0 for a build without the cudnn graph SDPA path
#                    (-DNO_CUDNN_SDPA=1, or cuDNN older than 8.9.3):
#                    the SDPA markers become forbidden instead of expected
#   $1               optional grep pattern, only cases whose name matches are run
#
# Full per-case output goes to tests/results/cuda_opt_tests/<case>.txt.

# Expectation markers are matched by word-splitting on '@' and '|', so disable pathname
# expansion in case a marker ever contains a glob character. No globs are used below.
set -f

KATAGO_BIN="${KATAGO_BIN:-./katago}"
ONLY_PATTERN="${1:-}"
EXPECT_FUSED_FFN="${EXPECT_FUSED_FFN:-1}"
EXPECT_SDPA="${EXPECT_SDPA:-1}"
INT8_TOLERANCE="${INT8_TOLERANCE:-6}"
INT8_SMALLNET_TOLERANCE="${INT8_SMALLNET_TOLERANCE:-12}"

REFERENCEDIR="tests/results/gpu_error_reference_files"
RESULTSDIR="${CUDA_OPT_RESULTS_DIR:-tests/results/cuda_opt_tests}"
CONFIG=configs/gtp_example.cfg
mkdir -p "$RESULTSDIR"

# Models. The larger ones are fetched by rungpuerrortest.sh's wget lines. Run that at least
# once first (or fetch manually) if models/ is missing them.
TMODEL=models/b10c384h6nbttflrs.bin.gz                     # transformer, 6 heads, head dim 32
TGQA=tests/models/b7c96h6kv3qk32v16tflrs-fson-bnh.bin.gz   # GQA transformer, qk head dim 32, v head dim 16
TRSNH=tests/models/b4c256h4nbttflrs-fson-silu-rsnh.bin.gz  # small transformer, spatial rmsnorm trunk tip
CMODEL=models/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz  # nbt convnet
# Transformer with inner width 384 and FFN width 1152, the shapes of the specialized INT8 kernels.
# Its only reference file is for 19x19 with requireMaxBoardSize=False, which serves both the
# masked and (as for the other models) the mask-free path.
T768=models/b11c768h12nbt3tflrs-fson-silu.bin.gz
# Transformer with other widths that are multiples of 128, for the generic INT8 kernels on a trained net.
T512=models/b15c512h8nbttflrs-fson-silu.bin.gz

TMODELBASE=$(basename "$TMODEL")
TGQABASE=$(basename "$TGQA")
TRSNHBASE=$(basename "$TRSNH")
CMODELBASE=$(basename "$CMODEL")
T768BASE=$(basename "$T768")
T512BASE=$(basename "$T512")

# One-time path-selection log lines emitted by the CUDA backend. Multiple markers in a single
# expectation string are separated by '@'; within one marker, '|' separates alternatives of
# which any one suffices.
MMA_USED="using tensor-core mma flash attention kernel"
MMA_REJECTED="mma flash attention kernel rejected this launch"
# Suffix on the MMA_USED line when cudaMmaAttentionFP16Accum=false. run_case forbids it in every
# other case. This checks that only that config key can turn on FP32 accumulation.
MMA_FP32_ACCUM="mma flash attention kernel with FP32 accumulation"
SDPA_USED="using cudnn graph SDPA attention"
# Older cuDNN (e.g. 8.9.x) rejects some attention shapes that newer cuDNN accepts, in which case
# the backend logs this graceful per-handle disable and uses the custom kernel instead. Cases
# that route attention to SDPA accept either outcome.
SDPA_DISABLED="disabling cudnn SDPA and falling back to custom attention kernel"
SDPA_ANY="$SDPA_USED|$SDPA_DISABLED"
SDPA_KNOB_OFF="cudaDisableGraphSDPA is set"
FFN_USED="using CUTLASS fused FFN kernel"
FFN_REJECTED="does not support this FFN shape"
QKV_COMBINED="using combined QKV projection"
# Masked-path-only: with requireMaxBoardSize (no mask) the residual add folds into the
# projection GEMM instead, so there is no deferral to log on the exact-size path.
FUSED_RESNORM="using fused residual add and pre-norm"
# Fires once per handle, from the first 1x1 conv that takes the GEMM instead of a cuDNN conv.
MATMUL_1X1="running 1x1 NHWC convolutions as a GEMM"
# Logged once per handle at handle creation when the handle will use CUDA graphs. Graphs are
# captured later, during queries, and only failed captures are logged then. run_case checks for
# this line in every case. It must appear in FP16 runs unless cudaUseCudaGraphs=false or, with the
# default setting, the GPU has compute capability 8.6, where graphs are off by default and
# GRAPHS_OFF_CC86 must appear instead. It must not appear in any other run. A failed capture must
# not appear in any run.
GRAPHS_USED="using CUDA graphs for forward passes"
GRAPHS_FAILED="CUDA graph capture failed"
GRAPHS_OFF_CC86="not using CUDA graphs, off by default"
GPU_IS_CC86="compute capability major 8 minor 6"
# cudaUseInt8. run_case forbids the two INT8 path lines in every case without cudaUseInt8=true.
INT8_QKV="using INT8 for attention QKV projections"
INT8_FFN="using INT8 for transformer FFN projections"
INT8_REJECTED="INT8 does not support this"

NUM_PASS=0
NUM_FAIL=0
SUMMARY=""

matches_filter() {
  [ -z "$ONLY_PATTERN" ] || echo "$1" | grep -q -- "$ONLY_PATTERN"
}

record_result() {
  local name="$1"
  local ok="$2"
  local note="$3"
  if [ "$ok" -eq 1 ]; then
    NUM_PASS=$((NUM_PASS+1))
    SUMMARY="${SUMMARY}PASS  $name  $note"$'\n'
    echo "PASS: $name"
  else
    NUM_FAIL=$((NUM_FAIL+1))
    SUMMARY="${SUMMARY}FAIL  $name  $note"$'\n'
    echo "FAIL: $name"
  fi
}

# Echoes $1 (an '@'-separated list) with any entries containing one of $2.. removed.
filter_out() {
  local list="$1"
  shift
  local out="" item pat drop
  local oldifs="$IFS"
  IFS='@'
  for item in $list; do
    [ -z "$item" ] && continue
    drop=0
    for pat in "$@"; do
      case "$item" in
        *"$pat"*) drop=1 ;;
      esac
    done
    [ "$drop" -eq 0 ] && out="$out@$item"
  done
  IFS="$oldifs"
  echo "$out"
}

# run_case <name> <model> <boardsize> <quick|full> <reference-file-name> <overrides> <expects> <forbids> [<fp16 tolerance factor>]
# expects/forbids: '@'-separated lists of literal substrings that must / must not appear in the output.
run_case() {
  local name="$1" model="$2" boardsize="$3" quick="$4" reffile="$5" overrides="$6" expects="$7" forbids="$8"
  local fp16tolerance="${9:-1}"
  matches_filter "$name" || return 0
  # Builds without CUTLASS or without cudnn SDPA can never emit those markers, so expect
  # their absence instead and let the same case list cover those build variants.
  if [ "$EXPECT_FUSED_FFN" = "0" ]; then
    expects=$(filter_out "$expects" "$FFN_USED" "$FFN_REJECTED")
    forbids="$forbids@$FFN_USED"
  fi
  if [ "$EXPECT_SDPA" = "0" ]; then
    expects=$(filter_out "$expects" "$SDPA_USED" "$SDPA_KNOB_OFF")
    forbids="$forbids@$SDPA_USED"
  fi
  forbids="$forbids@$GRAPHS_FAILED"
  case "$overrides" in
    *cudaMmaAttentionFP16Accum=false*) ;;
    *) forbids="$forbids@$MMA_FP32_ACCUM" ;;
  esac
  case "$overrides" in
    *cudaUseInt8=true*) ;;
    *) forbids="$forbids@$INT8_QKV@$INT8_FFN" ;;
  esac
  local outfile="$RESULTSDIR/$name.txt"
  local qflag=()
  if [ "$quick" = "quick" ]; then
    qflag=(-quick)
  fi
  echo "=== $name ==="
  local ok=1
  if ! "$KATAGO_BIN" testgpuerror -model "$model" -config "$CONFIG" -boardsize "$boardsize" ${qflag[@]+"${qflag[@]}"} \
      -override-config "$overrides" -fp16-tolerance-factor "$fp16tolerance" \
      -reference-file "$REFERENCEDIR/$reffile" > "$outfile" 2>&1; then
    echo "  error thresholds or run FAILED (see $outfile)"
    tail -5 "$outfile" | sed 's/^/    /'
    ok=0
  fi
  # Whether graphs are expected depends on the GPU, which the output names.
  case "$overrides" in
    *useFP16=false*|*cudaUseCudaGraphs=false*) forbids="$forbids@$GRAPHS_USED@$GRAPHS_OFF_CC86" ;;
    *cudaUseCudaGraphs=true*) expects="$expects@$GRAPHS_USED" ;;
    *)
      if grep -qF "$GPU_IS_CC86" "$outfile"; then
        expects="$expects@$GRAPHS_OFF_CC86"
        forbids="$forbids@$GRAPHS_USED"
      else
        expects="$expects@$GRAPHS_USED"
        forbids="$forbids@$GRAPHS_OFF_CC86"
      fi
      ;;
  esac
  local pat alt found
  local oldifs="$IFS"
  IFS='@'
  for pat in $expects; do
    [ -z "$pat" ] && continue
    found=0
    IFS='|'
    for alt in $pat; do
      [ -z "$alt" ] && continue
      if grep -qF "$alt" "$outfile"; then
        found=1
      fi
    done
    IFS='@'
    if [ "$found" -eq 0 ]; then
      echo "  expected log line missing: '$pat'"
      ok=0
    fi
  done
  for pat in $forbids; do
    [ -z "$pat" ] && continue
    if grep -qF "$pat" "$outfile"; then
      echo "  forbidden log line present: '$pat'"
      ok=0
    fi
  done
  IFS="$oldifs"
  local margin
  margin=$(grep "closest margin" "$outfile" | tail -1 | sed 's/^.*closest margin: */margin /' || true)
  record_result "$name" "$ok" "${margin:-"(no margin line)"}"
}

# run_benchmarknn_case <name> <model> <batch-size> <overrides> <expects> <forbids>
# Runs a short benchmarknn instead of testgpuerror, for startup and threading scenarios that
# testgpuerror does not reach. Passes if the command succeeds and the log markers match.
run_benchmarknn_case() {
  local name="$1" model="$2" batchsize="$3" overrides="$4" expects="$5" forbids="$6"
  matches_filter "$name" || return 0
  local outfile="$RESULTSDIR/$name.txt"
  echo "=== $name ==="
  local ok=1
  if ! "$KATAGO_BIN" benchmarknn -model "$model" -config "$CONFIG" -batch-size "$batchsize" -iterations 20 -warmup 5 \
      -boardsize 19 -require-exact-nnlen -override-config "$overrides" > "$outfile" 2>&1; then
    echo "  benchmarknn FAILED (see $outfile)"
    tail -5 "$outfile" | sed 's/^/    /'
    ok=0
  fi
  local pat
  local oldifs="$IFS"
  IFS='@'
  for pat in $expects; do
    [ -z "$pat" ] && continue
    if ! grep -qF "$pat" "$outfile"; then
      echo "  expected log line missing: '$pat'"
      ok=0
    fi
  done
  for pat in $forbids; do
    [ -z "$pat" ] && continue
    if grep -qF "$pat" "$outfile"; then
      echo "  forbidden log line present: '$pat'"
      ok=0
    fi
  done
  IFS="$oldifs"
  record_result "$name" "$ok" "(benchmarknn case)"
}

# run_fail_case <name> <model> <boardsize> <overrides> <expected-error-substring>
# The command must FAIL at startup and the output must contain the expected error message.
# Within errpat, '|' separates alternatives of which any one suffices (same convention as
# run_case's expectation markers).
run_fail_case() {
  local name="$1" model="$2" boardsize="$3" overrides="$4" errpat="$5"
  matches_filter "$name" || return 0
  local outfile="$RESULTSDIR/$name.txt"
  echo "=== $name (expected startup failure) ==="
  local ok=1
  if "$KATAGO_BIN" testgpuerror -model "$model" -config "$CONFIG" -boardsize "$boardsize" -quick \
      -override-config "$overrides" > "$outfile" 2>&1; then
    echo "  expected an error, but the command succeeded"
    ok=0
  else
    local alt found=0
    local oldifs="$IFS"
    IFS='|'
    for alt in $errpat; do
      [ -z "$alt" ] && continue
      if grep -qF "$alt" "$outfile"; then
        found=1
      fi
    done
    IFS="$oldifs"
    if [ "$found" -eq 0 ]; then
      echo "  failed, but without the expected message: '$errpat'"
      tail -5 "$outfile" | sed 's/^/    /'
      ok=0
    fi
  fi
  record_result "$name" "$ok" "(expected-failure case)"
}

#--------------------------------------------------------------------------------------------
# Main transformer model (mma-eligible head dim 32): default paths across board scenarios.
# rect = mixed masked non-square boards; exact19 = requireMaxBoardSize (mask-free) path;
# rectbuffer = small boards inside a non-square 16x11 buffer.

run_case t_default_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED@$MATMUL_1X1" \
  "$SDPA_USED@$MMA_REJECTED@$FFN_REJECTED"

run_case t_default_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True" \
  "$MMA_USED@$QKV_COMBINED@$FFN_USED" \
  "$SDPA_USED@$MMA_REJECTED@$FFN_REJECTED@$FUSED_RESNORM"

run_case t_default_rectbuffer "$TMODEL" 9 quick "$TMODELBASE"_size9_rectbuffer_quick.txt \
  "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=9" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED" \
  "$SDPA_USED@$MMA_REJECTED@$FFN_REJECTED"

# Exact-size path on a non-square NN buffer (RoPE and attention at nnX != nnY, no mask).
run_case t_default_exact10x14 "$TMODEL" 10x14 quick "$TMODELBASE"_size10x14_quick.txt \
  "requireMaxBoardSize=True" \
  "$MMA_USED@$QKV_COMBINED@$FFN_USED" \
  "$SDPA_USED@$MMA_REJECTED@$FFN_REJECTED@$FUSED_RESNORM"

#--------------------------------------------------------------------------------------------
# Knob variants on the masked non-square scenario (the most indexing-sensitive path).

# Disabling mma attention must reroute to cudnn graph SDPA and turn off the combined QKV layout.
run_case t_mma_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaUseMmaAttention=false" \
  "$SDPA_ANY@$FUSED_RESNORM@$FFN_USED" \
  "$MMA_USED@$QKV_COMBINED"

# Same on the mask-free exact-size path (SDPA without the [B,S,S] additive bias).
run_case t_mma_off_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True,cudaUseMmaAttention=false" \
  "$SDPA_ANY@$FFN_USED" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM"

# SDPA on the exact-size non-square buffer.
run_case t_mma_off_exact10x14 "$TMODEL" 10x14 quick "$TMODELBASE"_size10x14_quick.txt \
  "requireMaxBoardSize=True,cudaUseMmaAttention=false" \
  "$SDPA_ANY@$FFN_USED" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM"

# Disabling both mma and SDPA must fall back to the plain scalar attention kernel.
run_case t_plain_attention_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaUseMmaAttention=false,cudaDisableGraphSDPA=true" \
  "$SDPA_KNOB_OFF@$FUSED_RESNORM" \
  "$MMA_USED@$SDPA_USED@$QKV_COMBINED"

# Same on the mask-free exact-size path (the plain kernel's mask == NULL branch).
run_case t_plain_attention_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True,cudaUseMmaAttention=false,cudaDisableGraphSDPA=true" \
  "$SDPA_KNOB_OFF" \
  "$MMA_USED@$SDPA_USED@$QKV_COMBINED@$FUSED_RESNORM"

# Disabling SDPA alone changes nothing when mma handles all shapes.
run_case t_sdpa_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaDisableGraphSDPA=true" \
  "$MMA_USED@$QKV_COMBINED" \
  "$SDPA_USED"

# Unfused FFN path.
run_case t_ffn_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaUseFusedFFN=false" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM" \
  "$FFN_USED"

# mma attention consuming the packed (non-interleaved) Q/K/V layout.
run_case t_qkv_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaCombineQKV=false" \
  "$MMA_USED@$FUSED_RESNORM@$FFN_USED" \
  "$QKV_COMBINED"

# Unfused residual add + pre-norm.
run_case t_fuseresnorm_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaFuseResidualNorm=false" \
  "$MMA_USED@$QKV_COMBINED@$FFN_USED" \
  "$FUSED_RESNORM"

# FP32 instead of FP16 accumulation inside the mma attention kernel, masked and exact-size paths.
run_case t_attn_fp32_accum_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaMmaAttentionFP16Accum=false" \
  "$MMA_USED@$MMA_FP32_ACCUM@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED" \
  "$SDPA_USED"

run_case t_attn_fp32_accum_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True,cudaMmaAttentionFP16Accum=false" \
  "$MMA_USED@$MMA_FP32_ACCUM@$QKV_COMBINED@$FFN_USED" \
  "$SDPA_USED@$FUSED_RESNORM"

# CUDA graphs off: every forward pass launches its kernels directly.
run_case t_graphs_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,cudaUseCudaGraphs=false" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED" \
  "$SDPA_USED"

# Pure FP32: none of the FP16-only paths may engage.
run_case t_fp32_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,useFP16=false" \
  "$FUSED_RESNORM" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED"

# Two NN server threads on one GPU: concurrent per-handle streams, then also with the
# weight-sharing registry active.
run_case t_two_threads_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,numNNServerThreadsPerModel=2" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED" \
  "$SDPA_USED"

run_case t_share_weights_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,numNNServerThreadsPerModel=2,cudaShareModelWeights=true" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED" \
  "$SDPA_USED"

# Weight sharing in FP32, which keys the registry on a different precision and uploads the
# unconverted float weights.
run_case t_share_weights_fp32_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,numNNServerThreadsPerModel=2,cudaShareModelWeights=true,useFP16=false" \
  "$FUSED_RESNORM" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED"

#--------------------------------------------------------------------------------------------
# GQA transformer with mma-unsupported head dims (qk 32, v 16): the mma kernel must reject the
# shape at runtime and the backend must fall back (cudnn SDPA), with combined QKV never engaged.

run_case tgqa_default_rect "$TGQA" rectangle full "$TGQABASE"_sizerect.txt \
  "requireMaxBoardSize=False,nnMaxBatchSize=12" \
  "$MMA_REJECTED@$SDPA_ANY@$FUSED_RESNORM" \
  "$MMA_USED@$QKV_COMBINED"

run_case tgqa_default_exact19 "$TGQA" 19 full "$TGQABASE"_size19.txt \
  "requireMaxBoardSize=True" \
  "$MMA_REJECTED@$SDPA_ANY" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM"

# GQA shapes through the plain attention kernel.
run_case tgqa_plain_attention_rect "$TGQA" rectangle full "$TGQABASE"_sizerect.txt \
  "requireMaxBoardSize=False,nnMaxBatchSize=12,cudaUseMmaAttention=false,cudaDisableGraphSDPA=true" \
  "$SDPA_KNOB_OFF@$FUSED_RESNORM" \
  "$MMA_USED@$SDPA_USED@$QKV_COMBINED"

#--------------------------------------------------------------------------------------------
# Small transformer with spatial rmsnorm trunk tip, on the non-square-buffer scenario.

run_case trsnh_default_rectbuffer "$TRSNH" 9 full "$TRSNHBASE"_size9_rectbuffer.txt \
  "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=15,policyOptimism=0.70" \
  "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM" \
  "$SDPA_USED"

#--------------------------------------------------------------------------------------------
# Convnet: transformer-only paths must never engage. Exercise layout and precision knobs.

run_case c_default_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False" \
  "$MATMUL_1X1" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM"

run_case c_nchw_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,cudaUseNHWC=false" \
  "" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM@$MATMUL_1X1"

run_case c_fp32_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,useFP16=false" \
  "" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM@$MATMUL_1X1"

run_case c_fp32_nhwc_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,useFP16=false,cudaUseNHWC=true" \
  "" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM@$MATMUL_1X1"

# 1x1 convolutions via cuDNN instead of the default FP16 cuBLAS GEMM, and forced GEMM in FP32.
run_case c_1x1matmul_off_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,cudaUse1x1Matmul=false" \
  "" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM@$MATMUL_1X1"

# The GEMM path also requires NHWC, which FP32 does not default to, so force it.
run_case c_1x1matmul_fp32_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,useFP16=false,cudaUseNHWC=true,cudaUse1x1Matmul=true" \
  "$MATMUL_1X1" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM"

run_case c_share_weights_exact19 "$CMODEL" 19 full "$CMODELBASE"_size19.txt \
  "requireMaxBoardSize=True,numNNServerThreadsPerModel=2,cudaShareModelWeights=true" \
  "$MATMUL_1X1" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM"

# NCHW convolutions with weight sharing, which uploads the untransposed filter layout.
run_case c_nchw_share_weights_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,cudaUseNHWC=false,numNNServerThreadsPerModel=2,cudaShareModelWeights=true" \
  "" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM@$MATMUL_1X1"

run_case c_graphs_off_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,cudaUseCudaGraphs=false" \
  "$MATMUL_1X1" \
  "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM"

#--------------------------------------------------------------------------------------------
# INT8 projections (cudaUseInt8). They replace the fused FFN kernel. Each case runs with the
# looser INT8_TOLERANCE (INT8_SMALLNET_TOLERANCE on the small test net), since INT8 adds its
# quantization error to the FP16 error. testgpuerror's FP32 comparison evaluator runs with the
# same overrides, which also checks that FP32 handles ignore cudaUseInt8.

if [ "$EXPECT_FUSED_FFN" != "0" ]; then
  # Specialized kernels (widths 384 and 1152), masked and mask-free paths. On the mask-free path
  # the residual add is fused into the linear2 GEMM and the last block applies the trunk tip's norm.
  run_case t768_int8_size19 "$T768" 19 quick "$T768BASE"_size19_quick.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN@$FUSED_RESNORM" \
    "$SDPA_USED@$FFN_USED@$INT8_REJECTED" \
    "$INT8_TOLERANCE"

  run_case t768_int8_exact19 "$T768" 19 quick "$T768BASE"_size19_quick.txt \
    "requireMaxBoardSize=True,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN" \
    "$SDPA_USED@$FFN_USED@$INT8_REJECTED@$FUSED_RESNORM" \
    "$INT8_TOLERANCE"

  # Without the combined QKV layout only the FFN runs in INT8.
  run_case t768_int8_qkv_off_size19 "$T768" 19 quick "$T768BASE"_size19_quick.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true,cudaCombineQKV=false" \
    "$MMA_USED@$INT8_FFN@$FUSED_RESNORM" \
    "$QKV_COMBINED@$INT8_QKV@$FFN_USED@$INT8_REJECTED" \
    "$INT8_TOLERANCE"

  # Unfused residual add + pre-norm, and two handles sharing the INT8 weights.
  run_case t768_int8_fuseresnorm_off_size19 "$T768" 19 quick "$T768BASE"_size19_quick.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true,cudaFuseResidualNorm=false" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN" \
    "$FFN_USED@$INT8_REJECTED@$FUSED_RESNORM" \
    "$INT8_TOLERANCE"

  run_case t768_int8_share_weights_size19 "$T768" 19 quick "$T768BASE"_size19_quick.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true,numNNServerThreadsPerModel=2,cudaShareModelWeights=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN@$FUSED_RESNORM" \
    "$FFN_USED@$INT8_REJECTED" \
    "$INT8_TOLERANCE"

  # Generic kernels on a trained net, masked and mask-free paths.
  run_case t512_int8_size19 "$T512" 19 quick "$T512BASE"_size19_quick.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN@$FUSED_RESNORM" \
    "$SDPA_USED@$FFN_USED@$INT8_REJECTED" \
    "$INT8_TOLERANCE"

  run_case t512_int8_exact19 "$T512" 19 quick "$T512BASE"_size19_quick.txt \
    "requireMaxBoardSize=True,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN" \
    "$SDPA_USED@$FFN_USED@$INT8_REJECTED@$FUSED_RESNORM" \
    "$INT8_TOLERANCE"

  # Generic kernels (inner width 128, FFN width 384) on the small rsnh test net, whose INT8 error is
  # much larger relative to FP16 than on trained nets (the same on its masked and mask-free paths),
  # hence INT8_SMALLNET_TOLERANCE. Indexing or masking bugs would show errors far above it.
  # Non-square-buffer scenario first.
  run_case trsnh_int8_rectbuffer "$TRSNH" 9 full "$TRSNHBASE"_size9_rectbuffer.txt \
    "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=15,policyOptimism=0.70,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN@$FUSED_RESNORM" \
    "$SDPA_USED@$FFN_USED@$INT8_REJECTED" \
    "$INT8_SMALLNET_TOLERANCE"

  # Generic kernels on the mask-free exact-size path (fused residual add, trunk-tip norm).
  run_case trsnh_int8_exact19 "$TRSNH" 19 full "$TRSNHBASE"_size19.txt \
    "requireMaxBoardSize=True,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$INT8_QKV@$INT8_FFN" \
    "$SDPA_USED@$FFN_USED@$INT8_REJECTED@$FUSED_RESNORM" \
    "$INT8_SMALLNET_TOLERANCE"

  # Widths that are not multiples of 128 (inner width 192 here) stay in FP16.
  run_case t_int8_rejected_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true" \
    "$MMA_USED@$QKV_COMBINED@$FUSED_RESNORM@$FFN_USED@$INT8_REJECTED" \
    "$SDPA_USED@$INT8_QKV@$INT8_FFN"

  # Convnets have no transformer projections, so nothing changes.
  run_case c_int8_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
    "requireMaxBoardSize=False,cudaUseInt8=true" \
    "$MATMUL_1X1" \
    "$MMA_USED@$SDPA_USED@$FFN_USED@$QKV_COMBINED@$FUSED_RESNORM@$INT8_QKV@$INT8_FFN@$INT8_REJECTED"
fi

#--------------------------------------------------------------------------------------------
# One handle captures CUDA graphs while another handle on the same GPU is still being created.
# In benchmarknn the first server thread starts running forward passes while the second thread
# is still building its handle. With a small batch size, the first thread captures its graphs
# during that time. If handle creation synchronizes the whole device, the process aborts. The
# convnet case is the most sensitive because a convnet uploads the most weights.

run_benchmarknn_case c_graphs_two_thread_startup "$CMODEL" 2 \
  "numNNServerThreadsPerModel=2,cudaUseCudaGraphs=true" \
  "$GRAPHS_USED" \
  "$GRAPHS_FAILED"

run_benchmarknn_case t_graphs_two_thread_startup "$TMODEL" 2 \
  "numNNServerThreadsPerModel=2,cudaUseCudaGraphs=true" \
  "$GRAPHS_USED" \
  "$GRAPHS_FAILED"

# Same with INT8, whose handle creation also runs the INT8 probe.
if [ "$EXPECT_FUSED_FFN" != "0" ]; then
  run_benchmarknn_case t768_int8_graphs_two_thread_startup "$T768" 2 \
    "numNNServerThreadsPerModel=2,cudaUseInt8=true" \
    "$GRAPHS_USED@$INT8_QKV@$INT8_FFN" \
    "$GRAPHS_FAILED"
fi

#--------------------------------------------------------------------------------------------
# Invalid combinations must fail loudly at startup.

run_fail_case n_transformer_nchw "$TMODEL" rectangle \
  "requireMaxBoardSize=False,cudaUseNHWC=false" \
  "transformer models require NHWC, but cudaUseNHWC=false was set"

if [ "$EXPECT_FUSED_FFN" = "0" ]; then
  # Two flavors of unusable: no CUTLASS at build time, or CUTLASS built but this GPU/mode
  # cannot run the kernel (pre-sm_80, or FP32 as forced here).
  run_fail_case n_fusedffn_fp32 "$TMODEL" rectangle \
    "requireMaxBoardSize=False,useFP16=false,cudaUseFusedFFN=true" \
    "cudaUseFusedFFN=true but this build was compiled without CUTLASS|cudaUseFusedFFN=true but the fused FFN kernel is not usable here"
else
  run_fail_case n_fusedffn_fp32 "$TMODEL" rectangle \
    "requireMaxBoardSize=False,useFP16=false,cudaUseFusedFFN=true" \
    "cudaUseFusedFFN=true but the fused FFN kernel is not usable here"
fi

if [ "$EXPECT_FUSED_FFN" = "0" ]; then
  run_fail_case n_int8_unusable "$TMODEL" rectangle \
    "requireMaxBoardSize=False,cudaUseInt8=true" \
    "cudaUseInt8=true but this build was compiled without CUTLASS|cudaUseInt8=true but the INT8 kernels are not usable here"
fi

#--------------------------------------------------------------------------------------------

echo ""
echo "============================================================"
echo "$SUMMARY"
echo "$NUM_PASS passed, $NUM_FAIL failed"
if [ "$NUM_FAIL" -ne 0 ]; then
  echo "SOME CUDA OPTION TESTS FAILED"
  exit 1
fi
echo "ALL CUDA OPTION TESTS PASSED"
