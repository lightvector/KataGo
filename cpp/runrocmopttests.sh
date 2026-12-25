#!/bin/bash -eu
# Exercises the ROCm backend's optimization control knobs and code-path combinations.
# ROCm analog of runcudaopttests.sh - see that script for the shared rationale.
#
# Each positive case runs testgpuerror on a model/board-dataset combination with a specific set
# of config overrides, checked against the machine-local Eigen-generated reference file (see
# rungpuerrortest.sh for how those are generated). A case passes only if testgpuerror passes its
# numerical error thresholds AND the backend's one-time path-selection log lines confirm that the
# expected code paths were engaged (and that disabled ones were not) - guarding against a knob
# silently failing to switch paths. Negative cases assert that invalid option combinations fail
# at startup with a clear error instead of running with a wrong configuration.
#
# Each testgpuerror run internally covers both the configured (usually FP16) evaluator and an
# FP32 evaluator with the same knobs, and both unbatched and randomly-batched evaluation, so
# every case also exercises the FP32 variants of the selected paths and batch-size variation.
# Because of that second evaluator, layout assertions match the whole "useFP16 = X useNHWC = Y"
# pair rather than the layout alone, which on its own would be ambiguous.
#
# Model choice also covers kernel-level branches that have no log marker of their own. The
# half-precision RMSNorm launchers take their vectorized path only when the channel count is a
# multiple of 128, so the c256/c384/c512/c768 models exercise the vectorized kernels and the
# c96 models exercise the scalar fallback.
#
# Which paths the backend picks by default depends on the GPU architecture and on whether the
# build has the CK fused attention kernels, so the expected markers are derived from both (see
# "Expected paths" below). The architecture rules there mirror functions in the backend and must
# be kept in sync with them.
#
# Environment/arguments:
#   KATAGO_BIN      binary to test (default ./katago), must be a ROCm-backend build
#   ROCM_GPU_ARCH   architecture of the GPU the tests run on (GPU 0), e.g. gfx942 or gfx1151.
#                   Default: the first GPU agent that rocminfo lists.
#   EXPECT_CK_FMHA  1 if the build has the CK fused attention path (its CMake probe found
#                   compatible ck_tile headers), 0 if not. Default: detected from whether the
#                   binary contains that path's log line. CK is only expected on architectures
#                   that the backend allows it on.
#   $1              optional grep pattern, only cases whose name matches are run
#
# Full per-case output goes to tests/results/rocm_opt_tests/<case>.txt.

KATAGO_BIN="${KATAGO_BIN:-./katago}"
ONLY_PATTERN="${1:-}"

REFERENCEDIR="tests/results/gpu_error_reference_files"
RESULTSDIR="${ROCM_OPT_RESULTS_DIR:-tests/results/rocm_opt_tests}"
CONFIG=configs/gtp_example.cfg
mkdir -p "$RESULTSDIR"

# Models. The larger ones are fetched by rungpuerrortest.sh's wget lines. Run that at least
# once first (or fetch manually) if models/ is missing them.
# All but TGQA have attention head dim 32 with equal q and v head dims, which the dot2
# attention kernels support.
TMODEL=models/b10c384h6nbttflrs.bin.gz                     # transformer, 6 heads, head dim 32
TBIG=models/b11c768h12nbt3tflrs-fson-silu.bin.gz           # largest transformer, 12 heads
TGQA=tests/models/b7c96h6kv3qk32v16tflrs-fson-bnh.bin.gz   # GQA transformer, qk head dim 32, v head dim 16
TRSNH=tests/models/b4c256h4nbttflrs-fson-silu-rsnh.bin.gz  # small transformer, spatial rmsnorm trunk tip
TCNORM=tests/models/b7c96h3tfrs-test5-cnorm.bin.gz         # small transformer, channel-norm trunk
CMODEL=models/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz  # nbt convnet

TMODELBASE=$(basename "$TMODEL")
TBIGBASE=$(basename "$TBIG")
TGQABASE=$(basename "$TGQA")
TRSNHBASE=$(basename "$TRSNH")
TCNORMBASE=$(basename "$TCNORM")
CMODELBASE=$(basename "$CMODEL")

# One-time path-selection log lines emitted by the ROCm backend. Multiple markers in a single
# expectation string are separated by '@'; within one marker, '|' separates alternatives of
# which any one suffices. Empty entries are ignored.
CK_USED="ROCm backend: using CK fused attention"
CK_UNAVAIL="ROCm backend: CK fused attention unavailable"
CK_KNOB_OFF="rocmDisableFusedAttention is set"
DOT2_USED="ROCm backend: using dot2 attention"
# Masked-path-only: with requireMaxBoardSize (no mask) the residual add folds into the
# projection GEMM instead, so there is no deferral to log on the exact-size path.
FUSED_RESNORM="using fused residual add and pre-norm"
FP16_NHWC="useFP16 = true useNHWC = true"
FP16_NCHW="useFP16 = true useNHWC = false"
FP32_NHWC="useFP16 = false useNHWC = true"
FP32_NCHW="useFP16 = false useNHWC = false"
# Fires once per handle, from the first 1x1 conv that takes the GEMM instead of a MIOpen conv.
MATMUL_1X1="running 1x1 NHWC convolutions as a GEMM"
GRAPHS_ON="using HIP graphs for forward passes"
CK_GEMM_ON="CK DPP GEMM kernels enabled"
MMA_GEMM_ON="matrix core GEMM kernels enabled"

#--------------------------------------------------------------------------------------------
# Expected paths.

if [ -z "${ROCM_GPU_ARCH:-}" ]; then
  ROCMINFO=$(command -v rocminfo || echo /opt/rocm/bin/rocminfo)
  ROCM_GPU_ARCH=$("$ROCMINFO" 2>/dev/null | grep -E '^\s+Name:\s+gfx' | head -1 | awk '{print $2}' || true)
  if [ -z "$ROCM_GPU_ARCH" ]; then
    echo "Could not detect the GPU architecture with rocminfo, set ROCM_GPU_ARCH (e.g. ROCM_GPU_ARCH=gfx942)"
    exit 1
  fi
fi
# Drop feature suffixes such as ":sramecc+:xnack-".
ROCM_GPU_ARCH="${ROCM_GPU_ARCH%%:*}"

# isNhwcFp16PreferredArch in cudaandrocmbackend.inc (CDNA). On these, FP16 convnets default to
# NHWC, and with rocmUse1x1Matmul=auto 1x1 convs stay on MIOpen. Elsewhere convnets default to
# NCHW, and in NHWC the 1x1 convs run as a GEMM.
case "$ROCM_GPU_ARCH" in
  gfx908|gfx90a|gfx94*|gfx95*) ARCH_NHWC_PREFERRED=1 ;;
  *) ARCH_NHWC_PREFERRED=0 ;;
esac
# rocmArchHasDot2 in rocmkernels.hip.
case "$ROCM_GPU_ARCH" in
  gfx6??|gfx7??|gfx8??|gfx900|gfx902|gfx904|gfx909|gfx90c|gfx1010|gfx1013|gfx1250|gfx1251|gfx1310|gfx9-generic|gfx10-1-generic|gfx12-5-generic) ARCH_HAS_DOT2=0 ;;
  *) ARCH_HAS_DOT2=1 ;;
esac
# rocmDot2AttentionPreferredArch in rocmkernels.hip. On these, rocmUseDot2Attention=auto runs
# head dim 32 attention on the dot2 kernels without trying CK first.
case "$ROCM_GPU_ARCH" in
  gfx103*|gfx110*|gfx115*|gfx120*|gfx94*) ARCH_DOT2_PREFERRED=$ARCH_HAS_DOT2 ;;
  *) ARCH_DOT2_PREFERRED=0 ;;
esac
# isCkFmhaSupportedArch in cudaandrocmbackend.inc.
case "$ROCM_GPU_ARCH" in
  gfx908|gfx90a|gfx94*|gfx95*|gfx11*|gfx12*) ARCH_CK_FMHA=1 ;;
  *) ARCH_CK_FMHA=0 ;;
esac
if [ -z "${EXPECT_CK_FMHA:-}" ]; then
  EXPECT_CK_FMHA=0
  if grep -qF "$CK_USED" "$KATAGO_BIN"; then
    EXPECT_CK_FMHA=1
  fi
fi
CK_AVAILABLE=0
if [ "$EXPECT_CK_FMHA" = 1 ] && [ "$ARCH_CK_FMHA" = 1 ]; then CK_AVAILABLE=1; fi

# FP16 attention path for each configuration below: ck, dot2 or plain. The plain kernel has no
# marker of its own, so it is checked by forbidding the other two.
# Head dim 32, rocmUseDot2Attention=auto: dot2 if preferred on this arch, else CK is tried
# first, and dot2 or plain runs when CK is not available.
if [ "$ARCH_DOT2_PREFERRED" = 1 ]; then ATTN_HD32=dot2
elif [ "$CK_AVAILABLE" = 1 ]; then ATTN_HD32=ck
elif [ "$ARCH_HAS_DOT2" = 1 ]; then ATTN_HD32=dot2
else ATTN_HD32=plain
fi
# rocmUseDot2Attention=false, or a head shape dot2 does not support (TGQA).
if [ "$CK_AVAILABLE" = 1 ]; then ATTN_NO_DOT2=ck; else ATTN_NO_DOT2=plain; fi
# Head dim 32 with rocmDisableFusedAttention=true. The knob is only reported when it is what
# kept CK from running, not when dot2 is preferred for the shape anyway.
if [ "$ARCH_HAS_DOT2" = 1 ]; then ATTN_HD32_CK_OFF=dot2; else ATTN_HD32_CK_OFF=plain; fi
KNOB_HD32_CK_OFF=0
if [ "$CK_AVAILABLE" = 1 ] && [ "$ARCH_DOT2_PREFERRED" = 0 ]; then KNOB_HD32_CK_OFF=1; fi
# rocmDisableFusedAttention=true where dot2 is not used for the shape.
KNOB_NO_DOT2_CK_OFF=$CK_AVAILABLE

# attn_expects / attn_forbids <path> <knob-reported 0|1>: the attention markers to expect or
# to forbid for that outcome. CK_UNAVAIL is always forbidden.
attn_marker() {
  case "$1" in
    ck) echo "$CK_USED" ;;
    dot2) echo "$DOT2_USED" ;;
    *) echo "" ;;
  esac
}
attn_expects() {
  local out
  out=$(attn_marker "$1")
  [ "$2" = 1 ] && out="$out@$CK_KNOB_OFF"
  echo "$out"
}
attn_forbids() {
  local out="$CK_UNAVAIL"
  [ "$1" != ck ] && out="$out@$CK_USED"
  [ "$1" != dot2 ] && out="$out@$DOT2_USED"
  [ "$2" != 1 ] && out="$out@$CK_KNOB_OFF"
  echo "$out"
}
# FP32 attention never uses CK or dot2.
FP32_ATTN_FORBIDS="$CK_USED@$DOT2_USED@$CK_KNOB_OFF@$CK_UNAVAIL"

# 1x1 convs of an FP16 NHWC handle with rocmUse1x1Matmul=auto, and convnet default layouts.
if [ "$ARCH_NHWC_PREFERRED" = 1 ]; then
  MATMUL_AUTO_EXPECT=""; MATMUL_AUTO_FORBID="$MATMUL_1X1"
  CONV_FP16_LAYOUT="$FP16_NHWC"; CONV_FP16_OTHER_LAYOUT="$FP16_NCHW"
else
  MATMUL_AUTO_EXPECT="$MATMUL_1X1"; MATMUL_AUTO_FORBID=""
  CONV_FP16_LAYOUT="$FP16_NCHW"; CONV_FP16_OTHER_LAYOUT="$FP16_NHWC"
fi

echo "GPU arch $ROCM_GPU_ARCH: NHWC preferred $ARCH_NHWC_PREFERRED, dot2 $ARCH_HAS_DOT2, dot2 preferred $ARCH_DOT2_PREFERRED, CK fused attention $CK_AVAILABLE"
echo "Attention paths: head dim 32 $ATTN_HD32, without dot2 $ATTN_NO_DOT2, head dim 32 with CK disabled $ATTN_HD32_CK_OFF"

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

# run_case <name> <model> <boardsize> <quick|full> <reference-file-name> <overrides> <expects> <forbids>
# expects/forbids: '@'-separated lists of literal substrings that must / must not appear in the output.
run_case() {
  local name="$1" model="$2" boardsize="$3" quick="$4" reffile="$5" overrides="$6" expects="$7" forbids="$8"
  matches_filter "$name" || return 0
  local outfile="$RESULTSDIR/$name.txt"
  local qflag=()
  if [ "$quick" = "quick" ]; then
    qflag=(-quick)
  fi
  echo "=== $name ==="
  local ok=1
  if ! "$KATAGO_BIN" testgpuerror -model "$model" -config "$CONFIG" -boardsize "$boardsize" ${qflag[@]+"${qflag[@]}"} \
      -override-config "$overrides" \
      -reference-file "$REFERENCEDIR/$reffile" > "$outfile" 2>&1; then
    echo "  error thresholds or run FAILED (see $outfile)"
    tail -5 "$outfile" | sed 's/^/    /'
    ok=0
  fi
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

# run_fail_case <name> <model> <boardsize> <overrides> <expected-error-substring>
# The command must FAIL at startup and the output must contain the expected error message.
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
  elif ! grep -qF "$errpat" "$outfile"; then
    echo "  failed, but without the expected message: '$errpat'"
    tail -5 "$outfile" | sed 's/^/    /'
    ok=0
  fi
  record_result "$name" "$ok" "(expected-failure case)"
}

#--------------------------------------------------------------------------------------------
# Main transformer model (head dim 32): default paths across board scenarios.
# rect = mixed masked non-square boards; exact19 = requireMaxBoardSize (mask-free) path;
# rectbuffer = small boards inside a non-square 16x11 buffer.

run_case t_default_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM@$FP16_NHWC@$MATMUL_AUTO_EXPECT" \
  "$(attn_forbids $ATTN_HD32 0)@$MATMUL_AUTO_FORBID"

run_case t_default_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True" \
  "$(attn_expects $ATTN_HD32 0)@$FP16_NHWC" \
  "$(attn_forbids $ATTN_HD32 0)@$FUSED_RESNORM"

run_case t_default_rectbuffer "$TMODEL" 9 quick "$TMODELBASE"_size9_rectbuffer_quick.txt \
  "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=9" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32 0)"

#--------------------------------------------------------------------------------------------
# Knob variants on the masked non-square scenario (the most indexing-sensitive path).

# Disabling the CK fused path must leave attention to the dot2 or plain kernel.
run_case t_ck_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmDisableFusedAttention=true" \
  "$(attn_expects $ATTN_HD32_CK_OFF $KNOB_HD32_CK_OFF)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32_CK_OFF $KNOB_HD32_CK_OFF)"

# Same on the mask-free exact-size path.
run_case t_ck_off_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True,rocmDisableFusedAttention=true" \
  "$(attn_expects $ATTN_HD32_CK_OFF $KNOB_HD32_CK_OFF)" \
  "$(attn_forbids $ATTN_HD32_CK_OFF $KNOB_HD32_CK_OFF)@$FUSED_RESNORM"

# Without dot2, head dim 32 attention takes the CK fused path where the build has it (with an
# additive bias on the masked path, without one on the exact-size path), else the plain kernel.
# On archs where dot2 is preferred, these are the only cases that run CK at head dim 32.
run_case t_dot2_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmUseDot2Attention=false" \
  "$(attn_expects $ATTN_NO_DOT2 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_NO_DOT2 0)"

run_case t_dot2_off_exact19 "$TMODEL" 19 quick "$TMODELBASE"_size19_quick.txt \
  "requireMaxBoardSize=True,rocmUseDot2Attention=false" \
  "$(attn_expects $ATTN_NO_DOT2 0)" \
  "$(attn_forbids $ATTN_NO_DOT2 0)@$FUSED_RESNORM"

# Neither dot2 nor CK: the plain attention kernel.
run_case t_dot2_off_ck_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmUseDot2Attention=false,rocmDisableFusedAttention=true" \
  "$(attn_expects plain $KNOB_NO_DOT2_CK_OFF)@$FUSED_RESNORM" \
  "$(attn_forbids plain $KNOB_NO_DOT2_CK_OFF)"

# Forcing dot2 must skip CK, or fail at startup on an arch without the dot2 instruction.
if [ "$ARCH_HAS_DOT2" = 1 ]; then
  run_case t_dot2_on_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
    "requireMaxBoardSize=False,rocmUseDot2Attention=true" \
    "$(attn_expects dot2 0)@$FUSED_RESNORM" \
    "$(attn_forbids dot2 0)"
else
  run_fail_case n_dot2_on_unsupported "$TMODEL" rectangle \
    "requireMaxBoardSize=False,rocmUseDot2Attention=true" \
    "rocmUseDot2Attention = true, but this GPU does not support the dot2 attention kernels"
fi

# Unfused residual add + pre-norm.
run_case t_fuseresnorm_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmFuseResidualNorm=false" \
  "$(attn_expects $ATTN_HD32 0)" \
  "$(attn_forbids $ATTN_HD32 0)@$FUSED_RESNORM"

# Pure FP32: CK and dot2 are FP16-only and must not engage. Transformers force NHWC even in FP32.
run_case t_fp32_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,useFP16=false" \
  "$FUSED_RESNORM@$FP32_NHWC" \
  "$FP32_ATTN_FORBIDS@$FP16_NHWC"

# Two NN server threads on one GPU: concurrent per-handle streams, then also with the
# weight-sharing registry active.
run_case t_two_threads_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,numNNServerThreadsPerModel=2" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32 0)"

run_case t_share_weights_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,numNNServerThreadsPerModel=2,rocmShareModelWeights=true" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32 0)"

# Weight sharing in FP32, which keys the registry on a different precision and uploads the
# unconverted float weights.
run_case t_share_weights_fp32_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,numNNServerThreadsPerModel=2,rocmShareModelWeights=true,useFP16=false" \
  "$FUSED_RESNORM@$FP32_NHWC" \
  "$FP32_ATTN_FORBIDS"

# The 1x1 GEMM on a transformer, forced on and off. Transformers force NHWC on every
# architecture, so on non-CDNA GPUs the forced-on case is also the default.
run_case t_1x1matmul_on_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmUse1x1Matmul=true" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM@$FP16_NHWC@$MATMUL_1X1" \
  "$(attn_forbids $ATTN_HD32 0)"

run_case t_1x1matmul_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmUse1x1Matmul=false" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM@$FP16_NHWC" \
  "$(attn_forbids $ATTN_HD32 0)@$MATMUL_1X1"

# HIP graphs off.
run_case t_graphs_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmUseGraphs=false" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32 0)@$GRAPHS_ON"

# All GEMMs on hipBLAS. With no GEMM kernel choices being timed, a batch size is captured as a HIP
# graph the second time it is used, so this case also checks results replayed from graphs.
run_case t_fused_gemm_off_rect "$TMODEL" rectangle quick "$TMODELBASE"_sizerect_quick.txt \
  "requireMaxBoardSize=False,rocmUseMmaGemm=false,rocmUseCkGemm=false" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM@$GRAPHS_ON" \
  "$(attn_forbids $ATTN_HD32 0)@$CK_GEMM_ON@$MMA_GEMM_ON"

#--------------------------------------------------------------------------------------------
# Largest transformer (768 trunk channels, 12 heads), on the masked path.

run_case tbig_default_19 "$TBIG" 19 quick "$TBIGBASE"_size19_quick.txt \
  "requireMaxBoardSize=False" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM@$FP16_NHWC" \
  "$(attn_forbids $ATTN_HD32 0)"

#--------------------------------------------------------------------------------------------
# GQA transformer with differing q and v head dims (qk 32, v 16). The dot2 kernels do not take
# this shape, so it runs on CK where available. Whether CK's generated kernel set covers a shape
# depends on the ck_tile version and the architecture list the build used. It does with ck_tile
# from ROCm 7.13 for gfx942 and ROCm 7.17 for gfx1151. A build whose CK cannot take this shape
# will report the unavailable marker and fall back correctly, in which case run with
# EXPECT_CK_FMHA=0, or relax these two cases to accept "$CK_USED|$CK_UNAVAIL".

run_case tgqa_default_rect "$TGQA" rectangle full "$TGQABASE"_sizerect.txt \
  "requireMaxBoardSize=False,nnMaxBatchSize=12" \
  "$(attn_expects $ATTN_NO_DOT2 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_NO_DOT2 0)"

run_case tgqa_default_exact19 "$TGQA" 19 full "$TGQABASE"_size19.txt \
  "requireMaxBoardSize=True" \
  "$(attn_expects $ATTN_NO_DOT2 0)" \
  "$(attn_forbids $ATTN_NO_DOT2 0)@$FUSED_RESNORM"

# GQA shapes through the plain attention kernel.
run_case tgqa_ck_off_rect "$TGQA" rectangle full "$TGQABASE"_sizerect.txt \
  "requireMaxBoardSize=False,nnMaxBatchSize=12,rocmDisableFusedAttention=true" \
  "$(attn_expects plain $KNOB_NO_DOT2_CK_OFF)@$FUSED_RESNORM" \
  "$(attn_forbids plain $KNOB_NO_DOT2_CK_OFF)"

#--------------------------------------------------------------------------------------------
# Small transformers: 256 channels with a spatial rmsnorm trunk tip, and 96 channels, which is
# not a multiple of 128 and so takes the scalar rather than vectorized RMSNorm kernels.

run_case trsnh_default_rectbuffer "$TRSNH" 9 full "$TRSNHBASE"_size9_rectbuffer.txt \
  "requireMaxBoardSize=False,maxBoardXSizeForNNBuffer=16,maxBoardYSizeForNNBuffer=11,nnMaxBatchSize=15,policyOptimism=0.70" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32 0)"

run_case tcnorm_default_rect "$TCNORM" rectangle full "$TCNORMBASE"_sizerect.txt \
  "requireMaxBoardSize=False" \
  "$(attn_expects $ATTN_HD32 0)@$FUSED_RESNORM" \
  "$(attn_forbids $ATTN_HD32 0)"

#--------------------------------------------------------------------------------------------
# Convnet: transformer-only paths must never engage. Exercise layout and precision knobs.

TRANSFORMER_ONLY="$CK_USED@$CK_UNAVAIL@$CK_KNOB_OFF@$DOT2_USED@$FUSED_RESNORM"

# Default FP16 layout is NHWC on CDNA, with 1x1 convs left to MIOpen, and NCHW elsewhere.
run_case c_default_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False" \
  "$CONV_FP16_LAYOUT" \
  "$TRANSFORMER_ONLY@$CONV_FP16_OTHER_LAYOUT@$MATMUL_1X1"

run_case c_nchw_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,rocmUseNHWC=false" \
  "$FP16_NCHW" \
  "$TRANSFORMER_ONLY@$FP16_NHWC@$MATMUL_1X1"

# NHWC with rocmUse1x1Matmul=auto: the GEMM is used except on CDNA.
run_case c_nhwc_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,rocmUseNHWC=true" \
  "$FP16_NHWC@$MATMUL_AUTO_EXPECT" \
  "$TRANSFORMER_ONLY@$FP16_NCHW@$MATMUL_AUTO_FORBID"

run_case c_fp32_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,useFP16=false" \
  "$FP32_NCHW" \
  "$TRANSFORMER_ONLY@$FP16_NHWC@$MATMUL_1X1"

run_case c_fp32_nhwc_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,useFP16=false,rocmUseNHWC=true" \
  "$FP32_NHWC" \
  "$TRANSFORMER_ONLY@$FP16_NHWC"

# 1x1 NHWC convolutions as a hipBLAS GEMM instead of a MIOpen conv, forced on and off. NHWC is
# set explicitly, since the GEMM only applies to NHWC and convnets default to NCHW off CDNA.
run_case c_1x1matmul_on_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,rocmUseNHWC=true,rocmUse1x1Matmul=true" \
  "$FP16_NHWC@$MATMUL_1X1" \
  "$TRANSFORMER_ONLY"

# Mask-free path, where the spatial extent the GEMM folds into its token count is the full buffer.
run_case c_1x1matmul_on_exact19 "$CMODEL" 19 full "$CMODELBASE"_size19.txt \
  "requireMaxBoardSize=True,rocmUseNHWC=true,rocmUse1x1Matmul=true" \
  "$FP16_NHWC@$MATMUL_1X1" \
  "$TRANSFORMER_ONLY"

run_case c_1x1matmul_off_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,rocmUseNHWC=true,rocmUse1x1Matmul=false" \
  "$FP16_NHWC" \
  "$TRANSFORMER_ONLY@$MATMUL_1X1"

# FP32 forced through the GEMM, which is a different hipBLAS entry point than the FP16 one.
run_case c_1x1matmul_fp32_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,useFP16=false,rocmUseNHWC=true,rocmUse1x1Matmul=true" \
  "$FP32_NHWC@$MATMUL_1X1" \
  "$TRANSFORMER_ONLY@$FP16_NHWC"

# The GEMM weights are a second entry in the sharing registry, keyed on the same descriptor as
# the conv filter and distinguished only by kind.
run_case c_1x1matmul_share_weights_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,rocmUseNHWC=true,rocmUse1x1Matmul=true,numNNServerThreadsPerModel=2,rocmShareModelWeights=true" \
  "$FP16_NHWC@$MATMUL_1X1" \
  "$TRANSFORMER_ONLY"

run_case c_share_weights_exact19 "$CMODEL" 19 full "$CMODELBASE"_size19.txt \
  "requireMaxBoardSize=True,numNNServerThreadsPerModel=2,rocmShareModelWeights=true" \
  "$CONV_FP16_LAYOUT" \
  "$TRANSFORMER_ONLY@$CONV_FP16_OTHER_LAYOUT"

# NCHW convolutions with weight sharing, which uploads the untransposed filter layout.
run_case c_nchw_share_weights_rect "$CMODEL" rectangle full "$CMODELBASE"_sizerect.txt \
  "requireMaxBoardSize=False,rocmUseNHWC=false,numNNServerThreadsPerModel=2,rocmShareModelWeights=true" \
  "$FP16_NCHW" \
  "$TRANSFORMER_ONLY@$FP16_NHWC"

#--------------------------------------------------------------------------------------------
# Invalid combinations must fail loudly at startup.

run_fail_case n_transformer_nchw "$TMODEL" rectangle \
  "requireMaxBoardSize=False,rocmUseNHWC=false" \
  "transformer models require NHWC, but rocmUseNHWC=false was set"

#--------------------------------------------------------------------------------------------

echo ""
echo "============================================================"
echo "$SUMMARY"
echo "$NUM_PASS passed, $NUM_FAIL failed"
if [ "$NUM_FAIL" -ne 0 ]; then
  echo "SOME ROCM OPTION TESTS FAILED"
  exit 1
fi
echo "ALL ROCM OPTION TESTS PASSED"
