// Interface shared by gemm.comp and gemm_coop.comp, which compute D = A * W for a constant matrix W.
//
// Convolutions are the same thing, only that a row of A is then the concatenation of the channels of all the positions that
// the filter covers. These get read from where they are, there's no separate im2col step.
//
// Fused steps, selected by FLAGS:
//  - FLAG_ROW_SCALE: scales row i by the rowScale for row i, for RMSNorm. Happens right after multiplying, since
//    there are usually fewer values to scale then. Not for convolutions.
//  - FLAG_ACCUMULATE: D += A * W, for residual connections.
//  - FLAG_SWIGLU: W has twice as many columns, for each tile first the BN/2 columns of the layer that gets activated and then
//    the BN/2 ones of the gating layer. D = silu(A * W1) * (A * WGate).

layout(constant_id = 1) const uint K_DIM = 384; // CONV_Y * CONV_X * A_STRIDE
layout(constant_id = 2) const uint A_STRIDE = 384;
layout(constant_id = 3) const uint D_STRIDE = 384;
layout(constant_id = 4) const uint FLAGS = 0;
layout(constant_id = 5) const uint X_LEN = 19;
layout(constant_id = 6) const uint Y_LEN = 19;
layout(constant_id = 7) const uint CONV_X = 1;
layout(constant_id = 8) const uint CONV_Y = 1;
layout(constant_id = 9) const uint DILATION_X = 1;
layout(constant_id = 10) const uint DILATION_Y = 1;

const bool FLAG_ROW_SCALE = (FLAGS & 1) != 0;
const bool FLAG_ACCUMULATE = (FLAGS & 2) != 0;
const bool FLAG_SWIGLU = (FLAGS & 4) != 0;

const uint NO_ROW = 0xffffffff;

// The row of the A tensor that provides part k/A_STRIDE of row number row of the A matrix, or NO_ROW if it is all zero
uint getSourceRow(uint row, uint k) {
  if(row >= p.numRows)
    return NO_ROW;
  if(CONV_X == 1 && CONV_Y == 1)
    return row;
  const int x = int(row % X_LEN) + (int(k / A_STRIDE % CONV_X) - int(CONV_X / 2)) * int(DILATION_X);
  const int y = int(row / X_LEN % Y_LEN) + (int(k / A_STRIDE / CONV_X) - int(CONV_Y / 2)) * int(DILATION_Y);
  if(x < 0 || x >= X_LEN || y < 0 || y >= Y_LEN)
    return NO_ROW;
  return (row / (X_LEN * Y_LEN) * Y_LEN + y) * X_LEN + x;
}
