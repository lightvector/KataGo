// Interface shared by attention.comp and attention_coop.comp.
// QKV is [row][Q of all heads, K of all KV heads, V of all KV heads], with the channels of each head padded to QD and VD.
// The output is zero at masked query positions, as at all other masked positions of spatial tensors.

layout(constant_id = 0) const uint WG_SIZE = 64;
layout(constant_id = 1) const uint SEQ = 361;
layout(constant_id = 2) const uint QD = 32;
layout(constant_id = 3) const uint VD = 32;
layout(constant_id = 4) const uint NUM_HEADS = 12;
layout(constant_id = 5) const uint NUM_KV_HEADS = 12;
layout(constant_id = 6) const uint QKV_STRIDE = 1152;
layout(constant_id = 7) const uint OUT_STRIDE = 384;
layout(constant_id = 8) const uint USE_MASK = 1;
layout(constant_id = 9) const float SCORE_SCALE = 0.17677669;

uint getQStart(uint board, uint head) { return board * SEQ * QKV_STRIDE + head * QD; }
uint getKStart(uint board, uint head) { return board * SEQ * QKV_STRIDE + (NUM_HEADS + head * NUM_KV_HEADS / NUM_HEADS) * QD; }
uint getVStart(uint board, uint head) { return board * SEQ * QKV_STRIDE + (NUM_HEADS + NUM_KV_HEADS) * QD + head * NUM_KV_HEADS / NUM_HEADS * VD; }
