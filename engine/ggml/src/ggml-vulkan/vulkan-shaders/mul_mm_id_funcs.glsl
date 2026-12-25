
#ifdef MUL_MAT_ID
shared u16vec2 row_ids[BN];
uint _ne1;

// The rows of the expert's ic-th block of BN, from the lists count_experts.comp wrote.
void load_row_ids(uint expert_idx, uint ic) {
    _ne1 = data_expert_rows[expert_idx];
    const uint first = 2 * p.n_experts + data_expert_rows[p.n_experts + expert_idx] + ic * BN;
    const uint count = min(_ne1 - ic * BN, BN);
    [[unroll]] for (uint i = 0; i < BN; i += BLOCK_SIZE) {
        const uint idx = i + gl_LocalInvocationIndex;
        if (idx < count) {
            const uint row = data_expert_rows[first + idx];
            row_ids[idx] = u16vec2(row & 0xFFFF, row >> 16);
        } else if (idx < BN) {
            row_ids[idx] = u16vec2(0);
        }
    }
    barrier();
}
#endif // MUL_MAT_ID
