#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require

#define A_WORDS
#include "mul_mat_vec_base.glsl"

layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;

FLOAT_TYPE temp[NUM_COLS][NUM_ROWS];

// Q4_K and Q5_K. An invocation takes 8 adjacent bytes of codes: 8 values from the low nibbles and, 32 values on, 8 from
// the high ones, so that a block's header, codes and (Q5_K) high bits are each one read of adjacent words.
void calc_superblock(const uint a_offset, const uint b_offset, const uint itid, const uint i, const uint num_blocks_per_row, const uint first_row, const uint num_rows) {
    const uint g = itid / 4;       // 0..3, 64 values each
    const uint o = 2 * (itid & 3); // word in the group's 32 bytes
    const uint y_idx = i * QUANT_K + 64 * g + 4 * o;

    // read the input once and reuse it for every row
    vec4 b[NUM_COLS][4];
    vec2 b_sum[NUM_COLS];
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        const uint b_idx = (j*p.batch_stride_b + b_offset + y_idx) / 4;
        b[j][0] = vec4(data_b_v4[b_idx    ]);
        b[j][1] = vec4(data_b_v4[b_idx + 1]);
        b[j][2] = vec4(data_b_v4[b_idx + 8]);
        b[j][3] = vec4(data_b_v4[b_idx + 9]);
        b_sum[j] = vec2(dot(b[j][0] + b[j][1], vec4(1)), dot(b[j][2] + b[j][3], vec4(1)));
    }

    uint ibi = a_offset + first_row * num_blocks_per_row + i;
    [[unroll]] for (uint n = 0; n < num_rows; ++n) {
#ifdef A_BLOCKS_BY_WORDS
        // scale and minimum, their factors, (Q5_K) the codes' high bits, codes
#if defined(DATA_A_Q5_K)
        const uint w = a_base_hw / 2 + ibi * 44;
        const uint w_qs = w + 12;
#else
        const uint w = a_base_hw / 2 + ibi * 36;
        const uint w_qs = w + 4;
#endif
        const uvec4 head = uvec4(data_a_words[w], data_a_words[w + 1], data_a_words[w + 2], data_a_words[w + 3]);
        const vec2 dm = unpackHalf2x16(head.x);
        const uvec3 sc = head.yzw;
        const uvec2 qs = uvec2(data_a_words[w_qs + 8 * g + o], data_a_words[w_qs + 8 * g + o + 1]);
#else
        const vec2 dm = vec2(data_a_packed32[ibi].dm);
        const uvec3 sc = uvec3(data_a_packed32[ibi].scales[0], data_a_packed32[ibi].scales[1], data_a_packed32[ibi].scales[2]);
        const uvec2 qs = uvec2(data_a_packed32[ibi].qs[8 * g + o], data_a_packed32[ibi].qs[8 * g + o + 1]);
#endif

        // 6-bit scales and minimums of the group's two runs of 32 values
        const uint sh = 16 * (g & 1);
        uint scales, mins;
        if (g < 2) {
            scales = (sc.x >> sh) & 0x3F3F;
            mins   = (sc.y >> sh) & 0x3F3F;
        } else {
            scales = ((sc.z >> sh) & 0x0F0F)        | (((sc.x >> sh) & 0xC0C0) >> 2);
            mins   = (((sc.z >> sh) & 0xF0F0) >> 4) | (((sc.y >> sh) & 0xC0C0) >> 2);
        }

        uvec2 lo = qs & 0x0F0F0F0F;
        uvec2 hi = (qs >> 4) & 0x0F0F0F0F;
#if defined(DATA_A_Q5_K)
#ifdef A_BLOCKS_BY_WORDS
        const uvec2 qh = uvec2(data_a_words[w + 4 + o], data_a_words[w + 5 + o]) >> (2 * g);
#else
        const uvec2 qh = uvec2(data_a_packed32[ibi].qh[o], data_a_packed32[ibi].qh[o + 1]) >> (2 * g);
#endif
        lo |= (qh & 0x01010101) << 4;
        hi |= (qh & 0x02020202) << 3;
#endif
        const vec4 v0 = vec4(unpack8(lo.x));
        const vec4 v1 = vec4(unpack8(lo.y));
        const vec4 v2 = vec4(unpack8(hi.x));
        const vec4 v3 = vec4(unpack8(hi.y));
        const vec2 s = dm.x * vec2(scales & 0xFF, scales >> 8);
        const vec2 m = dm.y * vec2(mins & 0xFF, mins >> 8);

        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            const vec2 sum = vec2(dot(b[j][0], v0) + dot(b[j][1], v1), dot(b[j][2], v2) + dot(b[j][3], v3));
            temp[j][n] += FLOAT_TYPE(dot(s, sum) - dot(m, b_sum[j]));
        }
        ibi += num_blocks_per_row;
    }
}

void compute_outputs(const uint32_t first_row, const uint32_t num_rows) {
    uint a_offset, b_offset, d_offset;
    get_offsets(a_offset, b_offset, d_offset);

    const uint num_blocks_per_row = p.ncols / QUANT_K;

    // 16 threads are used to process each block
    const uint blocks_per_wg = gl_WorkGroupSize.x/16;
    const uint tid = gl_LocalInvocationID.x;
    const uint itid = tid % 16;  // 0...15
    const uint ix = tid / 16;

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint i = 0; i < NUM_ROWS; ++i) {
            temp[j][i] = FLOAT_TYPE(0);
        }
    }

    [[unroll]] for (uint i = ix; i < num_blocks_per_row; i += blocks_per_wg)
        calc_superblock(a_offset, b_offset, itid, i, num_blocks_per_row, first_row, num_rows);

    reduce_result(temp, d_offset, first_row, num_rows, tid);
}

void main() {
    const uint first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z);

    // do NUM_ROWS at a time, unless there aren't enough remaining rows
    if (first_row + NUM_ROWS <= p.stride_d) {
        compute_outputs(first_row, NUM_ROWS);
    } else {
        if (first_row >= p.stride_d) {
            return;
        }
        compute_outputs(first_row, p.stride_d - first_row);
    }
}
