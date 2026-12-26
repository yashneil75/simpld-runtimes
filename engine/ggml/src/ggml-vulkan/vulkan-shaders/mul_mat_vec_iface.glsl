#include "types.glsl"

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1
#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2
#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4
#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8

layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
#if defined(A_TYPEV4)
layout (binding = 0) readonly buffer AV4 {A_TYPEV4 data_a_v4[];};
#endif
#if defined(A_TYPE_PACKED16)
layout (binding = 0) readonly buffer A_PACKED16 {A_TYPE_PACKED16 data_a_packed16[];};
#endif
#if defined(A_TYPE_PACKED32)
layout (binding = 0) readonly buffer A_PACKED32 {A_TYPE_PACKED32 data_a_packed32[];};
#endif

#if defined(A_WORDS)
// The blocks as plain 32-bit words. A block is a few hundred bits, and reading it in 8- and 16-bit pieces makes each
// piece a memory request of its own; a matvec does little arithmetic per value, so those requests are what it waits
// for. Reads from here take a run of adjacent words, which compilers merge into one request.
layout (binding = 0) readonly buffer A_WORDS32 {uint data_a_words[];};

// 4 or 8 bytes from the 16-bit offset hw
uint a_words_load4(const uint hw) {
    const uint w = hw >> 1;
    const uvec2 v = uvec2(data_a_words[w], data_a_words[w + 1]);
    return (hw & 1) == 0 ? v.x : ((v.x >> 16) | (v.y << 16));
}
uvec2 a_words_load8(const uint hw) {
    const uint w = hw >> 1;
    const uvec3 v = uvec3(data_a_words[w], data_a_words[w + 1], data_a_words[w + 2]);
    return (hw & 1) == 0 ? v.xy : ((v.xy >> 16) | (v.yz << 16));
}
// The 16 bits at the 16-bit offset hw, and the byte at `byte` from it
uint a_words_load2(const uint hw) {
    return (data_a_words[hw >> 1] >> (16 * (hw & 1))) & 0xFFFF;
}
uint a_words_load1(const uint hw, const uint byte) {
    return (a_words_load2(hw + byte / 2) >> (8 * (byte & 1))) & 0xFF;
}
#if defined(MUL_MAT_ID)
// Where the invocation's expert starts, in 16 bits (get_offsets). Experts may lie further apart than their size, and at
// distances that are no multiple of a block's: those in the slots of a cache do. So with experts a block is read by
// words alone, from a_base_hw, and its index counts from the expert's first.
uint a_base_hw = 0;
#define A_BLOCKS_BY_WORDS
#else
const uint a_base_hw = 0;
#endif
#endif

layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
#ifdef B_TYPEV2
layout (binding = 1) readonly buffer BV2 {B_TYPEV2 data_b_v2[];};
#endif
#ifdef B_TYPEV4
layout (binding = 1) readonly buffer BV4 {B_TYPEV4 data_b_v4[];};
#endif

layout (binding = 2) writeonly buffer D {D_TYPE data_d[];};

layout (binding = 3) readonly buffer Fuse0 {D_TYPE data_fuse0[];};
layout (binding = 4) readonly buffer Fuse1 {D_TYPE data_fuse1[];};

#ifdef MUL_MAT_ID
layout (binding = 5) readonly buffer IDS {int data_ids[];};
#endif

