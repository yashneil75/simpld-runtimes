// Apply packed sign bits to packed positive bytes.
//
// mag holds four bytes in 1..127, the low four bits of sign select which of them
// are negated. No byte can carry into its neighbour because no magnitude is zero.
vec4 iq_apply_sign4(const uint mag, const uint sign) {
    const uint neg = ((sign & 0xF) * 0x00204081) & 0x01010101;
    return vec4(unpack8(int32_t((mag ^ (neg * 0xFF)) + neg)));
}
