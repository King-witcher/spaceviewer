#version 460
// Composição: tonemap, OETF sRGB exata e dithering antes de quantizar em UNORM de 8 bits.
layout(set = 0, binding = 0) uniform sampler2D u_hdr;

layout(push_constant) uniform Push {
    uint tonemap; // 0 = clip por canal, 1 = preserva matiz
    uint dither;  // 0 / 1
    uint frame;
} P;

layout(location = 0) out vec4 o_color;

vec3 srgb_oetf(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, lessThanEqual(c, vec3(0.0031308)));
}

uint pcg(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

void main() {
    ivec2 ip = ivec2(gl_FragCoord.xy);
    vec3 c = max(texelFetch(u_hdr, ip, 0).rgb, 0.0);
    if (P.tonemap == 1u) {
        c /= max(1.0, max(c.r, max(c.g, c.b)));
    }
    c = srgb_oetf(min(c, 1.0));
    if (P.dither != 0u) {
        // Ruído triangular de ±1 LSB (soma de dois uniformes de ±0.5 LSB), independente por
        // canal. Perto de 0 e de 255 a segunda parcela encolhe até virar ruído retangular de
        // ±0.5 LSB, para nunca cortar no limite: a média continua exata e o preto fica preto.
        vec3 v = c * 255.0;
        uint h = pcg(uint(ip.x) + pcg(uint(ip.y) + pcg(P.frame)));
        vec3 n1, n2;
        h = pcg(h); n1.r = float(h >> 8) * (1.0 / 16777216.0);
        h = pcg(h); n1.g = float(h >> 8) * (1.0 / 16777216.0);
        h = pcg(h); n1.b = float(h >> 8) * (1.0 / 16777216.0);
        h = pcg(h); n2.r = float(h >> 8) * (1.0 / 16777216.0);
        h = pcg(h); n2.g = float(h >> 8) * (1.0 / 16777216.0);
        h = pcg(h); n2.b = float(h >> 8) * (1.0 / 16777216.0);
        vec3 amp = clamp(2.0 * min(v, 255.0 - v), 0.0, 1.0);
        v += (n1 - 0.5) + (n2 - 0.5) * amp;
        c = floor(v + 0.5) * (1.0 / 255.0);
    }
    o_color = vec4(c, 1.0);
}
