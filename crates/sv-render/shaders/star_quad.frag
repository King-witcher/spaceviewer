#version 460
// Fragment shader dos quads de chunk e dos pontos-com-rastro.
#include "common.glsl"

layout(location = 0) flat in TrailV v_k;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 rgb = trail_eval(gl_FragCoord.xy, v_k);
    // Fora do suporte: sem blend (o alvo de 128 bits por pixel é limitado por banda de memória).
    if (rgb.r + rgb.g + rgb.b <= 0.0) {
        discard;
    }
    o_color = vec4(rgb, 0.0);
}
