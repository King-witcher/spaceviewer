#version 460
// Estrelas de chunk com rastro CURTO — caminho de PONTOS: 1 vértice por estrela; o ponto é o
// quadrado alinhado aos eixos que cobre o rastro. Usa o fragment shader dos quads.
#include "common.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_packed;

struct TrailDraw {
    vec4 a; // xyz = offset_now, w = near_radius²
    vec4 b; // xyz = offset_open, w = bits de (first + bright_count)
};
layout(set = 0, binding = 3, std430) readonly buffer TrailDraws {
    TrailDraw d[];
} TD;

layout(location = 0) flat out TrailV v_k;

void main() {
    TrailDraw D = TD.d[gl_DrawID];
    TrailStar s;
    TrailGeo g;
    bool ok = eval_trail_star(in_pos, in_packed, D.a, D.b, s);
    if (ok) {
        trail_kernel(s.energy, s.px_open, s.px_now, g, v_k);
    }
    if (!ok || (needs_bright(s.energy, g.half_side) && uint(gl_VertexIndex) < floatBitsToUint(D.b.w))) {
        gl_Position = CULL_POS;
        gl_PointSize = 1.0;
        v_k = trail_null();
        return;
    }
    gl_Position = px_to_clip(g.center);
    gl_PointSize = 2.0 * g.half_side + U.proj.w;
}
