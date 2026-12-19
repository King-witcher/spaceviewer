#version 460
// Estrelas de chunk — caminho de QUADS instanciados (strip de 4 vértices por estrela): draws
// inteiros com rastro longo (ou Tuning::force_quads). O prefixo brilhante que precisa do passe
// brilhante (needs_bright) é recusado aqui e desenhado por star_bright.
#include "common.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_packed;

struct QuadDraw {
    vec4 a; // xyz = offset_now,  w = near_radius²
    vec4 b; // xyz = offset_open, w = bits de (first + bright_count)
};
layout(set = 0, binding = 2, std430) readonly buffer QuadDraws {
    QuadDraw d[];
} QD;

layout(location = 0) flat out TrailV v_k;

void main() {
    QuadDraw D = QD.d[gl_DrawID];
    vec2 corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1)) * 2.0 - 1.0;
    TrailGeo g;
    TrailStar s;
    bool ok = eval_trail_star(in_pos, in_packed, D.a, D.b, s);
    if (ok) {
        trail_kernel(s.energy, s.px_open, s.px_now, g, v_k);
        ok = !(needs_bright(s.energy, g.half_side) && uint(gl_InstanceIndex) < floatBitsToUint(D.b.w));
    }
    if (!ok) {
        gl_Position = CULL_POS;
        v_k = trail_null();
        return;
    }
    vec2 perp = vec2(-g.dir.y, g.dir.x);
    gl_Position = px_to_clip(g.center + g.dir * (corner.x * (g.ext.x + QUAD_PAD)) + perp * (corner.y * (g.ext.y + QUAD_PAD)));
}
