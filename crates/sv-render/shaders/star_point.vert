#version 460
// Estrelas de chunk — caminho de PONTOS: 1 vértice por estrela (GpuStar, 16 bytes).
#include "common.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_packed;

struct PointDraw {
    vec4 a; // xyz = offset no meio do obturador, w = near_radius²
    vec4 b; // xyz = offset_now − offset_mid, w = bits de (first + bright_count)
};
layout(set = 0, binding = 1, std430) readonly buffer PointDraws {
    PointDraw d[];
} PD;

layout(location = 0) flat out StaticV v_k;

void main() {
    PointDraw D = PD.d[gl_DrawID];
    StaticStar s;
    // Estrela do prefixo brilhante que precisa do passe brilhante (grande, com PSF do instrumento ou
    // comprimida): quem desenha é star_bright. Fora do prefixo (bright_count subestimado) fica aqui
    // mesmo, só com o núcleo, limitada ao tamanho máximo de ponto.
    if (!eval_static_star(in_pos, in_packed, D.a, D.b, s) || (needs_bright(s.energy, s.half_side) && uint(gl_VertexIndex) < floatBitsToUint(D.b.w))) {
        gl_Position = CULL_POS;
        gl_PointSize = 1.0;
        v_k = static_null();
        return;
    }
    gl_Position = px_to_clip(s.center);
    gl_PointSize = 2.0 * s.half_side + U.proj.w;
    static_kernel(s.energy, s.center, v_k);
}
