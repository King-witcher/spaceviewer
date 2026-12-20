#version 460
// Luz não resolvida no alvo HDR (1º desenho do quadro, SEM blending: substitui o clear; as estrelas
// somam por cima): radiância na direção do centro do pixel × exposure_scale × ângulo sólido do
// pixel. Projeção retilínea: o pixel em (x, y) px do centro óptico, com distância focal f px,
// subtende ω = f/r³ sr, r² = x² + y² + f² (= cos³θ/f²; o erro de avaliar no centro do pixel é
// O(1/f²), desprezível).
// Radiância: mapa de detalhe alinhado à vista (texel ~1 px, ver src/sky.rs) onde ele cobre o
// pixel, com transição linear para o cubemap nos últimos PATCH_BLEND texels da borda; fora dele
// (ou sem mapa de detalhe), o cubemap.
layout(set = 0, binding = 0) uniform samplerCube u_sky;
layout(set = 0, binding = 1) uniform sampler2D u_patch;

// = PATCH_BLEND de src/sky.rs.
const float PATCH_BLEND = 16.0;

layout(push_constant) uniform Push {
    vec4 c0; // colunas da rotação câmera -> mundo (transposta de view)
    vec4 c1;
    vec4 c2;
    vec4 p;  // x = f (px), y = W/2, z = H/2, w = exposure_scale
    vec4 q0; // xyz: colunas da rotação câmera -> câmera do mapa de detalhe; q0.w, q1.w = 1/texels da
    vec4 q1; // imagem (o mapa usa o canto [0, z]×[0, w] dela: a prévia é menor)
    vec4 q2;
    vec4 q3; // x, y = 1/tangentes das meias-aberturas do mapa; z, w = texels usados (z = 0: sem mapa)
} P;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 dc = vec3(gl_FragCoord.x - P.p.y, P.p.z - gl_FragCoord.y, -P.p.x);
    float ir = inversesqrt(dot(dc, dc));
    float omega = P.p.x * ir * ir * ir;
    float wp = 0.0;
    vec2 tx = vec2(0.0);
    if (P.q3.z > 0.0) {
        vec3 pc = mat3(P.q0.xyz, P.q1.xyz, P.q2.xyz) * dc;
        if (pc.z < 0.0) {
            tx = (vec2(pc.x, -pc.y) / (-pc.z) * P.q3.xy * 0.5 + 0.5) * P.q3.zw;
            vec2 e = min(tx, P.q3.zw - tx) - 0.5; // texels até o último centro de texel
            wp = clamp(min(e.x, e.y) / PATCH_BLEND, 0.0, 1.0);
        }
    }
    vec3 L = vec3(0.0);
    if (wp > 0.0) {
        L = textureLod(u_patch, tx * vec2(P.q0.w, P.q1.w), 0.0).rgb * wp;
    }
    if (wp < 1.0) {
        vec3 dw = mat3(P.c0.xyz, P.c1.xyz, P.c2.xyz) * (dc * ir);
        L += textureLod(u_sky, dw, 0.0).rgb * (1.0 - wp);
    }
    o_color = vec4(L * (P.p.w * omega), 0.0);
}
