#version 460
// Luz não resolvida no alvo HDR (1º desenho do quadro, SEM blending: substitui o clear; as estrelas
// somam por cima): radiância do cubemap na
// direção do centro do pixel × exposure_scale × ângulo sólido do pixel. Projeção retilínea: o
// pixel em (x, y) px do centro óptico, com distância focal f px, subtende ω = f/r³ sr, r² =
// x² + y² + f² (= cos³θ/f²; o erro de avaliar no centro do pixel é O(1/f²), desprezível).
layout(set = 0, binding = 0) uniform samplerCube u_sky;

layout(push_constant) uniform Push {
    vec4 c0; // colunas da rotação câmera -> mundo (transposta de view)
    vec4 c1;
    vec4 c2;
    vec4 p;  // x = f (px), y = W/2, z = H/2, w = exposure_scale
} P;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 dc = vec3(gl_FragCoord.x - P.p.y, P.p.z - gl_FragCoord.y, -P.p.x);
    float ir = inversesqrt(dot(dc, dc));
    vec3 dw = mat3(P.c0.xyz, P.c1.xyz, P.c2.xyz) * (dc * ir);
    float omega = P.p.x * ir * ir * ir;
    o_color = vec4(textureLod(u_sky, dw, 0.0).rgb * (P.p.w * omega), 0.0);
}
