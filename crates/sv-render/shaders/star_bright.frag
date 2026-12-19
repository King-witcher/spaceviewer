#version 460
// Fragment shader do passe brilhante (ver star_bright.vert, fx.glsl e psf.glsl).
#include "psf.glsl"

layout(location = 0) flat in TrailV v_k;
layout(location = 4) flat in FxV v_fx;
layout(location = 7) flat in int v_part;
layout(location = 8) flat in vec4 v_psf;

layout(location = 0) out vec4 o_color;

// Contador de estrelas comprimidas neste quadro (lido pela CPU, RenderStats::compressed_stars):
// incrementado pelo único fragmento da parte 0 que contém o centro da estrela.
layout(set = 0, binding = 5, std430) buffer FxCounters {
    uint compressed;
} FC;

void main() {
    vec3 rgb;
    bool tele = fx_mode() == 1;
    if (v_part == 0) {
        if (v_fx.b.w > 0.0 && all(equal(floor(gl_FragCoord.xy), floor(v_fx.a.xy)))) {
            atomicAdd(FC.compressed, 1u);
        }
        rgb = trail_eval(gl_FragCoord.xy, v_k) + (tele ? psf_eval(gl_FragCoord.xy, v_fx, v_psf.rgb) : fx_glow_eval(gl_FragCoord.xy, v_fx));
    } else {
        rgb = tele ? psf_spike_eval(gl_FragCoord.xy, v_fx) : fx_ray_eval(gl_FragCoord.xy, v_fx);
    }
    if (rgb.r == 0.0 && rgb.g == 0.0 && rgb.b == 0.0) {
        discard;
    }
    o_color = vec4(rgb, 0.0);
}
