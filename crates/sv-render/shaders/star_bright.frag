#version 460
// Fragment shader do passe brilhante (ver star_bright.vert, fx.glsl e psf.glsl).
#include "psf.glsl"

layout(location = 0) flat in TrailV v_k;
layout(location = 4) flat in FxV v_fx;
layout(location = 7) flat in int v_part;
layout(location = 8) flat in vec4 v_psf;

layout(location = 0) out vec4 o_color;

void main() {
    vec3 rgb;
    bool tele = fx_mode() == 1;
    if (v_part == 0) {
        rgb = trail_eval(gl_FragCoord.xy, v_k);
        if (tele) {
            rgb += psf_eval(gl_FragCoord.xy, v_fx, v_psf.rgb, vec3(0.0));
        } else {
            rgb += fx_glow_eval(gl_FragCoord.xy, v_fx);
            rgb += eye_eval(gl_FragCoord.xy, v_fx.a.xy, v_fx.a.zw, v_psf.rgb, v_fx.c.xy, vec3(0.0));
        }
    } else {
        rgb = tele ? psf_spike_eval(gl_FragCoord.xy, v_fx, vec3(0.0)) : fx_ray_eval(gl_FragCoord.xy, v_fx);
    }
    if (rgb.r == 0.0 && rgb.g == 0.0 && rgb.b == 0.0) {
        discard;
    }
    o_color = vec4(rgb, 0.0);
}
