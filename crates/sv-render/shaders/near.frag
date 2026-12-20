#version 460
#include "psf.glsl"

layout(location = 0) flat in TrailV v_k;
layout(location = 4) flat in FxV v_fx;
layout(location = 7) flat in vec4 v_disc;
layout(location = 8) flat in vec4 v_c;
layout(location = 9) flat in int v_part;
layout(location = 10) flat in vec4 v_psf;

layout(location = 0) out vec4 o_color;

void main() {
    bool tele = fx_mode() == 1;
    // Máscara do disco resolvido no telescópio e no olho (psf_mask): (raio, meia-largura da borda, força).
    vec3 mk = vec3(v_disc.w, v_c.w, v_c.z);
    if (v_part != 0) {
        o_color = vec4(tele ? psf_spike_eval(gl_FragCoord.xy, v_fx, mk) : fx_ray_eval(gl_FragCoord.xy, v_fx), 0.0);
        return;
    }
    vec3 rgb = trail_eval(gl_FragCoord.xy, v_k);
    if (tele) {
        rgb += psf_eval(gl_FragCoord.xy, v_fx, v_psf.rgb, mk);
    } else {
        rgb += fx_glow_eval(gl_FragCoord.xy, v_fx);
        rgb += eye_eval(gl_FragCoord.xy, v_fx.a.xy, v_fx.a.zw, v_psf.rgb, v_fx.c.xy, mk);
    }
    float alpha = 0.0;
    if (v_c.z > 0.0) {
        float rho = length(gl_FragCoord.xy - v_c.xy);
        float cov = disc_coverage(rho, v_disc.w, v_c.w);
        rgb += v_disc.rgb * (disc_limb(rho, v_disc.w, U.near.w, v_c.w) * cov);
        alpha = v_c.z * cov;
    }
    o_color = vec4(rgb, alpha);
}
