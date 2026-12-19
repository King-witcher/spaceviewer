#version 460
#include "psf.glsl"

layout(location = 0) flat in TrailV v_k;
layout(location = 4) flat in FxV v_fx;
layout(location = 7) flat in vec4 v_disc;
layout(location = 8) flat in vec3 v_c;
layout(location = 9) flat in int v_part;
layout(location = 10) flat in vec4 v_psf;

layout(location = 0) out vec4 o_color;

layout(set = 0, binding = 5, std430) buffer FxCounters {
    uint compressed;
} FC;

void main() {
    bool tele = fx_mode() == 1;
    if (v_part != 0) {
        o_color = vec4(tele ? psf_spike_eval(gl_FragCoord.xy, v_fx) : fx_ray_eval(gl_FragCoord.xy, v_fx), 0.0);
        return;
    }
    if (v_fx.b.w > 0.0 && all(equal(floor(gl_FragCoord.xy), floor(v_fx.a.xy)))) {
        atomicAdd(FC.compressed, 1u);
    }
    vec3 rgb = trail_eval(gl_FragCoord.xy, v_k) + (tele ? psf_eval(gl_FragCoord.xy, v_fx, v_psf.rgb) : fx_glow_eval(gl_FragCoord.xy, v_fx));
    float alpha = 0.0;
    if (v_c.z > 0.0) {
        float rho = length(gl_FragCoord.xy - v_c.xy);
        float cov = disc_coverage(rho, v_disc.w);
        rgb += v_disc.rgb * (disc_limb(rho, v_disc.w, U.near.w) * cov);
        alpha = v_c.z * cov;
    }
    o_color = vec4(rgb, alpha);
}
