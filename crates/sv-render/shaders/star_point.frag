#version 460
#include "common.glsl"

layout(location = 0) flat in StaticV v_k;

layout(location = 0) out vec4 o_color;

void main() {
    o_color = vec4(static_eval(gl_FragCoord.xy, v_k), 0.0);
}
