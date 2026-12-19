// Mapas do céu centrados na câmera (ver src/sky.rs): campo de extinção A_V(direção, distância) e
// cubemap da luz não resolvida. Funções puras (sem UBO), usadas pelos compute shaders que montam
// os mapas e pelos vertex shaders das estrelas que amostram o campo.
#ifndef SV_SKY_GLSL
#define SV_SKY_GLSL

// 10^(−0.4·A) = exp2(−A·SKY_MAG_LOG2)
const float SKY_MAG_LOG2 = 1.3287712379549449;

// asinh sem o cancelamento de log(x + sqrt(x² + 1)) para x muito negativo.
float sky_asinh(float x) {
    float a = abs(x);
    return sign(x) * log(a + sqrt(a * a + 1.0));
}

// ---------------------------------------------------------------------------------------------
// Mapa octaédrico (eixo = polo galáctico +Z): direção unitária <-> e ∈ [−1, 1]². O hemisfério
// norte é o losango central, o plano galáctico é a borda do losango (contínua), e a costura fica
// na borda do quadrado (hemisfério sul). As texturas têm 1 texel de borda de cada lado com as
// direções do outro lado da costura (sky_oct_fold), então a filtragem bilinear não vê a costura.
// ---------------------------------------------------------------------------------------------
vec2 sky_sign2(vec2 v) {
    return vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

vec2 sky_oct_encode(vec3 d) {
    vec3 p = d / (abs(d.x) + abs(d.y) + abs(d.z));
    return p.z >= 0.0 ? p.xy : (1.0 - abs(p.yx)) * sky_sign2(p.xy);
}

vec3 sky_oct_decode(vec2 e) {
    vec3 v = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        v.xy = (1.0 - abs(v.yx)) * sky_sign2(v.xy);
    }
    return normalize(v);
}

// Leva um ponto do texel de borda (fora de [−1, 1]²) ao ponto equivalente do outro lado da
// costura: (1 + ε, y) ≡ (1 − ε, −y), idem em y.
vec2 sky_oct_fold(vec2 e) {
    if (abs(e.x) > 1.0) {
        e = vec2(sign(e.x) * 2.0 - e.x, -e.y);
    }
    if (abs(e.y) > 1.0) {
        e = vec2(-e.x, sign(e.y) * 2.0 - e.y);
    }
    return e;
}

// ---------------------------------------------------------------------------------------------
// Campo de extinção: textura 3D (N + 2)² × K; texel (i, j, k) = A_V acumulada da câmera do campo
// até a coordenada de profundidade w_k = k·W_max/(K − 1) na direção do texel (i, j). Coordenada de
// profundidade (monótona em s ao longo de qualquer raio):
//   w(s) = ln(1 + s/s0) + β·|asinh(ẑ_f/H) − asinh(ẑ(s)/H)|,   z(s) = z_f + s·d_z (z de mundo),
//   ẑ = clamp(z, −Z_c, Z_c)
// O 1º termo dá fatias log-espaçadas a partir da câmera; o 2º adensa as fatias onde o raio
// atravessa o plano galáctico (a poeira tem escala de altura ~100 pc): de fora da galáxia o
// disco inteiro cai em poucos kpc de raio, e é ali que A_V muda. Depende só de s e do z de
// mundo do ponto, então fatias de mesmo w em direções vizinhas estão na mesma altura.
//   P0 = (asinh(ẑ_f/H), 1/H, 1/s0, β)        P1 = (z_f, 1/W_max, K, N)
// ---------------------------------------------------------------------------------------------
// Integração do campo: onde a poeira suave passa de SKY_FIELD_DENS_MIN (A_V/pc; ~1/500 da do Sol)
// o passo não passa de SKY_FIELD_DS_NOISE + SKY_FIELD_DS_REL·s pc, para resolver o ruído da poeira
// (giroides com comprimento de onda lateral mínimo ~114 pc; o vertical já é resolvido pelo termo
// asinh de w). O termo ∝ s limita o custo dos raios no plano (~200 passos em vez de ~1300); longe,
// a fatia (Δs ≈ 0.12·s) já não resolve o ruído mesmo.
const float SKY_FIELD_DS_NOISE = 32.0;
const float SKY_FIELD_DS_REL = 0.015;
const float SKY_FIELD_DENS_MIN = 2e-6;

// O termo de altura usa z limitado a ±SKY_FIELD_ZC (= FIELD_ZC em src/sky.rs): acima disso não há
// poeira e as fatias não são gastas ali.
const float SKY_FIELD_ZC = 2000.0;

float sky_field_w(float s, float z, vec4 P0) {
    return log(1.0 + s * P0.z) + P0.w * abs(P0.x - sky_asinh(clamp(z, -SKY_FIELD_ZC, SKY_FIELD_ZC) * P0.y));
}

// dw/ds ao longo de um raio com componente z da direção `dz`.
float sky_field_dwds(float s, float z, float dz, vec4 P0) {
    float zh = z * P0.y;
    float hz = abs(z) < SKY_FIELD_ZC ? P0.w * abs(dz) * P0.y * inversesqrt(1.0 + zh * zh) : 0.0;
    return P0.z / (1.0 + s * P0.z) + hz;
}

// Coordenada de textura do campo para o ponto `rel` (mundo, relativo à câmera do campo).
vec3 sky_field_uvw(vec3 rel, vec4 P0, vec4 P1) {
    float s = length(rel);
    vec2 e = sky_oct_encode(rel / max(s, 1e-30));
    float N = P1.w;
    float K = P1.z;
    vec2 uv = ((e * 0.5 + 0.5) * N + 1.0) / (N + 2.0);
    float t = clamp(sky_field_w(s, P1.x + rel.z, P0) * P1.y, 0.0, 1.0);
    return vec3(uv, (t * (K - 1.0) + 0.5) / K);
}

// ---------------------------------------------------------------------------------------------
// Cubemap (convenção de faces do Vulkan): direção do ponto (sc, tc) ∈ [−1, 1]² da face.
// ---------------------------------------------------------------------------------------------
vec3 sky_cube_dir(uint face, vec2 st) {
    float sc = st.x;
    float tc = st.y;
    vec3 d;
    if (face == 0u) {
        d = vec3(1.0, -tc, -sc);
    } else if (face == 1u) {
        d = vec3(-1.0, -tc, sc);
    } else if (face == 2u) {
        d = vec3(sc, 1.0, tc);
    } else if (face == 3u) {
        d = vec3(sc, -1.0, -tc);
    } else if (face == 4u) {
        d = vec3(sc, -tc, 1.0);
    } else {
        d = vec3(-sc, -tc, -1.0);
    }
    return normalize(d);
}

uint sky_hash(uint v) {
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

#endif
