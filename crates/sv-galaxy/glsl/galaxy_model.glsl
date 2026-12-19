// galaxy_model.glsl — espelho em f32 de crates/sv-galaxy/src/model.rs (densidade estelar por
// população e poeira da Via Láctea, em forma fechada). Trecho para ser incluído num shader
// (sem #version). Todos os símbolos têm prefixo GM_/gm_.
//
// Referencial de mundo: parsecs, centro galáctico na origem, disco no plano XY, Sol em
// (-8178, 0, 20.8). As constantes abaixo são AS MESMAS de model.rs; o teste `glsl_constants_match`
// compara cada `const float GM_*` com o valor do lado Rust (inclusive as normalizações derivadas).
//
// Populações: 0 disco fino jovem, 1 fino intermediário, 2 fino velho, 3 disco espesso, 4 bojo/barra,
// 5 halo. Densidades em estrelas/pc³; poeira em mag(V)/pc.

const int GM_N_POP = 6;

const float GM_R0 = 8178.0;
const float GM_THIN_RD = 2600.0;
const float GM_THICK_RD = 2000.0;
const float GM_DISK_HZ_0 = 65.0;
const float GM_DISK_HZ_1 = 150.0;
const float GM_DISK_HZ_2 = 300.0;
const float GM_DISK_HZ_3 = 900.0;
const float GM_THIN_HOLE_0 = 0.92;
const float GM_THIN_HOLE_1 = 0.75;
const float GM_THIN_HOLE_2 = 0.0;
const float GM_R_HOLE = 3000.0;

const float GM_ARM_INV_TAN_PITCH = 4.401408450704225;
const float GM_ARM_PHI0 = 0.6846;
const float GM_ARM_AMP_0 = 0.93;
const float GM_ARM_AMP_1 = 0.35;
const float GM_ARM_AMP_2 = 0.12;
const float GM_ARM_INV_MEAN_0 = 3.2;
const float GM_ARM_INV_MEAN_1 = 2.6666666666666665;
const float GM_ARM_INV_MEAN_2 = 2.0;
const float GM_ARM_R_IN0 = 2800.0;
const float GM_ARM_R_IN1 = 4300.0;
const float GM_ARM_R_OUT0 = 14000.0;
const float GM_ARM_R_OUT1 = 19000.0;
const float GM_LOCAL_ARM_R = 8400.0;
const float GM_LOCAL_ARM_INV_TAN = 4.914004914004914;
const float GM_LOCAL_ARM_SIN = 0.1994;
const float GM_LOCAL_ARM_W = 320.0;
const float GM_LOCAL_ARM_PHI_C = -0.05;
const float GM_LOCAL_ARM_PHI_SIG = 0.33;
const float GM_LOCAL_ARM_AMP_0 = 1.2;
const float GM_LOCAL_ARM_AMP_1 = 0.25;
const float GM_LOCAL_ARM_AMP_2 = 0.05;

const float GM_BULGE_X0 = 1500.0;
const float GM_BULGE_Y0 = 600.0;
const float GM_BULGE_Z0 = 420.0;
const float GM_BAR_COS = 0.8910065241883679;
const float GM_BAR_SIN = -0.4539904997395468;

const float GM_HALO_Q = 0.65;
const float GM_HALO_RC = 1000.0;

const float GM_DUST_RD = 3000.0;
const float GM_DUST_HZ = 100.0;
const float GM_DUST_R_FLARE = 8000.0;
const float GM_DUST_HOLE = 0.6;
const float GM_DUST_R_HOLE = 3000.0;
const float GM_DUST_NUC_AV = 0.16;
const float GM_DUST_NUC_R = 250.0;
const float GM_DUST_ARM_AMP = 0.4;
const float GM_DUST_ARM_DPSI = 0.06;
const float GM_DUST_ARM_WOB_0 = 0.12;
const float GM_DUST_ARM_WOB_1 = 0.07;
const float GM_DUST_ARM_FRAG = 0.45;
const float GM_DUST_LOCAL_AMP = 0.5;
// Ruído da poeira (ver dust_noise em model.rs): fBm de ruído de gradiente+valor sobre hash inteiro,
// não periódico, num domínio cisalhado em espiral.
const int GM_DUST_NOISE_OCT = 3;
const float GM_DUST_NOISE_SCALE = 0.0033333333333333335;
const float GM_DUST_NOISE_ZSTRETCH = 2.5;
const float GM_DUST_NOISE_LACUN = 2.07;
const float GM_DUST_NOISE_GAIN = 0.55;
const float GM_DUST_NOISE_VAL = 0.6;
const float GM_DUST_NOISE_WIND = 1.0;
const float GM_DUST_NOISE_WIND_R = 1500.0;
const float GM_DUST_NOISE_ROT_0 = 0.5208747514910537;
const float GM_DUST_NOISE_ROT_1 = -0.7037773359840954;
const float GM_DUST_NOISE_ROT_2 = -0.4831013916500994;
const float GM_DUST_NOISE_ROT_3 = 0.16580516898608355;
const float GM_DUST_NOISE_ROT_4 = 0.6385685884691849;
const float GM_DUST_NOISE_ROT_5 = -0.7514910536779325;
const float GM_DUST_NOISE_ROT_6 = 0.8373757455268389;
const float GM_DUST_NOISE_ROT_7 = 0.3113320079522863;
const float GM_DUST_NOISE_ROT_8 = 0.4493041749502983;
const float GM_DUST_NOISE_OFS_0 = 37.21;
const float GM_DUST_NOISE_OFS_1 = -11.73;
const float GM_DUST_NOISE_OFS_2 = 23.57;
const float GM_DUST_NOISE_AMP = 2.755;
const float GM_DUST_NOISE_S = 0.85;
const float GM_DUST_NOISE_NORM = 1.43;

// Normalizações derivadas (Model::new em model.rs): densidade no plano em R0 (média azimutal) de
// cada população de disco, densidade central do bojo, coeficiente do halo, A_V/pc da poeira em R0.
const float GM_N_DISK_0 = 2.81704162510077e-3;
const float GM_N_DISK_1 = 3.345671658453013e-2;
const float GM_N_DISK_2 = 7.233884666925434e-2;
const float GM_N_DISK_3 = 1.0233802421460837e-2;
const float GM_N_BULGE = 4.09992256660353;
const float GM_N_HALO = 2.796337259331317e8;
const float GM_DUST_A0 = 9.419776898318526e-4;

const float GM_PI = 3.14159265358979;

// Nuvens escuras próximas (model.rs: DUST_CLOUDS / CloudW): centro C (mundo, pc), eixo longo A e
// linha de visada V unitários, k = 1/(2σ²) longo, curto e de profundidade, amplitude (A_V/pc).
const float GM_CLOUD_0_CX = -7.979905318017982e3;
const float GM_CLOUD_0_CY = 1.1437001796735142e2;
const float GM_CLOUD_0_CZ = 4.48415465515603e1;
const float GM_CLOUD_0_AX = -5.063923272218335e-1;
const float GM_CLOUD_0_AY = 8.229893252133239e-1;
const float GM_CLOUD_0_AZ = 2.5740120729276555e-1;
const float GM_CLOUD_0_VX = 8.612812260087742e-1;
const float GM_CLOUD_0_VY = 4.972609476841366e-1;
const float GM_CLOUD_0_VZ = 1.0452846326765347e-1;
const float GM_CLOUD_0_KD = 4.0816326530612246e-4;
const float GM_CLOUD_0_KL = 4.0816326530612246e-4;
const float GM_CLOUD_0_KS = 6.172839506172839e-3;
const float GM_CLOUD_0_AMP = 4.3313733300726985e-2;
const float GM_CLOUD_1_CX = -7.985171388508885e3;
const float GM_CLOUD_1_CY = 6.724732848999025e2;
const float GM_CLOUD_1_CZ = 4.522964769175068e1;
const float GM_CLOUD_1_AX = -9.612616959383189e-1;
const float GM_CLOUD_1_AY = 2.7563735581699916e-1;
const float GM_CLOUD_1_AZ = 0.0;
const float GM_CLOUD_1_VX = 2.754694449873076e-1;
const float GM_CLOUD_1_VY = 9.606761212855751e-1;
const float GM_CLOUD_1_VZ = 3.489949670250097e-2;
const float GM_CLOUD_1_KD = 5e-5;
const float GM_CLOUD_1_KL = 5e-5;
const float GM_CLOUD_1_KS = 1.0330578512396695e-3;
const float GM_CLOUD_1_AMP = 5.1862496452186255e-3;
const float GM_CLOUD_2_CX = -8.040475330653124e3;
const float GM_CLOUD_2_CY = -6.004456736865996e0;
const float GM_CLOUD_2_CZ = 4.6312973568900645e1;
const float GM_CLOUD_2_AX = 1.741555758569339e-1;
const float GM_CLOUD_2_AY = 5.66519077457299e-1;
const float GM_CLOUD_2_AZ = -8.054352675881971e-1;
const float GM_CLOUD_2_VX = 9.823190667634029e-1;
const float GM_CLOUD_2_VY = -4.288897669189997e-2;
const float GM_CLOUD_2_VZ = 1.8223552549214747e-1;
const float GM_CLOUD_2_KD = 2.2222222222222222e-3;
const float GM_CLOUD_2_KL = 3.472222222222222e-3;
const float GM_CLOUD_2_KS = 2.4691358024691357e-2;
const float GM_CLOUD_2_AMP = 1.7287498817395416e-1;
const float GM_CLOUD_3_CX = -8.085307266219012e3;
const float GM_CLOUD_3_CY = -1.542666149946778e2;
const float GM_CLOUD_3_CZ = 1.765856684128897e1;
const float GM_CLOUD_3_AX = 8.571673007021123e-1;
const float GM_CLOUD_3_AY = 5.150380749100542e-1;
const float GM_CLOUD_3_AZ = 0.0;
const float GM_CLOUD_3_VX = 5.149596321166025e-1;
const float GM_CLOUD_3_VY = -8.570367499704323e-1;
const float GM_CLOUD_3_VZ = -1.745240643728351e-2;
const float GM_CLOUD_3_KD = 2.2222222222222222e-3;
const float GM_CLOUD_3_KL = 7.8125e-3;
const float GM_CLOUD_3_KS = 1.3888888888888888e-2;
const float GM_CLOUD_3_AMP = 1.5957691216057307e-1;

// Termos de braço comuns a estrelas e poeira: x = cos²(2ψ) dos 4 braços principais,
// y = envelope radial (0..1), z = crista do Braço Local (0..1).
vec3 gm_arm_terms(vec2 xy, float r, float dpsi) {
    float rr = max(r, 1.0);
    float phi = (r > 1.0) ? atan(xy.y, xy.x) : 0.0;
    float psi = phi - log(rr / GM_R0) * GM_ARM_INV_TAN_PITCH - GM_ARM_PHI0 + dpsi;
    float c = cos(2.0 * psi);
    float env = smoothstep(GM_ARM_R_IN0, GM_ARM_R_IN1, r) * (1.0 - smoothstep(GM_ARM_R_OUT0, GM_ARM_R_OUT1, r));
    // azimute relativo ao do Sol (φ = π), em (−π, π]
    float dphi = (phi > 0.0) ? phi - GM_PI : phi + GM_PI;
    float delta = dphi - log(rr / GM_LOCAL_ARM_R) * GM_LOCAL_ARM_INV_TAN;
    float d = rr * delta * GM_LOCAL_ARM_SIN / GM_LOCAL_ARM_W;
    float a = (dphi - GM_LOCAL_ARM_PHI_C) / GM_LOCAL_ARM_PHI_SIG;
    float local = exp(-0.5 * (d * d + a * a));
    return vec3(c * c, env, local);
}

// Densidade no plano z = 0 das 4 populações de disco em (x, y).
vec4 gm_disk_surface(vec2 xy) {
    float r2 = dot(xy, xy);
    float r = sqrt(r2);
    vec3 t = gm_arm_terms(xy, r, 0.0);
    float er = exp(-(r - GM_R0) / GM_THIN_RD);
    float hole = exp(-r2 / (GM_R_HOLE * GM_R_HOLE));
    float c2 = t.x;
    vec3 shape = vec3(c2 * c2 * c2, c2 * c2, c2);
    vec3 amp = vec3(GM_ARM_AMP_0, GM_ARM_AMP_1, GM_ARM_AMP_2) * t.y;
    vec3 f = vec3(1.0) - amp
        + amp * shape * vec3(GM_ARM_INV_MEAN_0, GM_ARM_INV_MEAN_1, GM_ARM_INV_MEAN_2)
        + vec3(GM_LOCAL_ARM_AMP_0, GM_LOCAL_ARM_AMP_1, GM_LOCAL_ARM_AMP_2) * t.z;
    vec3 thin = vec3(GM_N_DISK_0, GM_N_DISK_1, GM_N_DISK_2) * er
        * (vec3(1.0) - vec3(GM_THIN_HOLE_0, GM_THIN_HOLE_1, GM_THIN_HOLE_2) * hole) * f;
    float thick = GM_N_DISK_3 * exp(-(r - GM_R0) / GM_THICK_RD);
    return vec4(thin, thick);
}

// Densidade das 4 populações de disco (fino jovem, intermediário, velho, espesso).
vec4 gm_density_disk(vec3 p) {
    float z = abs(p.z);
    return gm_disk_surface(p.xy)
        * exp(-z * vec4(1.0 / GM_DISK_HZ_0, 1.0 / GM_DISK_HZ_1, 1.0 / GM_DISK_HZ_2, 1.0 / GM_DISK_HZ_3));
}

// Bojo/barra triaxial (Dwek et al. 1995, G2).
float gm_density_bulge(vec3 p) {
    float xb = p.x * GM_BAR_COS + p.y * GM_BAR_SIN;
    float yb = p.y * GM_BAR_COS - p.x * GM_BAR_SIN;
    float a = xb / GM_BULGE_X0;
    float b = yb / GM_BULGE_Y0;
    float c = p.z / GM_BULGE_Z0;
    float s2 = a * a + b * b;
    float c2 = c * c;
    return GM_N_BULGE * exp(-0.5 * sqrt(s2 * s2 + c2 * c2));
}

// Halo estelar achatado, ρ ∝ (r_q² + r_c²)^(−3/2).
float gm_density_halo(vec3 p) {
    float zq = p.z / GM_HALO_Q;
    float m2 = dot(p.xy, p.xy) + zq * zq + GM_HALO_RC * GM_HALO_RC;
    return GM_N_HALO / (m2 * sqrt(m2));
}

// Densidade estelar (estrelas/pc³) de cada população.
void gm_density(vec3 p, out float rho[GM_N_POP]) {
    vec4 d = gm_density_disk(p);
    rho[0] = d.x;
    rho[1] = d.y;
    rho[2] = d.z;
    rho[3] = d.w;
    rho[4] = gm_density_bulge(p);
    rho[5] = gm_density_halo(p);
}

// Poeira sem o ruído no plano z = 0 (A_V/pc, .x) e escala de altura local com flare (pc, .y):
// a poeira suave em (x, y, z) é .x · exp(−|z|/.y).
vec2 gm_dust_plane(vec2 xy) {
    float r2 = dot(xy, xy);
    float r = sqrt(r2);
    // braços da poeira menos regulares que os das estrelas: pitch ondulado e contraste variável
    // ao longo de cada braço (harmônicos inteiros em φ, contínuos na costura ±π)
    float phi = r > 1.0 ? atan(xy.y, xy.x) : 0.0;
    float lx = log(max(r, 1.0) * (1.0 / GM_R0));
    float wob = GM_DUST_ARM_WOB_0 * sin(3.0 * phi + 9.0 * lx + 0.7) + GM_DUST_ARM_WOB_1 * sin(7.0 * phi - 13.0 * lx + 2.1);
    float frag = 1.0 + GM_DUST_ARM_FRAG * sin(3.0 * phi - 11.0 * lx + 1.3);
    vec3 t = gm_arm_terms(xy, r, GM_DUST_ARM_DPSI + wob);
    float a = GM_DUST_ARM_AMP * t.y * frag;
    float c6 = t.x * t.x * t.x;
    float arm = 1.0 - a + a * c6 * GM_ARM_INV_MEAN_0 + GM_DUST_LOCAL_AMP * t.z;
    float hole = 1.0 - GM_DUST_HOLE * exp(-r2 / (GM_DUST_R_HOLE * GM_DUST_R_HOLE));
    float disk = GM_DUST_A0 * exp(-(r - GM_R0) / GM_DUST_RD) * hole * arm;
    float nuc = GM_DUST_NUC_AV * exp(-r2 / (GM_DUST_NUC_R * GM_DUST_NUC_R));
    return vec2(disk + nuc, GM_DUST_HZ * exp((r - GM_R0) / GM_DUST_R_FLARE));
}

// Uma nuvem: elipsoide gaussiano com eixo longo `ax` no céu e eixo de profundidade `vw` (linha de
// visada do Sol ao centro) (A_V/pc).
float gm_dust_cloud(vec3 p, vec3 c, vec3 ax, vec3 vw, float kl, float ks, float kd, float amp) {
    vec3 d = p - c;
    float t = dot(d, ax);
    float u = dot(d, vw);
    return amp * exp(-(dot(d, d) - t * t - u * u) * ks - t * t * kl - u * u * kd);
}

// Nuvens escuras próximas (A_V/pc, sem o ruído).
float gm_dust_clouds(vec3 p) {
    float s = 0.0;    s += gm_dust_cloud(p, vec3(GM_CLOUD_0_CX, GM_CLOUD_0_CY, GM_CLOUD_0_CZ), vec3(GM_CLOUD_0_AX, GM_CLOUD_0_AY, GM_CLOUD_0_AZ),
                          vec3(GM_CLOUD_0_VX, GM_CLOUD_0_VY, GM_CLOUD_0_VZ), GM_CLOUD_0_KL, GM_CLOUD_0_KS, GM_CLOUD_0_KD, GM_CLOUD_0_AMP);
    s += gm_dust_cloud(p, vec3(GM_CLOUD_1_CX, GM_CLOUD_1_CY, GM_CLOUD_1_CZ), vec3(GM_CLOUD_1_AX, GM_CLOUD_1_AY, GM_CLOUD_1_AZ),
                          vec3(GM_CLOUD_1_VX, GM_CLOUD_1_VY, GM_CLOUD_1_VZ), GM_CLOUD_1_KL, GM_CLOUD_1_KS, GM_CLOUD_1_KD, GM_CLOUD_1_AMP);
    s += gm_dust_cloud(p, vec3(GM_CLOUD_2_CX, GM_CLOUD_2_CY, GM_CLOUD_2_CZ), vec3(GM_CLOUD_2_AX, GM_CLOUD_2_AY, GM_CLOUD_2_AZ),
                          vec3(GM_CLOUD_2_VX, GM_CLOUD_2_VY, GM_CLOUD_2_VZ), GM_CLOUD_2_KL, GM_CLOUD_2_KS, GM_CLOUD_2_KD, GM_CLOUD_2_AMP);
    s += gm_dust_cloud(p, vec3(GM_CLOUD_3_CX, GM_CLOUD_3_CY, GM_CLOUD_3_CZ), vec3(GM_CLOUD_3_AX, GM_CLOUD_3_AY, GM_CLOUD_3_AZ),
                          vec3(GM_CLOUD_3_VX, GM_CLOUD_3_VY, GM_CLOUD_3_VZ), GM_CLOUD_3_KL, GM_CLOUD_3_KS, GM_CLOUD_3_KD, GM_CLOUD_3_AMP);
    return s;
}

// Poeira sem o ruído (A_V/pc): disco + nuvens.
float gm_dust_smooth(vec3 p) {
    vec2 d = gm_dust_plane(p.xy);
    return d.x * exp(-abs(p.z) / d.y) + gm_dust_clouds(p);
}

// Hash de um vértice da grade do ruído, já com os produtos por eixo (hx = uint(ix)·0x8da6b343 etc.):
// finalizador "lowbias32". Mesmos bits que noise_hash em model.rs (aritmética de uint com estouro).
uint gm_noise_mix(uint h) {
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

// Contribuição de um vértice: VAL·valor + gradiente·(posição relativa ao vértice).
float gm_noise_corner(uint h, vec3 d) {
    h = gm_noise_mix(h);
    vec3 g = vec3(uvec3(h, h >> 10u, h >> 20u) & uvec3(1023u)) * (2.0 / 1023.0) - 1.0;
    float val = float((h * 0x9e3779b1u) >> 8u) * (2.0 / 16777215.0) - 1.0;
    return GM_DUST_NOISE_VAL * val + dot(g, d);
}

// Uma oitava de ruído de gradiente+valor (grad_value_noise em model.rs), interpolação quíntica.
float gm_grad_value_noise(vec3 q) {
    vec3 fl = floor(q);
    vec3 f = q - fl;
    const uvec3 K = uvec3(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
    uvec3 h0 = uvec3(ivec3(fl)) * K;   // produtos por eixo nos vértices 0 e 1
    uvec3 h1 = h0 + K;
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec3 g = f - 1.0;
    float c000 = gm_noise_corner(h0.x ^ h0.y ^ h0.z, f);
    float c100 = gm_noise_corner(h1.x ^ h0.y ^ h0.z, vec3(g.x, f.y, f.z));
    float c010 = gm_noise_corner(h0.x ^ h1.y ^ h0.z, vec3(f.x, g.y, f.z));
    float c110 = gm_noise_corner(h1.x ^ h1.y ^ h0.z, vec3(g.x, g.y, f.z));
    float c001 = gm_noise_corner(h0.x ^ h0.y ^ h1.z, vec3(f.x, f.y, g.z));
    float c101 = gm_noise_corner(h1.x ^ h0.y ^ h1.z, vec3(g.x, f.y, g.z));
    float c011 = gm_noise_corner(h0.x ^ h1.y ^ h1.z, vec3(f.x, g.y, g.z));
    float c111 = gm_noise_corner(h1.x ^ h1.y ^ h1.z, g);
    vec4 x = mix(vec4(c000, c010, c001, c011), vec4(c100, c110, c101, c111), u.x);
    vec2 y = mix(x.xz, x.yw, u.y);
    return mix(y.x, y.y, u.z);
}

// Ruído determinístico da poeira, ~N(0, 1): fBm não periódico de GM_DUST_NOISE_OCT oitavas
// (rotação 3D e deslocamento entre oitavas) no domínio cisalhado em espiral — o domínio gira de
// −WIND·ln(max(R, WIND_R)/R0) em torno de z, o que estica cada estrutura ao longo de uma espiral
// de pitch ~45° (penas/esporões de poeira).
// Custo: por oitava 8 hashes inteiros (~9 ops cada) + 8 gradientes/valores (~12) + interpolação
// (~30) ≈ 250 ops escalares, quase tudo ALU inteira/FMA (sem transcendentais); ~750 por chamada (3 oitavas)
// mais log+sin+cos do cisalhamento. O giroide anterior custava ~24 sin/cos + ~100 ALU. No laço
// da luz não resolvida só é avaliado nos passos com poeira apreciável (dav > 1e-5 mag).
float gm_dust_noise(vec3 p) {
    float r = length(p.xy);
    float th = -GM_DUST_NOISE_WIND * log(max(r, GM_DUST_NOISE_WIND_R) * (1.0 / GM_R0));
    float s = sin(th);
    float c = cos(th);
    vec3 q = vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z * GM_DUST_NOISE_ZSTRETCH) * GM_DUST_NOISE_SCALE;
    const mat3 rot = mat3(GM_DUST_NOISE_ROT_0, GM_DUST_NOISE_ROT_3, GM_DUST_NOISE_ROT_6,    // colunas
                          GM_DUST_NOISE_ROT_1, GM_DUST_NOISE_ROT_4, GM_DUST_NOISE_ROT_7,
                          GM_DUST_NOISE_ROT_2, GM_DUST_NOISE_ROT_5, GM_DUST_NOISE_ROT_8);
    const vec3 ofs = vec3(GM_DUST_NOISE_OFS_0, GM_DUST_NOISE_OFS_1, GM_DUST_NOISE_OFS_2);
    float n = 0.0;
    float amp = 1.0;
    for (int i = 0; i < GM_DUST_NOISE_OCT; i++) {
        n += amp * gm_grad_value_noise(q);
        q = (rot * q) * GM_DUST_NOISE_LACUN + ofs;
        amp *= GM_DUST_NOISE_GAIN;
    }
    return n * GM_DUST_NOISE_AMP;
}

// Extinção diferencial na banda V (mag/pc).
float gm_dust_av_per_pc(vec3 p) {
    float s = gm_dust_smooth(p);
    if (s < 1e-12) {
        return s;
    }
    return s * exp(GM_DUST_NOISE_S * gm_dust_noise(p)) * (1.0 / GM_DUST_NOISE_NORM);
}

// ---------------------------------------------------------------------------------------------
// LUZ NÃO RESOLVIDA — espelho de crates/sv-galaxy/src/unresolved.rs
// (`Galaxy::unresolved_radiance_fast` é a transliteração em f64 deste laço; a referência
// convergida é `Galaxy::unresolved_radiance`.)
//
// Regra de corte: uma estrela é desenhada individualmente se e só se V aparente (com extinção,
// se a poeira estiver ligada) ≤ m_lim; o resto é integrado aqui:
//   I_c = 1/(4π) ∫ ds Σ_pop ρ_pop(x) · Λ_pop,c(M_corte(s)) · T_c(s)        [L☉V · pc⁻² · sr⁻¹]
//   M_corte(s) = m_lim − 5·log10(s/10) − A_V(s),   T_c(s) = 10^(−0.4·k_c·A_V(s))
// Energia do pixel = I · exposure_scale(m_white) · ângulo sólido do pixel.
//
// Textura `faint` (Galaxy::faint_rgb_table): largura GM_FAINT_N (colunas de M_V, passo
// GM_FAINT_MV_STEP a partir de GM_FAINT_MV_MIN), altura GM_N_POP (uma linha por população),
// RGBA float, filtro LINEAR, CLAMP_TO_EDGE. rgb = luminosidade por estrela (já colorida, sRGB
// linear) das estrelas mais fracas que o M_V da coluna; a = a mesma em V. A coluna 0 tem toda a
// luz e a última vale 0, então o CLAMP_TO_EDGE resolve as duas pontas.
// ---------------------------------------------------------------------------------------------

// Razões de extinção por canal sRGB linear, k_c = A_c/A_V: lei CCM89 com R_V = 3.1 nos
// comprimentos de onda dominantes dos primários sRGB (611.4, 549.1 e 464.3 nm).
const float GM_EXT_K_R = 0.8880589904987176;
const float GM_EXT_K_G = 1.0007357031449746;
const float GM_EXT_K_B = 1.2368363516881733;

const float GM_FAINT_MV_MIN = -12.0;
const float GM_FAINT_MV_STEP = 0.125;
const float GM_FAINT_N = 297.0;
// Meia aresta do cubo raiz: as estrelas (e a poeira contada aqui) só existem dentro dele.
const float GM_ROOT_HALF = 32768.0;
// Passo adaptativo (k = step_scale):
//   ds = k · min(EPS_S·max(s + S0, |z| − Z1), EPS_Z·(|z| + H0)/|rd.z|, EPS_C·(|x| + RC0))
// 1º termo: passos log-espaçados a partir da câmera (a tabela é função de log s; vistas de dentro,
// as estruturas têm escala ∝ distância; solto quando a câmera está no halo, |z| > Z1). 2º: afina
// ao chegar ao plano do disco (quem vem de fora cruza o disco com passos de ~100 pc, não ~1 kpc).
// 3º: afina junto ao centro galáctico (bojo, escala de ~400 pc).
const float GM_RAY_S0 = 24.0;
const float GM_RAY_H0 = 150.0;
const float GM_RAY_RC0 = 400.0;
const float GM_RAY_Z1 = 3000.0;
const float GM_RAY_EPS_S = 0.12;
const float GM_RAY_EPS_Z = 0.5;
const float GM_RAY_EPS_C = 0.25;

// Média de exp(−|z|/h) no segmento z_a→z_b, dados e_a = exp(−|z_a|/h) e e_b = exp(−|z_b|/h):
// exata, inclusive quando o segmento cruza o plano. É o que permite atravessar um disco de 65 pc
// de escala com passos de 1 kpc sem erro nem aliasing. Sem ramificações (só seleções).
vec4 gm_zavg(float za, float zb, vec4 ea, vec4 eb, vec4 h) {
    float dz = abs(zb - za);
    vec4 num = (za * zb < 0.0) ? (vec4(2.0) - ea - eb) : abs(ea - eb);
    vec4 exact = h * num / max(dz, 1e-20);
    // segmento quase horizontal: a média dos extremos evita o cancelamento em f32
    return mix(0.5 * (ea + eb), exact, greaterThan(vec4(dz), 0.02 * h));
}

float gm_zavg1(float za, float zb, float ea, float eb, float h) {
    float dz = abs(zb - za);
    float num = (za * zb < 0.0) ? (2.0 - ea - eb) : abs(ea - eb);
    return (dz > 0.02 * h) ? h * num / dz : 0.5 * (ea + eb);
}

// Radiância não resolvida (sRGB linear) ao longo do raio ro + s·rd (rd unitário).
//   m_lim      : magnitude limite das estrelas desenhadas (muito negativo = toda a luz)
//   dust       : liga a extinção (corte pela magnitude extinta + atenuação por canal)
//   step_scale : escala do passo adaptativo (1 = padrão, ~65 passos de dentro da galáxia e ~30 de
//                fora; 0.5 = o dobro de passos). Erro × passos: ver o relatório do crate.
//   max_steps  : teto de iterações. Se não bastar, os passos que restam crescem na razão
//                geométrica que chega exatamente ao fim do raio (não se perde luz; o erro cresce
//                com suavidade em vez de um último passo gigante com uma amostra só)
//   jitter     : posição do ponto de amostragem dentro do passo, em [0, 1); 0.5 = ponto médio.
//                Um valor por pixel/quadro (ruído azul) troca o erro sistemático por ruído.
vec3 gm_unresolved_radiance(vec3 ro, vec3 rd, float m_lim, bool dust, sampler2D faint, float step_scale, int max_steps, float jitter) {
    // recorte ao cubo raiz
    vec3 inv = 1.0 / mix(rd, vec3(1e-20), lessThan(abs(rd), vec3(1e-20)));
    vec3 t0 = (vec3(-GM_ROOT_HALF) - ro) * inv;
    vec3 t1 = (vec3(GM_ROOT_HALF) - ro) * inv;
    vec3 tn = min(t0, t1);
    vec3 tf = max(t0, t1);
    float s = max(max(tn.x, tn.y), max(tn.z, 0.0));
    float s_out = min(min(tf.x, tf.y), tf.z);
    if (s_out <= s) {
        return vec3(0.0);
    }
    const vec4 inv_hz = vec4(1.0 / GM_DISK_HZ_0, 1.0 / GM_DISK_HZ_1, 1.0 / GM_DISK_HZ_2, 1.0 / GM_DISK_HZ_3);
    const vec4 hz = vec4(GM_DISK_HZ_0, GM_DISK_HZ_1, GM_DISK_HZ_2, GM_DISK_HZ_3);
    const vec3 ext_k = vec3(GM_EXT_K_R, GM_EXT_K_G, GM_EXT_K_B) * 0.921034037;  // mag → τ
    float eps_s = GM_RAY_EPS_S * step_scale;
    float eps_z = min(GM_RAY_EPS_Z * step_scale, 0.9) / max(abs(rd.z), 1e-6);
    float eps_c = GM_RAY_EPS_C * step_scale;
    float za = ro.z + rd.z * s;
    vec4 ea = exp(-abs(za) * inv_hz);
    float av = 0.0;
    vec3 trans = vec3(1.0);
    vec3 acc = vec3(0.0);
    for (int i = 0; i < max_steps && s < s_out; i++) {
        vec3 pa = ro + rd * s;
        float ds = min(min(eps_s * max(s + GM_RAY_S0, abs(za) - GM_RAY_Z1), eps_z * (abs(za) + GM_RAY_H0)),
                       eps_c * (length(pa) + GM_RAY_RC0));
        // orçamento: se os passos que restam, crescendo geometricamente, não chegariam ao fim do
        // raio, aumenta a razão (no último passo isto dá exatamente o resto do raio)
        float sb0 = s + GM_RAY_S0;
        ds = max(ds, sb0 * exp2(log2((s_out + GM_RAY_S0) / sb0) / float(max_steps - i)) - sb0);
        float rest = s_out - s;
        ds = (ds > 0.75 * rest || i == max_steps - 1) ? rest : ds;
        float sm = max(s + ds * jitter, 1e-6);
        vec3 pm = ro + rd * sm;
        float zb = za + rd.z * ds;
        vec4 eb = exp(-abs(zb) * inv_hz);
        // discos: densidade de superfície no ponto × média vertical exata no passo
        vec4 disk = gm_disk_surface(pm.xy) * gm_zavg(za, zb, ea, eb, hz);
        float bulge = gm_density_bulge(pm);
        float halo = gm_density_halo(pm);
        // poeira do passo (mag V); o ruído só é avaliado onde há poeira que importe
        float dav = 0.0;
        if (dust) {
            // poeira no plano e escala de altura local (com flare) no ponto do passo + nuvens próximas
            vec2 dp = gm_dust_plane(pm.xy);
            dav = (dp.x * gm_zavg1(za, zb, exp(-abs(za) / dp.y), exp(-abs(zb) / dp.y), dp.y) + gm_dust_clouds(pm)) * ds;
            if (dav > 1e-5) {
                dav *= exp(GM_DUST_NOISE_S * gm_dust_noise(pm)) * (1.0 / GM_DUST_NOISE_NORM);
            }
        }
        // magnitude absoluta de corte neste ponto → coordenada u da textura
        float m_cut = m_lim - 1.50514997832 * log2(sm * 0.1) - (av + 0.5 * dav);
        float u = ((m_cut - GM_FAINT_MV_MIN) * (1.0 / GM_FAINT_MV_STEP) + 0.5) * (1.0 / GM_FAINT_N);
        vec3 e = disk.x * textureLod(faint, vec2(u, 0.5 / 6.0), 0.0).rgb
               + disk.y * textureLod(faint, vec2(u, 1.5 / 6.0), 0.0).rgb
               + disk.z * textureLod(faint, vec2(u, 2.5 / 6.0), 0.0).rgb
               + disk.w * textureLod(faint, vec2(u, 3.5 / 6.0), 0.0).rgb
               + bulge * textureLod(faint, vec2(u, 4.5 / 6.0), 0.0).rgb
               + halo * textureLod(faint, vec2(u, 5.5 / 6.0), 0.0).rgb;
        // emissão + absorção: solução exata do passo homogêneo, ∫ T ds = ds·(T_a − T_b)/τ
        vec3 tau = ext_k * dav;
        vec3 tb = trans * exp(-tau);
        vec3 w = mix(trans * (1.0 - 0.5 * tau), (trans - tb) / max(tau, vec3(1e-6)), greaterThan(tau, vec3(1e-3)));
        acc += e * w * ds;
        trans = tb;
        av += dav;
        s += ds;
        za = zb;
        ea = eb;
    }
    return acc * (1.0 / (4.0 * GM_PI));
}
