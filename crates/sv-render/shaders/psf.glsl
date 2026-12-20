// PSF FÍSICA do modo telescópio no passe brilhante (star_bright.*, near.*, star_bright_cull.comp).
// O modelo (pupila tipo HST, |FFT|² policromática, picos de Babinet, asas de Airy, halo de
// espalhamento) é calculado na CPU em src/psf.rs; aqui só se avalia. Tudo em frações da energia do
// canal, em pixels de tela:
//   textura u_psf (disco ρ < R_t): PSF SEM as hastes, já convoluída com o pixel e o detector (valor
//     = fração no pixel cujo centro está em d), RGB;
//   asas radiais (ρ ≥ R_t): B_c ρ⁻³ por px², contínuas com a borda da textura;
//   picos (4 braços na direção θ + k·90°, de r = 0): densidade D_c·S_c(r/P_c) por px de comprimento,
//     S_c = média espectral de sinc² (contas coloridas ao longo, que se apagam com r), com o perfil
//     transversal tabelado (liso, ~2 px), cortado onde cai abaixo do corte (as linhas de estrelas
//     mais brilhantes ficam mais grossas);
//   halo (todo ρ): H_c (1 + (ρ/ρ_h)²)^(−α/2) por px².
// Desenho: a parte 0 (quad) cobre o disco da textura até R_ns, onde ela cai abaixo do corte, mais
// asas e halo; cada braço é um retângulo fino de 0 a ℓ_c (partes 1..4, ±hw px), então o custo de um
// pico longo é o de uma linha, não o de um quad do tamanho dele.
// O SENSOR acumula a energia física (só a tela recorta no branco): cada parte é truncada onde o
// pixel cairia abaixo do corte U.fx1.w e a energia das truncagens vai para o centro (splat bilinear
// 2×2), então a soma no alvo HDR é a energia da estrela. Entre E0 e 4·E0 a PSF entra
// misturada ao núcleo fraco de common.glsl (psf_beta), para a passagem do caminho de pontos (núcleo)
// para a PSF ser contínua.
#ifndef SV_PSF_GLSL
#define SV_PSF_GLSL

#include "fx.glsl"

layout(set = 0, binding = 9) uniform sampler2D u_psf;

const int PSF_TAB = 64;
// Tabelas em U.psf_tab: [0, 64) envoltória da textura, [64, 128) energia no disco, [128, 192)
// energia de um braço em [0, x·P_c], [192, 256) perfil transversal dos picos (.a = envoltória),
// [256, 320) integral do perfil, [320, 384) energia no disco, fina (ρ ≤ 16 px).
const int PSF_ENV = 0;
const int PSF_EE = 64;
const int PSF_ALONG = 128;
const int PSF_PROF = 192;
const int PSF_PROF_CUM = 256;
const int PSF_EE_FINE = 320;
const float PSF_2PI2 = 19.7392088;

// U.psf[0] = (R_t, passo da textura px, nº de texels, ρ_h px); [1] = (cos θ, sin θ, α, (TAB − 1)/R_t);
// [2] = (B_c, Q do perfil); [3] = (D_c, FWHM px); [4] = (P_c px, alcance X da tabela ao longo em
// períodos); [5] = H_c; [6] = σ_c² (variância relativa do número de onda no canal).
float psf_rt() {
    return U.psf[0].x;
}

// Peso da PSF física (o resto vai para o núcleo fraco, common.glsl): 0 em E0, 1 a partir de 4·E0.
float psf_beta(float emax) {
    return clamp(0.5 * log2(max(emax, 1e-30) / U.fx0.y), 0.0, 1.0);
}

struct PsfR {
    float tex;   // disco da parte 0 (R_ns)
    float rad;   // asas ρ⁻³ (0 = nada além de R_t)
    float halo;
    vec3 spike;  // comprimento da linha por canal (0 = nada)
    float line_hw; // meia-largura transversal da linha (psf_line_hw)
};

// Menor k em [0, PSF_TAB] com e·tabela[base + k] < corte (a tabela não cresce com k).
float psf_search(vec3 e, int base, float cut) {
    int lo = 0;
    int hi = PSF_TAB;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (max3(e * U.psf_tab[base + mid].rgb) < cut) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return min(float(lo) / U.psf[1].w, psf_rt());
}

// Perfil transversal das linhas (tabela 3, por px, ∫ = 1 em [−Q, Q]) e a sua integral em [−q, q]
// (tabela 4), q = |distância ao eixo do pico| (px).
vec3 psf_prof(float q) {
    float kf = q * float(PSF_TAB - 1) / U.psf[2].w;
    int k0 = min(int(kf), PSF_TAB - 2);
    return mix(U.psf_tab[PSF_PROF + k0].rgb, U.psf_tab[PSF_PROF + k0 + 1].rgb, clamp(kf - float(k0), 0.0, 1.0));
}

vec3 psf_prof_cum(float q) {
    float kf = q * float(PSF_TAB - 1) / U.psf[2].w;
    int k0 = min(int(kf), PSF_TAB - 2);
    return mix(U.psf_tab[PSF_PROF_CUM + k0].rgb, U.psf_tab[PSF_PROF_CUM + k0 + 1].rgb, clamp(kf - float(k0), 0.0, 1.0));
}

// Perfil ao longo dos picos (src/psf.rs `along`), x = r/P_c: [1 − cos(2πx)·exp(−2π²σ²x²)]/(2π²x²),
// série perto de 0 (o cancelamento em f32 estraga a fórmula ali).
vec3 psf_along(vec3 x) {
    vec3 s2 = U.psf[6].rgb;
    vec3 x2 = x * x;
    vec3 ser = (1.0 + s2) - 0.5 * PSF_2PI2 * x2 * (1.0 / 3.0 + 2.0 * s2 + s2 * s2);
    vec3 f = (1.0 - cos(6.28318531 * x) * exp(-PSF_2PI2 * s2 * x2)) / (PSF_2PI2 * max(x2, vec3(1e-12)));
    return mix(f, ser, lessThan(x, vec3(0.05)));
}

// Energia (fração do canal) de UM braço em [0, l]: tabela até X períodos, cauda 1/(2π²x²) depois.
vec3 psf_arm_cum(vec3 l) {
    vec3 x = max(l, vec3(0.0)) / U.psf[4].rgb;
    float X = U.psf[4].w;
    vec3 kf = min(x, vec3(X)) * (float(PSF_TAB - 1) / X);
    vec3 r;
    for (int c = 0; c < 3; c++) {
        int k0 = min(int(kf[c]), PSF_TAB - 2);
        r[c] = mix(U.psf_tab[PSF_ALONG + k0][c], U.psf_tab[PSF_ALONG + k0 + 1][c], clamp(kf[c] - float(k0), 0.0, 1.0));
    }
    return r + U.psf[3].rgb * U.psf[4].rgb * (1.0 / X - 1.0 / max(x, vec3(X))) / PSF_2PI2;
}

// Meia-largura transversal (px) da linha de uma estrela: onde o perfil no começo da linha (r = 0,
// o ponto mais claro) cai abaixo do corte; ≥ 1 px.
float psf_line_hw(vec3 e) {
    float top = max3(e * U.psf[3].rgb * (1.0 + U.psf[6].rgb));
    int lo = 0;
    int hi = PSF_TAB;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (top * U.psf_tab[PSF_PROF + mid].a < U.fx1.w) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return clamp(float(lo) * U.psf[2].w / float(PSF_TAB - 1), 1.0, U.psf[2].w);
}

// Comprimento da linha por canal: onde a envoltória do eixo dela, min(1 + σ², 1/(π²x²)) (perfil no
// centro, renormalizado à faixa ±hw), cai abaixo do corte; 0 se nem o começo passa do corte.
vec3 psf_spike_len(vec3 e, float hw) {
    vec3 y = e * U.psf[3].rgb * psf_prof(0.0) / (psf_prof_cum(hw) * U.fx1.w);
    vec3 l = U.psf[4].rgb * sqrt(y) / PI;
    return mix(min(l, vec3(U.fx2.w)), vec3(0.0), lessThan(y * (1.0 + U.psf[6].rgb), vec3(1.0)));
}

PsfR psf_radii(vec3 e) {
    PsfR r;
    float cut = U.fx1.w;
    float rt = psf_rt();
    r.tex = psf_search(e, PSF_ENV, cut);
    float rr = pow(max3(e * U.psf[2].rgb) / cut, 1.0 / 3.0);
    r.rad = rr > rt ? rr : 0.0;
    vec3 x = e * U.psf[5].rgb / cut;
    vec3 rh = U.psf[0].w * sqrt(max(pow(max(x, vec3(1e-30)), vec3(2.0 / U.psf[1].z)) - 1.0, vec3(0.0)));
    r.halo = max(rh.r, max(rh.g, rh.b));
    r.line_hw = psf_line_hw(e);
    r.spike = psf_spike_len(e, r.line_hw);
    return r;
}

vec3 psf_table(int base, float rho) {
    float kf = rho * U.psf[1].w;
    int k0 = min(int(kf), PSF_TAB - 2);
    return mix(U.psf_tab[base + k0].rgb, U.psf_tab[base + k0 + 1].rgb, clamp(kf - float(k0), 0.0, 1.0));
}

bool psf_has_arms(PsfR r) {
    return max3(r.spike) > 0.0;
}

// Energia circunscrita da textura (disco ρ ≤ rho): tabela fina no núcleo, grossa fora.
vec3 psf_ee_tex(float rho) {
    if (rho < 16.0) {
        float kf = rho * float(PSF_TAB - 1) / 16.0;
        int k0 = min(int(kf), PSF_TAB - 2);
        return mix(U.psf_tab[PSF_EE_FINE + k0].rgb, U.psf_tab[PSF_EE_FINE + k0 + 1].rgb, clamp(kf - float(k0), 0.0, 1.0));
    }
    return psf_table(PSF_EE, rho);
}

// Energia (fração) em ρ ≤ x de cada componente radial: 0 = textura, 1 = asas, 2 = halo.
vec3 psf_comp(int k, float x) {
    if (k == 0) {
        return psf_ee_tex(x);
    }
    if (k == 1) {
        float rt = psf_rt();
        return x > rt ? 2.0 * PI * U.psf[2].rgb * (1.0 / rt - 1.0 / x) : vec3(0.0);
    }
    float alpha = U.psf[1].z;
    float rh = U.psf[0].w;
    float q = x / rh;
    return U.psf[5].rgb * (2.0 * PI * rh * rh / (alpha - 2.0)) * (1.0 - pow(1.0 + q * q, 1.0 - 0.5 * alpha));
}

// DESVANECIMENTO das partes radiais perto do corte: em vez de um degrau do tamanho do corte (um
// círculo fraco mas visível em volta da estrela), cada componente sai com 1 − smoothstep(a, b, ρ),
// b = raio onde cai abaixo do corte, a = PSF_FADE·b (asas: ≥ R_t, para não criar degrau contra a
// textura). (a, b) por componente; a ≥ b = sem desvanecimento (textura contínua com as asas).
const float PSF_FADE = 0.7;

vec2 psf_fade_tex(vec4 radii) {
    return radii.w > 0.0 ? vec2(PSF_FADE * radii.x, radii.x) : vec2(radii.x);
}

vec2 psf_fade_rad(float rr) {
    return vec2(max(PSF_FADE * rr, psf_rt()), rr);
}

float psf_fade(float rho, vec2 ab) {
    return ab.x < ab.y ? 1.0 - smoothstep(ab.x, ab.y, rho) : 1.0;
}

// ∫ de 0 a rho do componente k com o desvanecimento ab (quadratura no intervalo dele) e corte em b.
vec3 psf_comp_faded(int k, float rho, vec2 ab) {
    vec3 s = psf_comp(k, min(rho, min(ab.x, ab.y)));
    if (!(ab.x < ab.y) || rho <= ab.x) {
        return s;
    }
    const int M = 6;
    vec3 prev = s;
    for (int i = 1; i <= M; i++) {
        vec3 c = psf_comp(k, min(rho, mix(ab.x, ab.y, float(i) / float(M))));
        s += (c - prev) * psf_fade(mix(ab.x, ab.y, (float(i) - 0.5) / float(M)), ab);
        prev = c;
    }
    return s;
}

// Raios da parte 0 para o fragmento: (R_ns, r_rad, r_halo, textura desvanece: 1/0). A textura só
// desvanece se não há asas (com asas ela vai até R_t e continua nelas).
vec4 psf_part0_radii(PsfR r) {
    return vec4(r.tex, r.rad, r.halo, r.rad > psf_rt() ? 0.0 : 1.0);
}

// Fração da energia que as partes truncadas desenham até o raio rho (por canal; as linhas pela
// coordenada ao longo do pico). `arms` = os braços são desenhados (decisão da seleção,
// star_bright_cull.comp; sem eles a energia dos picos vai ao centro).
vec3 psf_cum(PsfR r, float rho, bool arms) {
    vec4 radii = psf_part0_radii(r);
    vec3 d = psf_comp_faded(0, rho, psf_fade_tex(radii));
    if (r.rad > psf_rt()) {
        d += psf_comp_faded(1, rho, psf_fade_rad(r.rad));
    }
    if (arms) {
        d += 4.0 * psf_arm_cum(min(vec3(rho), r.spike));
    }
    d += psf_comp_faded(2, rho, vec2(PSF_FADE * r.halo, r.halo));
    return d;
}

vec3 psf_drawn(PsfR r, bool arms) {
    return psf_cum(r, 3e38, arms);
}

// MÁSCARA do disco resolvido de uma estrela próxima (near.*): mk = (raio r, meia-largura da borda bw,
// força g). Disco ⊗ PSF ≈ PSF·(1 − g·m(ρ)) + disco com a energia que a máscara tirou, m = cobertura
// do disco (disc_coverage): fora do disco fica a PSF de ponto (anéis, picos, asas, halo), dentro, o
// disco com borda suave. g = 0 (estrelas de chunk, disco não resolvido): só a PSF de ponto.
float psf_mask(float rho, vec3 mk) {
    return mk.z > 0.0 ? mk.z * disc_coverage(rho, mk.x, mk.y) : 0.0;
}

// ∫ m dC: energia (fração) que a máscara tira da PSF desenhada (quadratura na rampa da borda).
vec3 psf_masked(PsfR r, bool arms, vec3 mk) {
    if (!(mk.z > 0.0)) {
        return vec3(0.0);
    }
    float a = max(mk.x - mk.y, 0.0);
    float b = mk.x + mk.y;
    vec3 s = psf_cum(r, a, arms);
    vec3 prev = s;
    const int N = 12;
    for (int i = 1; i <= N; i++) {
        float rho = a + (b - a) * float(i) / float(N);
        vec3 c = psf_cum(r, rho, arms);
        s += (c - prev) * disc_coverage(rho - 0.5 * (b - a) / float(N), mk.x, mk.y);
        prev = c;
    }
    return mk.z * s;
}

float psf_core_reach(PsfR r) {
    return max(max(r.tex, r.rad), max(r.halo, 1.5));
}

float psf_reach(PsfR r) {
    return max(psf_core_reach(r), max3(r.spike));
}

// Direção do braço k (0..3): θ, θ + 90°, θ + 180°, θ + 270° (a mesma ordem de src/psf.rs).
vec2 psf_dir(int k) {
    vec2 u = U.psf[1].xy;
    vec2 v = (k & 1) == 0 ? u : vec2(-u.y, u.x);
    return (k & 2) == 0 ? v : -v;
}

vec3 psf_tex(vec2 d) {
    float n = U.psf[0].z;
    return texture(u_psf, (d / U.psf[0].y + 0.5 * n) / n).rgb;
}

// Meia-largura da borda dos discos resolvidos no telescópio (px): o FWHM do núcleo, ≥ 1.
float psf_disc_bw() {
    return max(U.psf[3].w, 1.0);
}

// Parte 0 num deslocamento d (centro do pixel − centro da estrela). radii = psf_part0_radii.
vec3 psf_point(vec2 d, vec4 radii) {
    float rho = length(d);
    vec3 v = vec3(0.0);
    if (rho < radii.x) {
        v += psf_tex(d) * psf_fade(rho, psf_fade_tex(radii));
    } else if (rho >= psf_rt() && rho < radii.y) {
        v += U.psf[2].rgb / (rho * rho * rho) * psf_fade(rho, psf_fade_rad(radii.y));
    }
    if (rho < radii.z) {
        float q = rho / U.psf[0].w;
        v += U.psf[5].rgb * pow(1.0 + q * q, -0.5 * U.psf[1].z) * psf_fade(rho, vec2(PSF_FADE * radii.z, radii.z));
    }
    return v;
}

int psf_taps(vec2 T) {
    return clamp(int(length(T) / 0.5) + 1, 1, 48);
}

// Parte 0 no fragmento: média de K cópias ao longo do rastro T. fx.a = (centro, T),
// fx.b.rgb = energia da PSF, fx.c = psf_part0_radii; miss = energia que falta (centro);
// mk = máscara do disco resolvido (psf_mask).
vec3 psf_eval(vec2 frag, FxV fx, vec3 miss, vec3 mk) {
    vec3 e = fx.b.rgb;
    if (!(max3(e) > 0.0)) {
        return vec3(0.0);
    }
    vec2 T = fx.a.zw;
    int K = psf_taps(T);
    vec3 acc = vec3(0.0);
    for (int j = 0; j < K; j++) {
        vec2 d = frag - (fx.a.xy + T * ((float(j) + 0.5) / float(K) - 0.5));
        acc += e * (psf_point(d, fx.c) * (1.0 - psf_mask(length(d), mk))) + miss * (max(1.0 - abs(d.x), 0.0) * max(1.0 - abs(d.y), 0.0));
    }
    return acc / float(K);
}

// Braço no fragmento: fx.a = (centro, T), fx.b.rgb = energia da PSF, fx.c = (direção, 0, hw).
// Linha de r = 0 a ℓ_c: no eixo maior (o que a coluna de pixels cruza), a integral da coluna
// [P − ½, P + ½] (alargada pelo rastro) pelo ponto médio de S_c (S varia em ~P_c/2 ≫ 1 px); na
// transversal, o perfil da tabela renormalizado a ±hw, média sobre a extensão transversal do rastro
// (como os raios de fx.glsl). mk = máscara do disco resolvido (pela coordenada ao longo, como em
// psf_cum).
vec3 psf_spike_eval(vec2 frag, FxV v, vec3 mk) {
    vec2 u = v.c.xy;
    vec3 e = v.b.rgb;
    vec2 T = v.a.zw;
    float hw = v.c.w;
    vec3 l = psf_spike_len(e, hw);
    vec2 d = frag - v.a.xy;
    bool sw = abs(u.y) > abs(u.x);
    float um = sw ? u.y : u.x;
    float uq = sw ? u.x : u.y;
    float P = sw ? d.y : d.x;
    float Q = sw ? d.x : d.y;
    float Tm = sw ? T.y : T.x;
    float Tq = sw ? T.x : T.y;
    float sl = uq / um;
    // Distância transversal ao eixo e extensão transversal do rastro (px). O perfil é a média
    // em n amostras sobre essa extensão; × |u_maior| porque as colunas de pixels cruzam a linha
    // com passo 1/|u_maior| na transversal (Σ na coluna ≈ ∫ do perfil = 1).
    float qc = (Q - P * sl) * abs(um);
    float bw = abs(Tq - sl * Tm) * abs(um);
    int n = clamp(int(bw / 0.5) + 1, 1, 16);
    vec3 pq = vec3(0.0);
    for (int j = 0; j < n; j++) {
        float q = abs(qc + bw * ((float(j) + 0.5) / float(n) - 0.5));
        if (q < hw) {
            pq += psf_prof(q);
        }
    }
    if (!(max3(pq) > 0.0)) {
        return vec3(0.0);
    }
    pq *= abs(um) * (1.0 - psf_mask(dot(d, u), mk)) / (float(n) * psf_prof_cum(hw));
    float hm = 0.5 * abs(Tm);
    float r1 = (P - 0.5 - hm) / um;
    float r2 = (P + 0.5 + hm) / um;
    vec3 lo = clamp(vec3(min(r1, r2)), vec3(0.0), l);
    vec3 hi = clamp(vec3(max(r1, r2)), vec3(0.0), l);
    vec3 dens = U.psf[3].rgb * psf_along(0.5 * (lo + hi) / U.psf[4].rgb);
    return e * dens * (hi - lo) * pq / (1.0 + 2.0 * hm);
}

// Montagem no VS da parte `part` (0 = disco/asas/halo, 1..4 = linhas dos braços) para a energia de
// PSF e. `arms` = os braços desta estrela são desenhados (o draw dos braços só tem as estrelas que a
// seleção marcou; a parte 0 usa a mesma marca para a energia que falta). mk = máscara do disco
// resolvido (psf_mask; g = 0 sem disco).
// Parte 0: v = (centro, T | e, 0 | R_ns, r_rad, r_halo, 0), miss = energia que falta (centro, a
// fração 1 − g dela; o resto vai para o disco) e disc = energia que vai para o disco resolvido (a
// mascarada + a fração g da que falta); reach = alcance (o chamador monta o quad junto com o núcleo
// fraco). Braço: v e pos (vértice); devolve false se o braço não aparece.
bool psf_part(int part, vec2 corner, vec3 e, bool arms, vec3 mk, vec2 px_open, vec2 px_now, out FxV v, out vec3 miss,
              out vec3 disc, out float reach, out vec2 pos) {
    PsfR r = psf_radii(e);
    v.a = vec4(0.5 * (px_open + px_now), px_now - px_open);
    miss = vec3(0.0);
    disc = vec3(0.0);
    reach = 0.0;
    pos = vec2(0.0);
    if (part == 0) {
        v.b = vec4(e, 0.0);
        v.c = psf_part0_radii(r);
        vec3 lost = e * (1.0 - psf_drawn(r, arms));
        float g = max(mk.z, 0.0);
        miss = lost * (1.0 - g);
        disc = e * psf_masked(r, arms, mk) + lost * g;
        reach = psf_core_reach(r);
        return true;
    }
    vec2 u = psf_dir((part - 1) & 3);
    v.b = vec4(e, 0.0);
    v.c = vec4(u, 0.0, r.line_hw);
    if (!(arms && psf_has_arms(r))) {
        return false;
    }
    float tl = length(v.a.zw);
    float hw = r.line_hw + 0.75 + 0.5 * tl;
    float a_lo = -hw - 1.5;
    float a_hi = max3(r.spike) + 1.5 + 0.5 * tl;
    pos = v.a.xy + u * (corner.x < 0.0 ? a_lo : a_hi) + vec2(-u.y, u.x) * (corner.y * hw);
    return true;
}

// Cota da extensão na tela (star_bright_cull.comp), com a mesma divisão que o VS faz, e se a estrela
// tem braços.
float psf_reach_bound(vec3 energy, float core_half, float trail_len, out bool arms) {
    vec3 e = energy * psf_beta(max3(energy));
    PsfR r = psf_radii(e);
    arms = psf_has_arms(r);
    return max(psf_reach(r), core_half) + 0.5 * trail_len + 4.0;
}


// ---------------------------------------------------------------------------------------------
// PSF do olho (fx.glsl / src/eye.rs) no núcleo do passe brilhante e da lista near.
// ---------------------------------------------------------------------------------------------

// tenda de 1 px ⊗ gaussiana σ, num eixo: R(d + 1) − 2R(d) + R(d − 1), R(x) = x·Φ(x/σ) + σ²·g(x)
// (rampa ⊗ gaussiana). Amostrada nos centros dos pixels soma 1 e tem centróide exato em qualquer
// posição sub-pixel (a tenda reproduz funções lineares). Zero fora do suporte (evita cancelamento).
float eye_ramp(float x, float s) {
    return x * 0.5 * (1.0 + fx_erf(x / (s * 1.41421356))) + s * exp(-0.5 * x * x / (s * s)) * 0.39894228;
}

float eye_tent(float d, float s) {
    if (abs(d) > 1.0 + 6.0 * s) {
        return 0.0;
    }
    return eye_ramp(d + 1.0, s) - 2.0 * eye_ramp(d, s) + eye_ramp(d - 1.0, s);
}

// A parte externa DESVANECE perto do alcance (1 − smoothstep(EYE_FADE·alcance, alcance, ρ)) em vez
// de parar num degrau do tamanho do corte: o degrau era um disco fraco e nítido em volta da estrela
// (visível com a exposição adaptada a ela). A energia do desvanecimento entra na soma exata.
const float EYE_FADE = 0.6;

float eye_fade(float rho, float reach) {
    return 1.0 - smoothstep(EYE_FADE * reach, reach, rho);
}

// Energia desenhada da parte externa em ρ ≤ rho (quadratura no trecho do desvanecimento).
float eye_cout_faded(float rho, float reach) {
    float a = EYE_FADE * reach;
    float s = eye_cout(min(rho, a));
    if (rho <= a) {
        return s;
    }
    const int M = 8;
    float prev = s;
    for (int i = 1; i <= M; i++) {
        float c = eye_cout(min(rho, mix(a, reach, float(i) / float(M))));
        s += (c - prev) * eye_fade(mix(a, reach, (float(i) - 0.5) / float(M)), reach);
        prev = c;
    }
    return s;
}

// Parte externa p·W·desvanecimento num deslocamento d (2×2 amostras perto do centro, onde p varia
// no pixel).
float eye_outer(vec2 d, float reach) {
    float rho = length(d);
    if (rho >= reach + 0.5) {
        return 0.0;
    }
    if (rho < 4.0) {
        float s = 0.0;
        for (int i = 0; i < 4; i++) {
            vec2 o = vec2((i & 1) == 0 ? -0.25 : 0.25, (i & 2) == 0 ? -0.25 : 0.25);
            float r = length(d + o);
            s += r < reach ? eye_p(r) * eye_w(r) * eye_fade(r, reach) : 0.0;
        }
        return 0.25 * s;
    }
    return rho < reach ? eye_p(rho) * eye_w(rho) * eye_fade(rho, reach) : 0.0;
}

// Montagem no VS da PSF do olho para a energia e com a máscara mk do disco resolvido (psf_mask):
// devolve (alcance da parte externa, fração no splat) e a energia que vai para o disco. O splat
// leva a parte interna e o que fica abaixo do corte (soma exata); com disco, a fração g·m(0) dele
// e a parte externa mascarada vão para o disco.
vec2 eye_setup(vec3 e, vec3 mk, out vec3 disc) {
    float reach = eye_reach(max3(e));
    float fs = 1.0 - eye_cout_faded(reach, reach);
    float g = max(mk.z, 0.0);
    disc = vec3(0.0);
    if (g > 0.0) {
        float m0 = disc_coverage(0.0, mk.x, mk.y);
        float a = max(mk.x - mk.y, 0.0);
        float b = mk.x + mk.y;
        float s = eye_cout_faded(a, reach);
        float prev = s;
        const int N = 12;
        for (int i = 1; i <= N; i++) {
            float rho = a + (b - a) * float(i) / float(N);
            float c = eye_cout_faded(rho, reach);
            s += (c - prev) * disc_coverage(rho - 0.5 * (b - a) / float(N), mk.x, mk.y);
            prev = c;
        }
        disc = e * (g * (fs * m0 + s));
        fs *= 1.0 - g * m0;
    }
    return vec2(reach, fs);
}

// Núcleo do olho no fragmento: centro c, rastro T (média de K cópias), energia e, rs = (alcance,
// fração no splat) de eye_setup, mk = máscara do disco.
vec3 eye_eval(vec2 frag, vec2 c, vec2 T, vec3 e, vec2 rs, vec3 mk) {
    if (!(max3(e) > 0.0)) {
        return vec3(0.0);
    }
    int K = psf_taps(T);
    float s = max(U.eye[0].y, 1e-3);
    float acc = 0.0;
    for (int j = 0; j < K; j++) {
        vec2 d = frag - (c + T * ((float(j) + 0.5) / float(K) - 0.5));
        acc += rs.y * eye_tent(d.x, s) * eye_tent(d.y, s) + eye_outer(d, rs.x) * (1.0 - psf_mask(length(d), mk));
    }
    return e * (acc / float(K));
}

#endif
