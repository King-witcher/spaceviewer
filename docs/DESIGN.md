# spaceviewer — desenho técnico

Simulador de universo (fase 1: Via Láctea) em Rust + Vulkan (`ash`) + SDL3. Objetivo: mostrar o
céu como uma câmera física fora da atmosfera veria — brilho e cor reais, estatística do diagrama
HR, estrelas reais próximas do catálogo, estrelas procedurais determinísticas no resto, navegação
estilo SpaceEngine. Prioridade explícita do projeto: **desempenho até a última gota**, sem
sacrificar a correção fotométrica.

## Crates

| crate         | conteúdo |
|---------------|----------|
| `sv-core`     | convenções, fotometria, cor de corpo negro/LUT, BC, octree/bandas, `Star`/`GpuStar`/`NearStar` |
| `sv-render`   | Vulkan (ash puro): swapchain, alvo HDR, pipelines de estrelas, composição, egui |
| `sv-galaxy`   | modelo de densidade (estrelas + poeira), síntese de populações (HR), geração por nó, seleção de nós |
| `sv-catalog`  | catálogo HYG v4.1 → `Vec<Star>` em coordenadas de mundo |
| `sv-nav`      | câmera f64 e navegação estilo SpaceEngine (lógica pura, sem dependência de janela) |
| `spaceviewer` | app: SDL3 (janela/entrada), streaming de nós em threads, culling, HUD |

Convenções globais estão em `crates/sv-core/src/lib.rs`: pc, referencial galactocêntrico
(+X Sol→centro galáctico, +Z polo norte galáctico), `lum_v` em L☉V. A cor NÃO é guardada por
estrela: vem de `teff` por uma LUT de 256 entradas (`color::build_color_lut`), o que dá o toggle
de balanço de branco de graça (padrão: Sol = branco, como câmera "daylight"; alternativa: D65).

## Fotometria e exposição

* Irradiância `E = lum_v / (4π d²)`; magnitude aparente via `photometry`.
* Exposição = parâmetro `m_white`: estrela de magnitude `m_white` deposita energia 1.0 (= um pixel
  totalmente branco, em luz linear). `exposure_scale(m_white)` multiplica a irradiância. O usuário
  ajusta `m_white` em passos de magnitude ("captação de luz").
* `e_min`: energia mínima para desenhar (≈ 1e-4). `m_lim = limiting_mag(m_white, e_min)`.
  O MESMO `m_lim` governa (1) quais nós a galáxia carrega, (2) o corte por estrela e (3) — fase 2 —
  a luz não resolvida: estrelas mais fracas que `m_lim` na sua distância viram brilho difuso
  calculado estatisticamente. Nada é contado duas vezes nem some.

## Renderização de estrelas

Alvo HDR em ponto flutuante, luz LINEAR, blending aditivo (ONE, ONE). Formato padrão
`R32G32B32A32_SFLOAT`: em fp16 (mantissa de 10 bits) a soma de milhares de estrelas fracas sobre um
pixel já claro estagna (cada parcela < ½ ulp) e a Via Láctea sairia sistematicamente escura; fp16
fica disponível só para benchmark. Os valores gravados já estão multiplicados pela exposição.
**Não há depth buffer** (ver "Estrelas próximas").

### Kernel (PSF) — conserva energia sempre

Dois kernels, trocados por quadro (`FrameParams.kernel`, tecla K). Fórmulas exatas e desvios
documentados em `crates/sv-render/shaders/common.glsl`.

* **Compact (padrão, pedido do dono):** a estrela ocupa o mínimo de pixels possível e só usa os
  vizinhos quando os que já ocupa chegam ao branco. Por canal c, com S = nível de saturação:
  lado `s_c = max(1, sqrt(E_c/S))`, densidade `E_c/s_c² ≤ S`; cobertura por ÁREA exata de um
  quadrado (separável; com s = 1 é exatamente o splat bilinear 2×2) que vira disco
  (R² = s²/π − 1/12, borda por cobertura de meio-plano) entre s = 2 e 4 px. Cada canal enche
  separadamente, como um sensor: estrela muito brilhante = miolo branco com borda colorida
  (larga em cores extremas — aceito pelo dono no modo câmera). E/S = 60 ocupa ~69 px visíveis
  (o modelo antigo, σ alargado, ocupava ~277).
* **Gaussian (perfil suave):** gaussiana σ² = σ₀² + 1/12 (σ₀ ≈ 0.6 px) truncada e normalizada,
  com splat bilinear para as sub-visíveis; saturada = platô em S de raio ρc + flanco gaussiano de
  σ constante (sem névoa).
* Varyings mínimos: o vertex shader passa só centro + energia (o caso comum, não saturado); o
  fragment shader recalcula o caso saturado (~1e-4 das estrelas). A geometria sai do maior canal.
* A distância ao centro usa `gl_FragCoord.xy − centro` (centro flat), não `gl_PointCoord`.

Requisito de teste (selftest do sv-render, ~30 mil casos nos dois kernels): somando o alvo HDR, a
energia de cada canal de uma estrela isolada bate com `E` com erro ≤ 2% e o centróide com erro
≤ 0.05 px, para qualquer posição sub-pixel, brilho e rastro; nenhum pixel passa de S.
### Três caminhos de rasterização

* **Pontos** (`POINT_LIST`, `gl_PointSize`): 1 vértice por estrela. Caminho padrão; quase todas as
  estrelas têm 2 a ~8 px de lado.
* **Pontos-com-rastro**: 1 vértice, quadrado cobrindo um rastro curto (≤ ~12 px) de motion blur.
* **Quads** instanciados (strip de 4 vértices): estrelas grandes (lado > 32 px) e rastros longos.
* A classificação por estrela é a mesma função GLSL em todos os vertex shaders: cada um descarta
  o que é do outro. O roteamento por draw é feito na CPU a partir de um limite superior do rastro.
* Todas as estrelas vivem num único buffer grande na GPU (sub-alocado em unidades de estrela).
  Por quadro o app entrega uma lista de `StarDraw { first, count, bright_count, min_dist,
  near_radius, offset_now, offset_open }`; o renderer monta buffers de `vkCmdDrawIndirect`
  (multi-draw, dados por draw num SSBO indexado por `gl_DrawID`) — uma chamada por pipeline.
  * `count`: as estrelas do chunk vêm ordenadas por luminosidade decrescente; o app corta o
    prefixo que pode passar de `e_min` na distância mínima do chunk (culling de brilho na CPU).
  * `bright_count`: prefixo que pode virar quad grande. `min_dist`: limita o rastro do draw.
* Culling de frustum por chunk (esfera envolvente, com margem para o maior sprite) na CPU.

Medido na RTX 3060 em 2560×1440: ~650 M estrelas/s em pontos com alvo RGBA32F (5 M visíveis em
~8 ms) e ~1 500 M/s com RGBA16F. O alvo de 32 bits é limitado por banda de memória; um alvo
inteiro de 16 bits com arredondamento estocástico é a próxima otimização a medir.

### Motion blur (opcional)

Obturador de 180°: cada estrela vira o segmento entre a posição projetada na abertura (câmera em
t−dt/2) e no fechamento (t). Compact: faixa/cápsula de largura `w ≥ 1` com `w(L + w) = E/S`
(enche o mínimo de pixels ao longo do rastro). Gaussian: gaussiana da distância ao segmento.
A energia se conserva e só se espalha — não conflita com nada.
### Estrelas próximas (discos) — sem depth buffer

A CPU guarda posições f64. A posição f32 relativa ao centro do chunk tem erro ~`half·1.2e-7`,
então cada chunk tem o seu raio near = `max(half/256, alcance do disco da maior estrela)`.
Estrelas dentro dele são decididas pelo app em f64: saem dos draws do chunk (o draw é partido
em faixas que pulam esses índices; `near_radius` do shader fica 0) e vão para a lista "near"
(`NearStar`, posição exata relativa à câmera). Não há teste duplicado em f32, logo nenhuma
estrela aparece duas vezes nem some na fronteira. A lista near é ordenada de longe para perto e
desenhada DEPOIS dos chunks, um quad por estrela com blend pré-multiplicado
(ONE, ONE_MINUS_SRC_ALPHA): alfa = cobertura do disco (oculta o que está atrás), cor = disco
(escurecimento de borda) + PSF aditiva. A energia se divide `f = smoothstep(0.5, 1.5, r_px)`:
`f` no disco, `1−f` na PSF — o fluxo total é sempre o físico.

### Composição

Triângulo de tela cheia: tonemap (clip por canal, como sensor real, ou preservação de matiz),
OETF sRGB exata e dithering triangular de ±1 LSB antes de quantizar no swapchain UNORM de 8 bits.
O dithering faz estrelas abaixo de 1/255 contribuírem estatisticamente e elimina banding. egui é
desenhado por cima neste passe.

## Galáxia procedural + catálogo

* **Banda ≠ nível espacial.** As estrelas são divididas em 19 bandas de 1.5 mag de magnitude
  absoluta (`sv-core::octree::band_level`). Um chunk é `(banda, NodeKey em qualquer nível)`.
  O conjunto de estrelas de uma banda numa região é o MESMO, bit a bit, seja qual for o nível
  em que a região é pedida.
* Geração: por (banda, população) há uma árvore de contagens de cima para baixo — raiz Poisson,
  cada nó reparte a contagem entre os 8 filhos por binomiais determinísticas semeadas pela
  chave; nó com ≤ 16 estrelas é folha e coloca as estrelas individualmente segundo a densidade.
  Espaço vazio custa zero. Atributos vêm das tabelas de síntese de população (IMF + história de
  formação estelar → massa/idade → L, Teff, R, estágio), o que reproduz o diagrama HR. Saída
  ordenada por luminosidade decrescente.
* Seleção: para cada banda, `d_vis = distance_for_apparent_mag(band_bright_mag(b), m_lim)`; o
  nível espacial da banda é o menor cujo nó tem lado ≤ `d_vis / 3`; entram os nós a menos de
  `d_vis` da câmera. O nível depende só de `m_lim`, então o número de chunks fica em poucos
  milhares em qualquer exposição e o culling de frustum funciona. Quando a exposição muda de
  nível, o app carrega o nível novo em segundo plano e troca a banda inteira de uma vez.
* Catálogo HYG: estrelas reais entram pela (banda, posição). Procedurais cuja magnitude aparente
  vista do Sol seria mais brilhante que a completeza do catálogo (≈ 7.5) são descartadas.
* Orçamento: se a seleção passar de `max_stars`, usa-se um `m_lim` efetivo menor (o mesmo valor
  vai para o corte por estrela e para a luz não resolvida, integrada na GPU num cubemap; tecla U).
* Poeira: extinção (mag/pc em V) em forma fechada com espelho GLSL, calibrada contra a extinção
  observada (plano local ~0.8 mag/kpc, polos 0.05–0.1, Baade 1.8, centro ~29; nuvens escuras
  próximas: Fenda de Áquila, Cisne, Ofiúco, Saco de Carvão). Luz não resolvida: tabelas de luz
  fraca por população com cor e referência em CPU (`sv_galaxy::unresolved`), conservação testada.
  Espelho GLSL
  (`sv_galaxy::GALAXY_MODEL_GLSL`). Aplicada no render: campo de extinção octaédrico centrado na câmera (apaga e avermelha as estrelas desenhadas) e o mesmo modelo dentro da integração da luz não resolvida (tecla P).

## Pendências conhecidas

* Luz não resolvida: raymarch em baixa resolução pelo mesmo modelo de densidade (espelho GLSL) com
  emissividade = luminosidade das estrelas mais fracas que `m_lim − 5·log10(d/10)`, por população
  (`Galaxy::mean_lum_fainter_than`). Sem isso a faixa da Via Láctea só aparece com exposição alta.
* Poeira no render: profundidade óptica em textura 3D centrada na câmera (direção ×
  log-distância) calculada em compute; estrelas consultam no vertex shader (extinção +
  avermelhamento), o raymarch usa o mesmo campo. Toggle já existe em `ViewSettings`.
* Estrelas muito brilhantes (pedido do dono): dois controles ortogonais, num pipeline próprio só
  para o prefixo brilhante de cada chunk (custo ∝ dezenas/centenas de estrelas):
  * PSF do instrumento — para onde vai a luz que excede a saturação: `Compacto` (enchimento do
    sensor), `Telescópio` (4 picos tipo Hubble; padrão do modo câmera) e `Olho` (corona ciliar:
    muitas estrias radiais finas, + halo lenticular colorido, com asas ~1/θ² a 1/θ³; Simpson 1953,
    Spencer 1995, Ritschel 2009). Os três conservam energia: o miolo fica limitado e o excesso
    vai para estruturas longas e finas em vez de um disco gigante.
  * Compressão — `Fiel` (energia física) ou `Comprimida`: acima de um joelho E_k a energia
    desenhada vira E_k·(1 + ln(E/E_k)) (ajustável), abandonando o fluxo real em troca de tamanho
    contido; o HUD indica quando está ativa.
* Decidido pelo dono: zoom como câmera (abertura relativa constante). `m_white` vale para o campo de 60°; o app usa m_white_eff = m_white + 5·log10(tan 30° / tan(fov/2)), então fechar o campo deixa as estrelas mais brilhantes e mantém o brilho difuso por pixel; a PSF é fixa em pixels.
* Decidido pelo dono: modo CÂMERA é o padrão (sensor físico; saturação por canal, inclusive o anel
  colorido largo em estrelas de cor extrema). O modo "olho calibrado 1:1" vem depois.
* Modo "olho calibrado 1:1": FOV = ângulo real do monitor na vista do usuário, exposição travada
  por luminância do monitor (nits), passo de pixel e distância de visão; precisa dos dados do
  monitor do dono.
* Memória de CPU: o app guarda `Vec<Star>` (48 B) de todo chunk carregado para estrelas próximas
  e seleção por clique; dá para manter só perto da câmera e regenerar sob demanda.
* Custo de CPU por quadro (~2 ms com ~7 mil chunks): culling e HUD ainda sem otimização.
* 851 estrelas brilhantes do HYG sem paralaxe estão fora; Teff por B−V é grosseira em gigantes.
* Braços espirais perfeitamente regulares; falta irregularidade e a barra pouco aparece.
* Correção bolométrica de anãs frias está duplicada em `sv-catalog` e `sv-galaxy`; unificar em
  `sv-core`.
* Modo órbita, saída HDR, gamepad.
