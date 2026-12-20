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

### Perfil das estrelas — dois instrumentos físicos, energia conservada

Unidades: energia HDR com o branco da tela = 1 (o nível de saturação foi absorvido na exposição).
O alvo é um sensor linear: soma a luz e a composição corta em branco por canal. Dois instrumentos
(`FrameParams.instrument`, tecla I), ambos PSFs físicas normalizadas (∫ = 1 por canal):
**Telescópio** (padrão: abertura com aranha de 4 braços, núcleo de Airy, 4 picos tipo Hubble e
halo) e **Olho** (corona ciliar: estrias radiais finas + anel lenticular colorido, asas ~1/θ² a
1/θ³; Simpson 1953, Spencer 1995, Ritschel 2009). Fórmulas e desvios em
`crates/sv-render/shaders/{common,psf,fx}.glsl`, `src/psf.rs` e `src/eye.rs`.

* **Núcleo fraco** (canal mais forte E ≤ E0 = `Tuning::fx_start` = 1, i.e. a estrela não satura
  nenhum pixel): splat bilinear 2×2 (cobertura por área exata de um quadrado de 1 px) nos pontos;
  faixa de 1 px com amostragem por área nos rastros. É o regime não saturado da PSF: a luz fora
  do núcleo ficaria abaixo do visível.
* **Passe brilhante** (E > E0): pipeline próprio só para o prefixo brilhante de cada chunk (lista
  compacta feita por um compute shader), que desenha a PSF do instrumento inteira. Entre E0 e
  4·E0 a PSF é misturada com o núcleo (`psf_beta`) para a transição não pular. Sem limite de
  brilho: o miolo passa do branco e corta, como num sensor real.
* A distância ao centro usa `gl_FragCoord.xy − centro` (centro flat), não `gl_PointCoord`.
* **Picos do telescópio** (Babinet): textura = PSF da pupila *sem* as hastes ⊗ pixel ⊗ detector
  (σ 0.4 px); os 4 picos são linhas analíticas desde o centro com a fração área das hastes / área
  da pupila (~2%). Ao longo: média espectral de sinc² da largura da haste, com **contas coloridas
  ao longo do comprimento** (período λ/w ≈ 100 λ/D) que se apagam com a distância; transversal:
  perfil da haste partida pela obstrução, médio no canal e borrado, liso (envoltória monótona).
  Asas ρ⁻³ contínuas com a borda da textura.
* **Sem degraus no corte**: as partes radiais (textura, asas, halo do telescópio; ofuscamento do
  olho) desvanecem com smoothstep até o raio onde caem abaixo do corte, com a energia do
  desvanecimento na soma exata — o degrau do tamanho do corte aparecia como um disco fraco em volta
  da estrela.
* **Agulhas do olho**: cunhas finas (abertura 0.02 rad) com perfil 1/θ² que vira 1/θ³ além de ~1.5×
  o raio do anel lenticular e chega a zero na ponta; normalizadas a partir do centro (o começo dentro
  do núcleo/disco vai para o núcleo), então um disco resolvido não concentra a energia das agulhas.
  64 agulhas de pesos aleatórios; anel lenticular fraco (0.6%).
* **Medidor de luminância** (`RenderStats::meter`, `LumMeter`): histograma de log2(Y) do alvo HDR
  com peso central, 1 amostra a cada 4 px, lido sem esperar a GPU (alguns quadros atrás), para a
  exposição automática do app. A exposição só entra no desenho: mudar `exposure_scale` não
  reconstrói nenhum mapa do céu.

Requisito de teste (selftest do sv-render, ~11 mil casos): somando o alvo HDR, a energia de cada
canal de uma estrela isolada bate com `E` com erro ≤ 2% e o centróide com erro ≤ 0.05 px, para
qualquer posição sub-pixel, brilho, rastro e instrumento; a PSF do telescópio integra 1 por canal
e os picos saem no ângulo pedido.

### Três caminhos de rasterização

* **Pontos** (`POINT_LIST`, `gl_PointSize`): 1 vértice por estrela. Caminho padrão; quase todas as
  estrelas são o splat 2×2 (lado do ponto 2 a 3 px).
* **Pontos-com-rastro**: 1 vértice, quadrado cobrindo um rastro curto (≤ ~12 px) de motion blur.
* **Quads** instanciados (strip de 4 vértices): rastros longos. Estrelas acima de E0 vão para o
  passe brilhante (quads da PSF do instrumento).
* A classificação por estrela é a mesma função GLSL em todos os vertex shaders: cada um descarta
  o que é do outro. O roteamento por draw é feito na CPU a partir de um limite superior do rastro.
* Todas as estrelas vivem num único buffer grande na GPU (sub-alocado em unidades de estrela).
  Por quadro o app entrega uma lista de `StarDraw { first, count, bright_count, min_dist,
  near_radius, offset_now, offset_open }`; o renderer monta buffers de `vkCmdDrawIndirect`
  (multi-draw, dados por draw num SSBO indexado por `gl_DrawID`) — uma chamada por pipeline.
  * `count`: as estrelas do chunk vêm ordenadas por luminosidade decrescente; o app corta o
    prefixo que pode passar de `e_min` na distância mínima do chunk (culling de brilho na CPU).
  * `bright_count`: prefixo que pode passar de E0 (vai para o passe brilhante). `min_dist`:
    limita o rastro do draw.
* Culling de frustum por chunk (esfera envolvente, com margem para o maior sprite) na CPU.

Medido na RTX 3060 em 2560×1440: ~650 M estrelas/s em pontos com alvo RGBA32F (5 M visíveis em
~8 ms) e ~1 500 M/s com RGBA16F. O alvo de 32 bits é limitado por banda de memória; um alvo
inteiro de 16 bits com arredondamento estocástico é a próxima otimização a medir.

### Motion blur (opcional)

Obturador de 180°: cada estrela vira o segmento entre a posição projetada na abertura (câmera em
t−dt/2) e no fechamento (t). Núcleo: faixa de 1 px de largura ao longo do segmento; passe
brilhante: a PSF arrastada ao longo dele. A energia se conserva e só se espalha.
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

Triângulo de tela cheia: sensor linear com corte em branco por canal, OETF sRGB exata e
dithering triangular de ±1 LSB antes de quantizar no swapchain UNORM de 8 bits. O dithering faz
estrelas abaixo de 1/255 contribuírem estatisticamente e elimina banding. egui é desenhado por
cima neste passe.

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
* Agrupamento das jovens: a população do disco fino jovem (0–150 Myr) segue uma cascata
  multiplicativa log-normal conservativa (σ = 0.7 por nível, dimensão de correlação ≈ 2.3, a
  das regiões de formação estelar): em cada repartição de nós de 1 kpc até 1 pc o peso de cada
  filho é multiplicado por exp(σ·g), g sorteado pela chave do filho e igual para todas as
  bandas (estrelas de todas as massas nascem nos mesmos complexos/associações/aglomerados). A
  estrutura menor que 1 pc + 1 pc/Myr × (idade mediana da banda) é apagada (dispersão): as
  supergigantes ficam em grupos de ~16 pc, as anãs jovens só em complexos de ≥ 128 pc. Dentro
  das folhas as estrelas descem a mesma cascata (multinomial até o nível de corte).
* Catálogo HYG (ver `sv_galaxy::sun`): as magnitudes do HYG são observadas, então o catálogo é
  desavermelhado com a extinção do modelo vista do Sol (tabela direção × log d); as ~10 mil
  estrelas sem paralaxe útil (o HYG só dá distância até 990 pc) recebem uma distância sorteada
  da posterior d | (V, tipo espectral, direção, paralaxe < 1 mas) com o próprio modelo como
  prior. As procedurais são afinadas pela completeza do catálogo p(m_obs, d) = catálogo/modelo
  por caixa de magnitude observada × distância: nenhuma mais brilhante que V = 7.5 observada
  vista do Sol, e as mais fracas mantidas com probabilidade 1 − p, de modo que catálogo +
  procedurais reproduz a contagem do modelo em toda caixa (exemplo `catalog_vs_model`).
* Orçamento: se a seleção passar de `max_stars`, usa-se um `m_lim` efetivo menor (o mesmo valor
  vai para o corte por estrela e para a luz não resolvida, integrada na GPU num cubemap; tecla U).
  Com campo estreito o texel do cubemap cobre dezenas de pixels: um mapa de detalhe alinhado à
  vista (texel ~1 px, 20% de margem, prévias com texel 4 e 2 px antes) é montado no mesmo orçamento e
  usado onde cobre a tela (`sv-render/src/sky.rs`). Ambos guardam radiância, então o brilho
  difuso por pixel não depende do FOV.
* Poeira: extinção (mag/pc em V) em forma fechada com espelho GLSL, calibrada contra a extinção
  observada (plano local ~0.8 mag/kpc, polos 0.05–0.1, Baade 1.8, centro ~29; nuvens escuras
  próximas: Fenda de Áquila, Cisne, Ofiúco, Saco de Carvão). Luz não resolvida: tabelas de luz
  fraca por população com cor e referência em CPU (`sv_galaxy::unresolved`), conservação testada.
  Espelho GLSL
  (`sv_galaxy::GALAXY_MODEL_GLSL`). Aplicada no render: campo de extinção octaédrico centrado na câmera (apaga e avermelha as estrelas desenhadas) e o mesmo modelo dentro da integração da luz não resolvida (tecla P).

## Constelações

Dados do d3-celestial (`data/constellations/`), em `sv_catalog::constellations`; desenho em egui por
cima da imagem (`src/ui/constellations.rs`), custo de CPU desprezível.

* **Figuras** (tecla L): cada vértice é casado com a estrela do HYG na mesma direção vista do Sol
  (todos a menos de 0.002°; 12 de 767 sem estrela no catálogo — sem paralaxe — ficam no infinito).
  As linhas ligam as posições 3D reais, então a figura se deforma quando a câmera sai de perto do Sol.
* **Limites** (tecla K): as fronteiras de Delporte são arcos de RA ou Dec constante em B1875; os
  vértices voltam a B1875 (precessão IAU 1976), os arcos são interpolados lá (passo 1°) e trechos
  repetidos entre vizinhas são unidos. Ficam no infinito (direções vistas do Sol), em qualquer lugar.
* **Destaque**: a constelação sob o mouse (ou a da estrela selecionada) tem a região preenchida
  (corte no plano da câmera + retângulo da tela, triangulação por orelhas). "Em que constelação está
  esta direção" usa o número de voltas do anel em torno da direção; os testes conferem que as 88
  regiões cobrem o céu sem sobreposição e que 4964 das 4965 estrelas até V = 6 caem na constelação
  do HYG (a exceção, ρ Aql, passou para o Delfim em 1992 pelo movimento próprio).
* Projeção: um segmento 3D e o arco entre as duas direções vistas da câmera cobrem os mesmos raios,
  então tudo vira corda entre vetores unitários, cortada em `z = −0.02`.

## Pendências conhecidas

* Luz não resolvida: raymarch em baixa resolução pelo mesmo modelo de densidade (espelho GLSL) com
  emissividade = luminosidade das estrelas mais fracas que `m_lim − 5·log10(d/10)`, por população
  (`Galaxy::mean_lum_fainter_than`). Sem isso a faixa da Via Láctea só aparece com exposição alta.
* Poeira no render: profundidade óptica em textura 3D centrada na câmera (direção ×
  log-distância) calculada em compute; estrelas consultam no vertex shader (extinção +
  avermelhamento), o raymarch usa o mesmo campo. Toggle já existe em `ViewSettings`.
* Decidido pelo dono: zoom como câmera (abertura relativa constante). `m_white` vale para o campo de 60°; o app usa m_white_eff = m_white + 5·log10(tan 30° / tan(fov/2)), então fechar o campo deixa as estrelas mais brilhantes e mantém o brilho difuso por pixel; a PSF é fixa em pixels.
* Decidido pelo dono: só os dois instrumentos físicos (telescópio e olho), sensor linear com corte
  em branco por canal; sem perfis alternativos nem compressão de brilho. O modo "olho
  calibrado 1:1" vem depois.
* Modo "olho calibrado 1:1": FOV = ângulo real do monitor na vista do usuário, exposição travada
  por luminância do monitor (nits), passo de pixel e distância de visão; precisa dos dados do
  monitor do dono.
* Memória de CPU: o app guarda `Vec<Star>` (48 B) de todo chunk carregado para estrelas próximas
  e seleção por clique; dá para manter só perto da câmera e regenerar sob demanda.
* Custo de CPU por quadro (~2 ms com ~7 mil chunks): culling e HUD ainda sem otimização.
* Teff por B−V é grosseira em gigantes; as distâncias das estrelas sem paralaxe são estatísticas
  (posterior do modelo), não medidas — Gaia resolveria.
* O excesso local de estrelas luminosas (Cinturão de Gould, ~1.5–2× a média do modelo para
  M_V < −4 dentro de 500 pc) e o déficit de gigantes do clump vermelho no modelo (~30%) seguem.
* Braços espirais perfeitamente regulares; falta irregularidade e a barra pouco aparece.
* Correção bolométrica de anãs frias está duplicada em `sv-catalog` e `sv-galaxy`; unificar em
  `sv-core`.
* Modo órbita, saída HDR, gamepad.
