# spaceviewer

Simulador da Via Láctea em Rust + Vulkan (`ash`) + SDL3: estrelas reais do catálogo HYG perto do
Sol, estrelas procedurais determinísticas no resto da galáxia, brilho e cor físicos.
Desenho técnico em [docs/DESIGN.md](docs/DESIGN.md).

## Rodar

Requisitos: Rust, Vulkan SDK (`glslc`), CMake e um compilador C (a SDL3 é compilada da fonte):
MSVC no Windows; no macOS, as Command Line Tools do Xcode.

**macOS (Apple Silicon):** instale o [Vulkan SDK da LunarG](https://vulkan.lunarg.com/sdk/home#mac)
marcando a instalação global (põe `libvulkan`, MoltenVK e `glslc` em `/usr/local`) e o CMake
(`brew install cmake`). O Vulkan roda sobre o Metal pelo MoltenVK; o loader é carregado em tempo de
execução de `$VULKAN_SDK/lib`, `/usr/local/lib` ou `/opt/homebrew/lib` (`SDL_VULKAN_LIBRARY` aponta
outro arquivo). Em telas Retina a imagem sai na resolução nativa. F11/F12 no Mac costumam ser do
sistema: use fn+F11 / fn+F12.

```
cargo run --release
cargo run --release -- --help
```

## Controles

Abre em tela cheia (sem borda); `--windowed` (com `--res LxA`) abre em janela. A tela fica limpa:
velocidade-destino embaixo no centro, fps/CPU no canto superior direito, o filtro de estrelas no
superior esquerdo (com as constelações: figuras, limites e nomes) e, com uma estrela selecionada, a ficha
dela à direita.

| Entrada | Ação |
|---|---|
| W/S, A/D, R/F | frente/trás, esquerda/direita, cima/baixo |
| Q/E | rolar |
| arrastar com botão esquerdo | olhar em volta |
| roda do mouse | velocidade (×1.5 por passo) |
| Shift / Espaço / X | ×10 / frear / parar |
| V | velocidade automática (proporcional à distância da estrela mais próxima) |
| `[` `]` `\` | exposição −/+ 0.25 mag / padrão (com a exposição automática: compensação) |
| clique | selecionar estrela (abre a ficha; × ou Backspace fecha) |
| G / C / Backspace | voar até a selecionada (ou a mais próxima) / centralizar / desmarcar |
| H | voltar para perto do Sol |
| M / B | motion blur / cor vista do espaço ⇄ cor vista da Terra |
| P / U | poeira (extinção e avermelhamento) / luz não resolvida (estrelas fracas como brilho difuso) |
| I | instrumento: Hubble fiel (4 picos) ⇄ olho fiel; também `--instrument telescopio\|olho` |
| N | quais estrelas aparecem: todas → catálogo HYG → Bayer/Flamsteed ou nome → só com nome próprio (também `--filter todas\|catalogo\|bayer\|nome`) |
| L / K | constelações: figuras (linhas entre as estrelas) / limites (a região de cada uma); fica destacada a que está sob o mouse ou a da estrela selecionada |
| Esc | menu de configurações (pausa a navegação; tem o botão Sair) |
| F1 / F2 / F3 | ajuda / esconder toda a interface / painel técnico (m_lim, blocos, tempos de GPU) |
| F11 / F12 | tela cheia / screenshot em `screenshots/` |

Configurações (Esc) ficam em `%APPDATA%\spaceviewer\settings.txt` (macOS:
`~/Library/Application Support/spaceviewer/settings.txt`) (`chave = valor`; apague para voltar
aos padrões). Opções da linha de comando valem só para aquela execução; `--hidden`/`--screenshot`/`--bench`
não leem nem gravam o arquivo. Padrões: tela cheia, motion blur ligado, cor vista do espaço, exposição
manual (m 3). A exposição automática (`--auto-exposure`) adapta-se à luz para onde se olha, entre um
limite mais escuro e um mais claro, com tempos diferentes para clarear e escurecer.

Capturas da interface: `--screenshot f.png` aceita `--select Sirius [--approach 0.05]`, `--open-settings`,
`--show-help`, `--debug-overlay` e `--constellations figuras,limites,nomes`.

## Testes e medições

```
cargo test --workspace --release
cargo run --release -- --bench 600 --res 2560x1440
cargo run --release -- --screenshot foto.png --look 0,0 --m-white 7
cargo run --release -p sv-render --example starfield -- --selftest
cargo run --release -p sv-galaxy --example diagnostics
```

Dados: `data/hyg/` contém o HYG Database v4.1 (CC BY-SA 4.0, ver `data/hyg/README.md`).
`data/constellations/` contém as figuras e os limites das constelações do d3-celestial (BSD, ver
`data/constellations/README.md`).
