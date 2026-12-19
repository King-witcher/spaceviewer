# spaceviewer

Simulador da Via Láctea em Rust + Vulkan (`ash`) + SDL3: estrelas reais do catálogo HYG perto do
Sol, estrelas procedurais determinísticas no resto da galáxia, brilho e cor físicos.
Desenho técnico em [docs/DESIGN.md](docs/DESIGN.md).

## Rodar

Requisitos: Rust, Vulkan SDK (`glslc`), CMake e MSVC (a SDL3 é compilada da fonte).

```
cargo run --release
cargo run --release -- --help
```

## Controles

| Entrada | Ação |
|---|---|
| W/S, A/D, R/F | frente/trás, esquerda/direita, cima/baixo |
| Q/E | rolar |
| arrastar com botão esquerdo | olhar em volta |
| roda do mouse | velocidade (×1.5 por passo) |
| Shift / Espaço / X | ×10 / frear / parar |
| V | velocidade automática (proporcional à distância da estrela mais próxima) |
| `[` `]` `\` | exposição −/+ 0.25 mag / padrão |
| clique | selecionar estrela |
| G / C / Backspace | voar até a selecionada (ou a mais próxima) / centralizar / desmarcar |
| H | voltar para perto do Sol |
| M / T / B / K | motion blur / tonemap / balanço de branco (Sol branco ↔ D65) / perfil compacto ↔ suave |
| P / U | poeira (extinção e avermelhamento) / luz não resolvida (estrelas fracas como brilho difuso) |
| I / L | instrumento (telescópio com 4 picos → olho → compacto) / limitar o brilho das estrelas muito brilhantes |
| N | filtro de estrelas: todas → catálogo HYG → Bayer/Flamsteed ou nome → só com nome próprio (também `--filter todas\|catalogo\|bayer\|nome`) |
| F1 / F11 / F12 / Esc | HUD / tela cheia / screenshot em `screenshots/` / sair |

## Testes e medições

```
cargo test --workspace --release
cargo run --release -- --bench 600 --res 2560x1440
cargo run --release -- --screenshot foto.png --look 0,0 --m-white 7
cargo run --release -p sv-render --example starfield -- --selftest
cargo run --release -p sv-galaxy --example diagnostics
```

Dados: `data/hyg/` contém o HYG Database v4.1 (CC BY-SA 4.0, ver `data/hyg/README.md`).
