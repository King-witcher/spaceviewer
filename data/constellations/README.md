# Constelações (d3-celestial)

Arquivos GeoJSON originais, sem modificação, do projeto d3-celestial de Olaf Frohn:

* `constellations.lines.json` — figuras (linhas entre estrelas), segundo as cartas da IAU com
  pequenos ajustes do autor. Vértices em RA/Dec J2000 (graus; RA de −180 a 180).
* `constellations.bounds.json` — limites oficiais das 88 constelações (Delporte 1930, em B1875),
  do *Catalogue of Constellation Boundary Data* (Davenhall & Leggett 1989, VizieR VI/49),
  com os vértices convertidos para J2000. Serpens tem duas partes (Caput e Cauda).
* `constellations.json` — nomes e posição do rótulo de cada constelação.

* **Origem:** https://github.com/ofrohn/d3-celestial — pasta `data/` (último commit dos arquivos:
  2020-03-20, `d2e20e104b86429d90ac8227a5b021262b45d75a`).
* **Baixado em:** 2026-12-20.
* **SHA-256:**
  * `constellations.lines.json` `294f66bef5d5cf50b1e17f16d2efa1d97a15131612c68dd935adef6e7373e13c`
  * `constellations.bounds.json` `f2e2687af6b20b24567879f838c21874d412efcc93ecc1966be07e78431cc196`
  * `constellations.json` `ab4ae692027cbc042c0d6791a84456a65eb7c55656107fd00c58ff6e55d4d8b2`
* **Licença:** BSD de 3 cláusulas, ver `LICENSE.txt` (cópia do `LICENSE` do d3-celestial).

Uso em `sv_catalog::constellations` (os arquivos entram no binário com `include_str!`):

* os vértices das figuras são casados com a estrela mais próxima do catálogo HYG (mesma direção
  vista do Sol), então as linhas ligam as posições 3D reais e se deformam quando a câmera sai de
  perto do Sol;
* cada aresta dos limites é um arco de RA ou de Dec constante em B1875: os vértices são levados de
  volta a B1875 (precessão IAU 1976), o arco é interpolado lá e os pontos voltam a J2000. Arestas
  repetidas entre constelações vizinhas são unidas para cada trecho ser desenhado uma vez só.
