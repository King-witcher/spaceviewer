# HYG Database v4.1

Arquivo: `hygdata_v41.csv.gz` (o CSV original, comprimido com `gzip -9` para ocupar menos espaço
no repositório; o `sv-catalog` lê `.csv` ou `.csv.gz`).

* **Origem:** https://github.com/astronexus/HYG-Database — `hyg/CURRENT/hygdata_v41.csv`
  (URL bruta: https://raw.githubusercontent.com/astronexus/HYG-Database/main/hyg/CURRENT/hygdata_v41.csv)
* **Versão:** HYG v4.1 (último commit do arquivo: 2024-08-17, `3bf37f4b2d5460e1278286320d1d62fab9b493c1`).
  119 626 linhas de estrelas (Hipparcos + Yale Bright Star Catalog + Gliese, com o Sol como id 0).
* **Baixado em:** 2026-12-18.
* **SHA-256 do CSV descomprimido:** `d9f69fd86bbf90a4e4d52b4c5c53eacfa6dfc0bfdef85bfd94f095e0bebe4ebd`
  (33 932 548 bytes).
* **Licença:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0),
  http://creativecommons.org/licenses/by-sa/4.0/ — ver `LICENSE.txt` (cópia do `hyg/CURRENT/LICENSE`).
  Atribuição: "HYG Database, David Nash / astronexus (https://www.astronexus.com/hyg)".
  Obras derivadas do *dado* (por exemplo, um catálogo convertido redistribuído) devem manter a
  mesma licença. O cache binário gerado (`data/cache/hyg.bin`) não é versionado.

Para atualizar: baixe a nova versão para esta pasta, ajuste o nome em `sv_catalog::HYG_FILE_NAMES`
se mudou, e o cache é regenerado automaticamente (invalidado por tamanho/mtime do arquivo).
