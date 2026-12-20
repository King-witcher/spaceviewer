//! Cache binário do catálogo convertido (`data/cache/hyg.bin`).
//!
//! Layout (little-endian, sem alinhamento):
//! ```text
//! cabeçalho (52 bytes):
//!   magic "SVHYGCAT" | versão u32 | n_estrelas u32 | tamanho_fonte u64 | mtime_s u64
//!   | mtime_ns u32 | tamanho_blob u32 | impressão digital da conversão u64 | n_sem_paralaxe u32
//! estrelas  (n × 40): pos [f64; 3] | lum_v f32 | teff f32 | raio f32 | kind u8 | 3 × 0
//! nomes     ((n + u) × 40): hyg_id u32 | hip u32 | hd u32 | hr u32 (0 = ausente) | dist f64
//!                     | mag f32 | B−V f32 (NaN = ausente) | constelação u8 | len(proper) u8
//!                     | len(bf) u8 | len(gliese) u8 | len(spect) u8 | flags u8 (1 = distância
//!                     estimada) | 2 × 0
//! sem paralaxe (u × 24): direção equatorial [f64; 3]
//! blob      (tamanho_blob): textos UTF-8 concatenados na ordem proper, bf, gliese, spect
//! ```
//! O arquivo é lido de uma vez e decodificado em passada única; `catalog_index` não é gravado
//! (é a posição). Um cache de outra versão, de outro arquivo-fonte, de outra conversão (ver
//! [`conversion_fingerprint`]) ou truncado é ignorado.

use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{bail, ensure, Context, Result};
use glam::DVec3;
use sv_core::{Star, StarKind};

use crate::{constellation_code, constellation_from_code, Catalog, StarNames, Unplaced};

const MAGIC: &[u8; 8] = b"SVHYGCAT";
/// Versão do layout do arquivo. Mudanças na CONVERSÃO não precisam mexer aqui: são detectadas
/// por [`conversion_fingerprint`].
pub(crate) const FORMAT_VERSION: u32 = 3;

const HEADER_LEN: usize = 52;
const STAR_LEN: usize = 40;
const NAME_LEN: usize = 40;
const DIR_LEN: usize = 24;

/// Impressão digital do código de conversão: converte uma grade fixa de linhas sintéticas
/// (todas as combinações de brilho, cor e tipo espectral que exercitam os ramos de
/// `hyg::convert_row`) e faz o hash dos resultados. Qualquer mudança de comportamento — aqui ou
/// em `sv-core` (`SUN_POS`, matriz equatorial→galáctica, BC, Teff de B−V, M_V do Sol…) — muda o
/// valor e invalida os caches existentes, sem depender de alguém lembrar de subir uma versão.
/// Custa ~0.1 ms.
pub(crate) fn conversion_fingerprint() -> u64 {
    const SPECTS: [&str; 12] = ["", "O8V", "B2V", "A0m...", "F5IV-V", "G2V", "K0III", "K5", "M2Ib", "M4V", "sdM1", "DA2"];
    const COLORS: [Option<f64>; 6] = [None, Some(-0.2), Some(0.3), Some(0.65), Some(1.0), Some(1.6)];
    const ABSMAGS: [f64; 7] = [-6.0, -2.0, 1.0, 4.0, 8.0, 12.0, 15.0];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut hash_star = |s: &Star| {
        for c in s.pos.to_array() {
            mix(&c.to_le_bytes());
        }
        mix(&s.lum_v.to_le_bytes());
        mix(&s.teff.to_le_bytes());
        mix(&s.radius_rsun.to_le_bytes());
        mix(&[s.kind as u8]);
    };
    hash_star(&crate::hyg::sun_entry(None).0);
    for spect in SPECTS {
        for ci in COLORS {
            for absmag in ABSMAGS {
                let row = crate::hyg::HygRow {
                    id: 1,
                    dist: 14.0,
                    absmag: Some(absmag),
                    spect,
                    ci,
                    xyz: Some([4.0, -6.0, 12.0]),
                    ..Default::default()
                };
                if let Some((s, _)) = crate::hyg::convert_row(&row) {
                    hash_star(&s);
                }
            }
        }
    }
    h
}

/// Identidade do arquivo-fonte (tamanho e data de modificação) e do código de conversão: se
/// qualquer um mudar, o cache é refeito.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceStamp {
    pub len: u64,
    pub mtime_secs: u64,
    pub mtime_nanos: u32,
    pub conversion: u64,
}

impl SourceStamp {
    pub fn from_metadata(meta: &std::fs::Metadata) -> SourceStamp {
        let (mtime_secs, mtime_nanos) = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| (d.as_secs(), d.subsec_nanos()))
            .unwrap_or((0, 0));
        SourceStamp { len: meta.len(), mtime_secs, mtime_nanos, conversion: conversion_fingerprint() }
    }
}

fn kind_from_u8(v: u8) -> Option<StarKind> {
    Some(match v {
        0 => StarKind::MainSequence,
        1 => StarKind::Subgiant,
        2 => StarKind::Giant,
        3 => StarKind::Supergiant,
        4 => StarKind::WhiteDwarf,
        5 => StarKind::BrownDwarf,
        _ => return None,
    })
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn f64_at(b: &[u8], o: usize) -> f64 {
    f64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Serializa o catálogo. Falha se algum texto passar de 255 bytes ou o blob de 4 GiB.
pub(crate) fn encode(stamp: &SourceStamp, cat: &Catalog) -> Result<Vec<u8>> {
    ensure!(cat.stars.len() == cat.names.len(), "catálogo desalinhado");
    let n = cat.stars.len();
    ensure!(n <= u32::MAX as usize, "catálogo grande demais");
    let u = cat.unplaced.len();
    ensure!(u <= u32::MAX as usize, "catálogo grande demais");
    let all_names = || cat.names.iter().chain(cat.unplaced.iter().map(|p| &p.names));
    let blob_len: usize = all_names().map(|m| m.proper.len() + m.bf.len() + m.gliese.len() + m.spect.len()).sum();
    ensure!(blob_len <= u32::MAX as usize, "blob de nomes grande demais");

    let mut out = Vec::with_capacity(HEADER_LEN + n * STAR_LEN + (n + u) * NAME_LEN + u * DIR_LEN + blob_len);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&stamp.len.to_le_bytes());
    out.extend_from_slice(&stamp.mtime_secs.to_le_bytes());
    out.extend_from_slice(&stamp.mtime_nanos.to_le_bytes());
    out.extend_from_slice(&(blob_len as u32).to_le_bytes());
    out.extend_from_slice(&stamp.conversion.to_le_bytes());
    out.extend_from_slice(&(u as u32).to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_LEN);

    for s in &cat.stars {
        for c in s.pos.to_array() {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out.extend_from_slice(&s.lum_v.to_le_bytes());
        out.extend_from_slice(&s.teff.to_le_bytes());
        out.extend_from_slice(&s.radius_rsun.to_le_bytes());
        out.extend_from_slice(&[s.kind as u8, 0, 0, 0]);
    }
    for m in all_names() {
        let len8 = |s: &str| u8::try_from(s.len()).map_err(|_| anyhow::anyhow!("texto com mais de 255 bytes: {s:?}"));
        out.extend_from_slice(&m.hyg_id.to_le_bytes());
        for id in [m.hip, m.hd, m.hr] {
            out.extend_from_slice(&id.unwrap_or(0).to_le_bytes());
        }
        out.extend_from_slice(&m.dist_pc.to_le_bytes());
        out.extend_from_slice(&m.mag.to_le_bytes());
        out.extend_from_slice(&m.ci.unwrap_or(f32::NAN).to_le_bytes());
        out.extend_from_slice(&[
            constellation_code(m.con),
            len8(&m.proper)?,
            len8(&m.bf)?,
            len8(&m.gliese)?,
            len8(&m.spect)?,
            m.dist_estimated as u8,
            0,
            0,
        ]);
    }
    for p in &cat.unplaced {
        for c in p.dir_eq.to_array() {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for m in all_names() {
        for s in [&m.proper, &m.bf, &m.gliese, &m.spect] {
            out.extend_from_slice(s.as_bytes());
        }
    }
    Ok(out)
}

/// Decodifica um cache. `Ok(None)` = cache íntegro mas de outra versão ou de outro arquivo-fonte.
pub(crate) fn decode(bytes: &[u8], stamp: &SourceStamp) -> Result<Option<Catalog>> {
    ensure!(bytes.len() >= HEADER_LEN && &bytes[..8] == MAGIC, "cabeçalho inválido");
    if u32_at(bytes, 8) != FORMAT_VERSION {
        return Ok(None);
    }
    let n = u32_at(bytes, 12) as usize;
    let found = SourceStamp {
        len: u64_at(bytes, 16),
        mtime_secs: u64_at(bytes, 24),
        mtime_nanos: u32_at(bytes, 32),
        conversion: u64_at(bytes, 40),
    };
    if found != *stamp {
        return Ok(None);
    }
    let blob_len = u32_at(bytes, 36) as usize;
    let u = u32_at(bytes, 48) as usize;
    let stars_end = HEADER_LEN + n * STAR_LEN;
    let names_end = stars_end + (n + u) * NAME_LEN;
    let dirs_end = names_end + u * DIR_LEN;
    ensure!(bytes.len() == dirs_end + blob_len, "tamanho inesperado (arquivo truncado?)");
    let blob = std::str::from_utf8(&bytes[dirs_end..]).context("blob de nomes não é UTF-8")?;

    let mut stars = Vec::with_capacity(n);
    for (i, r) in bytes[HEADER_LEN..stars_end].chunks_exact(STAR_LEN).enumerate() {
        let Some(kind) = kind_from_u8(r[36]) else { bail!("tipo de estrela inválido no registro {i}") };
        stars.push(Star {
            pos: DVec3::new(f64_at(r, 0), f64_at(r, 8), f64_at(r, 16)),
            lum_v: f32_at(r, 24),
            teff: f32_at(r, 28),
            radius_rsun: f32_at(r, 32),
            kind,
            catalog_index: i as u32,
        });
    }

    let mut names = Vec::with_capacity(n + u);
    let mut cursor = 0usize;
    let mut take = |len: u8| -> Result<String> {
        let end = cursor + len as usize;
        let s = blob.get(cursor..end).context("blob de nomes inconsistente")?;
        cursor = end;
        Ok(s.to_owned())
    };
    let id = |v: u32| (v != 0).then_some(v);
    for r in bytes[stars_end..names_end].chunks_exact(NAME_LEN) {
        let proper = take(r[33])?;
        let bf = take(r[34])?;
        let gliese = take(r[35])?;
        let spect = take(r[36])?;
        let ci = f32_at(r, 28);
        names.push(StarNames {
            hyg_id: u32_at(r, 0),
            proper,
            bf,
            hip: id(u32_at(r, 4)),
            hd: id(u32_at(r, 8)),
            hr: id(u32_at(r, 12)),
            gliese,
            con: constellation_from_code(r[32]),
            spect,
            mag: f32_at(r, 24),
            ci: (!ci.is_nan()).then_some(ci),
            dist_pc: f64_at(r, 16),
            dist_estimated: r[37] & 1 != 0,
        });
    }
    ensure!(cursor == blob.len(), "blob de nomes com sobra");
    let unplaced_names = names.split_off(n);
    let unplaced = bytes[names_end..dirs_end]
        .chunks_exact(DIR_LEN)
        .zip(unplaced_names)
        .map(|(r, names)| Unplaced { dir_eq: DVec3::new(f64_at(r, 0), f64_at(r, 8), f64_at(r, 16)), names })
        .collect();
    Ok(Some(Catalog { stars, names, unplaced, dereddened: false }))
}

/// Lê o cache em `path`. `Ok(None)` se não existir ou estiver desatualizado.
pub(crate) fn read(path: &Path, stamp: &SourceStamp) -> Result<Option<Catalog>> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("lendo {}", path.display())),
    };
    decode(&bytes, stamp)
}

/// Grava o cache de forma atômica (arquivo temporário + rename), criando o diretório.
pub(crate) fn write(path: &Path, stamp: &SourceStamp, cat: &Catalog) -> Result<()> {
    let bytes = encode(stamp, cat)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("criando {}", dir.display()))?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp{}", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, &bytes).with_context(|| format!("gravando {}", tmp.display()))?;
    std::fs::rename(&tmp, path).inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| format!("renomeando para {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Catalog {
        let csv = "id,hip,hd,hr,gl,bf,proper,dist,mag,absmag,spect,ci,x,y,z,con\n\
                   0,,,,,,Sol,0.0,-26.7,4.85,G2V,0.656,0.000005,0.0,0.0,\n\
                   7,32349,48915,2491,Gl 244A,\"9Alp CMa\",Sirius,2.6371,-1.44,1.454,A0m...,0.009,-0.494323,2.476731,-0.758485,CMa\n\
                   8,,,,NN 3001,,,10.0,12.0,12.0,DA4,,10.0,0.0,0.0,\n\
                   9,9,,,,,Estrela Ω,20.0,8.0,6.495,K5V,1.15,0.0,20.0,0.0,Oct\n\
                   10,10,,,,,Longe,100000.0,6.5,,B1Ia,0.2,0.0,0.0,100000.0,Cyg\n";
        crate::hyg::parse_csv(csv).unwrap()
    }

    const STAMP: SourceStamp = SourceStamp { len: 1234, mtime_secs: 99, mtime_nanos: 7, conversion: 0xabcd };

    #[test]
    fn fingerprint_is_stable_and_nontrivial() {
        let a = conversion_fingerprint();
        assert_eq!(a, conversion_fingerprint());
        assert_ne!(a, 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn roundtrip() {
        let cat = sample();
        assert_eq!(cat.len(), 4);
        let bytes = encode(&STAMP, &cat).unwrap();
        let back = decode(&bytes, &STAMP).unwrap().expect("mesmo carimbo");
        assert_eq!(back.stars, cat.stars);
        assert_eq!(back.names, cat.names);
        assert_eq!(back.names[3].proper, "Estrela Ω");
        assert_eq!(back.stars[2].kind, StarKind::WhiteDwarf);
        assert_eq!(back.unplaced, cat.unplaced);
        assert_eq!(back.unplaced.len(), 1);
        assert_eq!(back.unplaced[0].names.proper, "Longe");
        assert!(back.unplaced[0].names.dist_estimated);
        assert_eq!(back.names[1].ci, Some(0.009));
    }

    #[test]
    fn stale_or_corrupt() {
        let cat = sample();
        let bytes = encode(&STAMP, &cat).unwrap();
        // outro arquivo-fonte
        assert!(decode(&bytes, &SourceStamp { len: 1235, ..STAMP }).unwrap().is_none());
        assert!(decode(&bytes, &SourceStamp { mtime_secs: 100, ..STAMP }).unwrap().is_none());
        assert!(decode(&bytes, &SourceStamp { mtime_nanos: 8, ..STAMP }).unwrap().is_none());
        // outro código de conversão
        assert!(decode(&bytes, &SourceStamp { conversion: 0xabce, ..STAMP }).unwrap().is_none());
        // outra versão
        let mut v = bytes.clone();
        v[8] ^= 0xff;
        assert!(decode(&v, &STAMP).unwrap().is_none());
        // truncado, magic errado, tipo inválido
        assert!(decode(&bytes[..bytes.len() - 1], &STAMP).is_err());
        assert!(decode(&bytes[..20], &STAMP).is_err());
        let mut m = bytes.clone();
        m[0] = b'X';
        assert!(decode(&m, &STAMP).is_err());
        let mut k = bytes.clone();
        k[HEADER_LEN + 36] = 200;
        assert!(decode(&k, &STAMP).is_err());
        // comprimento de texto adulterado
        let mut l = bytes.clone();
        l[HEADER_LEN + 4 * STAR_LEN + 33] += 1;
        assert!(decode(&l, &STAMP).is_err());
    }
}
