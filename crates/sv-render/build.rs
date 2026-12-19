//! Compila os shaders GLSL de `shaders/` para SPIR-V em OUT_DIR com glslc (-O).
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_glslc() -> PathBuf {
    if let Ok(p) = std::env::var("GLSLC") {
        return PathBuf::from(p);
    }
    if let Ok(sdk) = std::env::var("VULKAN_SDK") {
        for sub in ["Bin", "bin"] {
            for exe in ["glslc.exe", "glslc"] {
                let p = Path::new(&sdk).join(sub).join(exe);
                if p.exists() {
                    return p;
                }
            }
        }
    }
    PathBuf::from("glslc")
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=GLSLC");
    // Espelho GLSL do modelo da galáxia (densidade, poeira, luz não resolvida): fonte única no
    // sv-galaxy, incluído pelos shaders; o crate NÃO depende do sv-galaxy em Rust.
    let galaxy_glsl = Path::new("../sv-galaxy/glsl");
    println!("cargo:rerun-if-changed=../sv-galaxy/glsl");
    println!("cargo:rerun-if-changed=../sv-galaxy/glsl/galaxy_model.glsl");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = find_glslc();
    let dir = Path::new("shaders");
    let mut entries: Vec<_> = std::fs::read_dir(dir).expect("shaders/").map(|e| e.unwrap().path()).collect();
    entries.sort();
    for path in entries {
        println!("cargo:rerun-if-changed={}", path.display());
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext != "vert" && ext != "frag" && ext != "comp" {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        // Os shaders de estrelas saem em duas variantes, uma por kernel (ver shaders/common.glsl):
        // <nome>.spv (COMPACT) e <nome>.gauss.spv (-DSV_GAUSSIAN).
        // O campo de extinção sai em R16F (padrão) e R32F (.r32f, GPU sem extended formats).
        let star = name.starts_with("star_") || name.starts_with("near");
        let variants: &[(&str, Option<&str>)] = if star {
            &[("", None), (".gauss", Some("-DSV_GAUSSIAN"))]
        } else if name == "ext_field.comp" {
            &[("", None), (".r32f", Some("-DSV_FIELD_R32F"))]
        } else {
            &[("", None)]
        };
        for (suffix, define) in variants {
            let dst = out.join(format!("{name}{suffix}.spv"));
            let mut cmd = Command::new(&glslc);
            cmd.arg("-O").arg("--target-env=vulkan1.3").arg("-Werror").arg("-I").arg(dir).arg("-I").arg(galaxy_glsl);
            if let Some(d) = define {
                cmd.arg(d);
            }
            let res = cmd
                .arg("-o")
                .arg(&dst)
                .arg(&path)
                .output()
                .unwrap_or_else(|e| panic!("não consegui executar glslc ({}): {e}", glslc.display()));
            if !res.status.success() {
                panic!(
                    "glslc falhou em {name}{suffix}:\n{}\n{}",
                    String::from_utf8_lossy(&res.stdout),
                    String::from_utf8_lossy(&res.stderr)
                );
            }
        }
    }
}
