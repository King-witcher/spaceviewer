//! Constelações por cima do céu: figuras (linhas entre as estrelas, presas às posições 3D reais),
//! limites da IAU (no infinito, como direções vistas do Sol), nomes e a região destacada (a que
//! está sob o mouse ou a da estrela selecionada), preenchida.
//!
//! Tudo é projetado só pela direção a partir da câmera: um segmento 3D entre duas estrelas e o
//! arco entre as duas direções cobrem os mesmos raios, então basta a corda entre os vetores
//! unitários, cortada no plano `z = −NEAR` da câmera.

use glam::{DMat3, DVec3};
use sv_catalog::{Catalog, Constellations};
use sv_render::egui::{self, Align2, Color32, FontId, Pos2, Rect, Shape, Stroke, Vec2};

use super::{outlined, semibold};

/// Corte perto do plano da tela: direções com `z > −NEAR` (câmera olhando para −z) não entram.
/// Um ponto em `z = −0.02` cai a ~50 distâncias focais do centro, longe de qualquer tela.
const NEAR: f64 = 0.02;
/// Folga (pontos) do retângulo de corte em volta da tela.
const MARGIN: f32 = 40.0;
/// Espaço (pontos) entre o fim de uma linha da figura e a estrela.
const GAP: f32 = 5.0;

const FIG: Color32 = Color32::from_rgba_premultiplied(56, 86, 130, 130);
const FIG_HI: Color32 = Color32::from_rgba_premultiplied(140, 190, 245, 235);
const BOUND: Color32 = Color32::from_rgba_premultiplied(88, 66, 38, 115);
const BOUND_HI: Color32 = Color32::from_rgba_premultiplied(220, 175, 105, 220);
const FILL_HI: Color32 = Color32::from_rgba_premultiplied(16, 13, 8, 16);
const NAME: Color32 = Color32::from_rgba_premultiplied(120, 145, 185, 185);
const NAME_HI: Color32 = Color32::from_rgb(235, 225, 200);

/// Câmera para projetar direções na tela (pontos do egui).
#[derive(Clone, Copy, Debug)]
pub struct SkyView {
    pub cam: DVec3,
    /// Mundo → câmera (olhando para −z, +y para cima).
    pub view: DMat3,
    /// Tamanho da tela em pontos.
    pub size: Vec2,
    /// Pontos por unidade do plano de projeção (`0.5·altura / tan(fov_y/2)`).
    pub focal: f64,
}

impl SkyView {
    fn project(&self, c: DVec3) -> Pos2 {
        let s = self.focal / -c.z;
        Pos2::new((0.5 * self.size.x as f64 + c.x * s) as f32, (0.5 * self.size.y as f64 - c.y * s) as f32)
    }

    fn clip_rect(&self) -> Rect {
        Rect::from_min_size(Pos2::ZERO, self.size).expand(MARGIN)
    }
}

/// O que desenhar.
pub struct Overlay<'a> {
    pub data: &'a Constellations,
    pub catalog: &'a Catalog,
    pub view: SkyView,
    pub figures: bool,
    pub bounds: bool,
    pub names: bool,
    /// Constelação destacada (índice em `data.list`).
    pub highlight: Option<usize>,
    /// Ponteiro do mouse sobre o céu, para escrever o nome da destacada ao lado.
    pub pointer: Option<Pos2>,
}

/// Corta o segmento entre as direções `a` e `b` (coordenadas de câmera) no semiespaço
/// `z ≤ −NEAR`. Devolve os novos extremos e se cada um foi cortado.
fn clip_near(a: DVec3, b: DVec3) -> Option<(DVec3, DVec3, bool, bool)> {
    let (ina, inb) = (a.z <= -NEAR, b.z <= -NEAR);
    match (ina, inb) {
        (true, true) => Some((a, b, false, false)),
        (false, false) => None,
        _ => {
            let t = (-NEAR - a.z) / (b.z - a.z);
            let m = a + (b - a) * t;
            if ina {
                Some((a, m, false, true))
            } else {
                Some((m, b, true, false))
            }
        }
    }
}

/// Liang–Barsky: corta o segmento 2D no retângulo. Devolve os extremos e se cada um foi cortado.
fn clip_rect(p: Pos2, q: Pos2, r: Rect) -> Option<(Pos2, Pos2, bool, bool)> {
    let d = q - p;
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (den, num) in [(-d.x, p.x - r.min.x), (d.x, r.max.x - p.x), (-d.y, p.y - r.min.y), (d.y, r.max.y - p.y)] {
        if den == 0.0 {
            if num < 0.0 {
                return None;
            }
        } else {
            let t = num / den;
            if den < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    (t0 <= t1).then(|| (p + d * t0, p + d * t1, t0 > 0.0, t1 < 1.0))
}

/// Polilinha de direções (mundo) → trechos visíveis na tela.
fn polyline(v: &SkyView, dirs: &[DVec3], stroke: Stroke, out: &mut Vec<Shape>) {
    let rect = v.clip_rect();
    let mut run: Vec<Pos2> = Vec::new();
    let flush = |run: &mut Vec<Pos2>, out: &mut Vec<Shape>| {
        if run.len() >= 2 {
            out.push(Shape::line(std::mem::take(run), stroke));
        }
        run.clear();
    };
    for w in dirs.windows(2) {
        let (a, b) = (v.view * w[0], v.view * w[1]);
        let Some((a, b, cut_a, cut_b)) = clip_near(a, b) else {
            flush(&mut run, out);
            continue;
        };
        let Some((p, q, cut_p, cut_q)) = clip_rect(v.project(a), v.project(b), rect) else {
            flush(&mut run, out);
            continue;
        };
        if cut_a || cut_p || run.last().is_none_or(|l| l.distance(p) > 0.5) {
            flush(&mut run, out);
            run.push(p);
        }
        run.push(q);
        if cut_b || cut_q {
            flush(&mut run, out);
        }
    }
    flush(&mut run, out);
}

/// Sutherland–Hodgman de um polígono contra um semiplano `f(p) ≥ 0` (f afim).
fn clip_poly<T: Copy>(poly: &[T], f: impl Fn(T) -> f64, lerp: impl Fn(T, T, f64) -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(poly.len() + 4);
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (fa, fb) = (f(a), f(b));
        if fa >= 0.0 {
            out.push(a);
        }
        if (fa >= 0.0) != (fb >= 0.0) {
            out.push(lerp(a, b, fa / (fa - fb)));
        }
    }
    out
}

/// Triangulação por orelhas de um polígono simples (qualquer orientação). Índices em `pts`.
fn ear_clip(pts: &[Pos2]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let cross = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let area: f32 = (0..n).map(|i| {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        a.x * b.y - b.x * a.y
    }).sum();
    let sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let mut idx: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n);
    let mut guard = 0;
    while idx.len() > 3 && guard < 4 * n {
        guard += 1;
        let m = idx.len();
        let mut cut = None;
        for k in 0..m {
            let (ia, ib, ic) = (idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]);
            let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
            if sign * cross(a, b, c) <= 0.0 {
                continue; // reflexo ou degenerado
            }
            let inside = idx.iter().any(|&j| {
                if j == ia || j == ib || j == ic {
                    return false;
                }
                let p = pts[j];
                // na borda também bloqueia (um vértice reflexo sobre a diagonal)
                p != a && p != b && p != c && sign * cross(a, b, p) >= 0.0 && sign * cross(b, c, p) >= 0.0 && sign * cross(c, a, p) >= 0.0
            });
            if !inside {
                cut = Some(k);
                break;
            }
        }
        // Sem orelha (polígono degenerado pelo corte): tira um vértice mesmo assim.
        let k = cut.unwrap_or(0);
        let m = idx.len();
        if cut.is_some() {
            tris.push([idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]]);
        }
        idx.remove(k);
    }
    if idx.len() == 3 {
        tris.push([idx[0], idx[1], idx[2]]);
    }
    tris
}

/// Região preenchida de um anel (direções de mundo).
fn fill_ring(v: &SkyView, ring: &[DVec3], color: Color32, out: &mut Vec<Shape>) {
    let cam: Vec<DVec3> = ring.iter().map(|d| v.view * *d).collect();
    let front = clip_poly(&cam, |p| -NEAR - p.z, |a, b, t| a + (b - a) * t);
    if front.len() < 3 {
        return;
    }
    let mut pts: Vec<Pos2> = front.iter().map(|c| v.project(*c)).collect();
    let r = v.clip_rect();
    let lerp = |a: Pos2, b: Pos2, t: f64| a + (b - a) * t as f32;
    pts = clip_poly(&pts, |p| (p.x - r.min.x) as f64, lerp);
    pts = clip_poly(&pts, |p| (r.max.x - p.x) as f64, lerp);
    pts = clip_poly(&pts, |p| (p.y - r.min.y) as f64, lerp);
    pts = clip_poly(&pts, |p| (r.max.y - p.y) as f64, lerp);
    pts.dedup_by(|a, b| a.distance(*b) < 0.25);
    let tris = ear_clip(&pts);
    if tris.is_empty() {
        return;
    }
    let mut mesh = egui::Mesh::default();
    for p in &pts {
        mesh.colored_vertex(*p, color);
    }
    for [a, b, c] in tris {
        mesh.add_triangle(a as u32, b as u32, c as u32);
    }
    out.push(Shape::mesh(mesh));
}

/// Linhas da figura de uma constelação.
fn figure(o: &Overlay, k: usize, stroke: Stroke, out: &mut Vec<Shape>) {
    let v = &o.view;
    let rect = v.clip_rect();
    for seg in &o.data.list[k].segments {
        let a = v.view * seg[0].dir_from(o.catalog, v.cam);
        let b = v.view * seg[1].dir_from(o.catalog, v.cam);
        let Some((a, b, cut_a, cut_b)) = clip_near(a, b) else { continue };
        let Some((mut p, mut q, cut_p, cut_q)) = clip_rect(v.project(a), v.project(b), rect) else { continue };
        let len = p.distance(q);
        // Vão em volta das estrelas (não nos pontos cortados).
        let gap_p = if cut_a || cut_p { 0.0 } else { GAP };
        let gap_q = if cut_b || cut_q { 0.0 } else { GAP };
        if len <= gap_p + gap_q + 1.0 {
            continue;
        }
        let d = (q - p) / len;
        p += d * gap_p;
        q -= d * gap_q;
        out.push(Shape::line_segment([p, q], stroke));
    }
}

/// Onde escrever o nome: no meio da figura vista da câmera (acompanha a figura quando ela se
/// deforma longe do Sol) ou, sem figuras, no ponto de rótulo da região.
fn label_dir(o: &Overlay, k: usize) -> DVec3 {
    let c = &o.data.list[k];
    if o.figures && !c.segments.is_empty() {
        let pts = c.figure_points();
        pts.iter().fold(DVec3::ZERO, |s, p| s + p.dir_from(o.catalog, o.view.cam)).normalize_or(c.label_dir)
    } else {
        c.label_dir
    }
}

pub fn draw(painter: &egui::Painter, o: &Overlay) {
    if !o.figures && !o.bounds {
        return;
    }
    let v = &o.view;
    let mut shapes: Vec<Shape> = Vec::new();

    // Região destacada: preenchimento e contorno.
    if let Some(h) = o.highlight {
        for r in &o.data.list[h].rings {
            fill_ring(v, &r.points, FILL_HI, &mut shapes);
        }
    }
    if o.bounds {
        let st = Stroke::new(1.0, BOUND);
        for arc in &o.data.boundary_arcs {
            polyline(v, arc, st, &mut shapes);
        }
    }
    if let Some(h) = o.highlight {
        for r in &o.data.list[h].rings {
            let mut p = r.points.clone();
            p.push(p[0]);
            polyline(v, &p, Stroke::new(1.6, BOUND_HI), &mut shapes);
        }
    }
    if o.figures {
        let st = Stroke::new(1.1, FIG);
        for k in 0..o.data.list.len() {
            if Some(k) != o.highlight {
                figure(o, k, st, &mut shapes);
            }
        }
        if let Some(h) = o.highlight {
            figure(o, h, Stroke::new(1.7, FIG_HI), &mut shapes);
        }
    }
    painter.extend(shapes);

    // Nomes.
    let screen = Rect::from_min_size(Pos2::ZERO, v.size);
    if o.names {
        for (k, c) in o.data.list.iter().enumerate() {
            let d = v.view * label_dir(o, k);
            if d.z > -0.2 {
                continue;
            }
            let p = v.project(d);
            if !screen.expand(60.0).contains(p) {
                continue;
            }
            let hi = Some(k) == o.highlight;
            let (font, col) = if hi { (semibold(15.0), NAME_HI) } else { (FontId::proportional(12.5), NAME) };
            outlined(painter, p, Align2::CENTER_CENTER, c.name, font, col);
        }
    }
    // Nome da destacada ao lado do mouse.
    if let (Some(h), Some(ptr)) = (o.highlight, o.pointer) {
        let c = &o.data.list[h];
        let text = format!("{}  ·  {}", c.name, c.latin);
        outlined(painter, ptr + Vec2::new(16.0, 14.0), Align2::LEFT_TOP, &text, FontId::proportional(13.0), NAME_HI);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sv_catalog::FigurePoint;

    #[test]
    fn ear_clip_concave() {
        // "L" em qualquer orientação: 6 vértices, 4 triângulos, área conservada.
        let l = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        for rev in [false, true] {
            let mut pts: Vec<Pos2> = l.iter().map(|&(x, y)| Pos2::new(x, y)).collect();
            if rev {
                pts.reverse();
            }
            let tris = ear_clip(&pts);
            assert_eq!(tris.len(), 4);
            let area: f32 = tris
                .iter()
                .map(|t| {
                    let (a, b, c) = (pts[t[0]], pts[t[1]], pts[t[2]]);
                    0.5 * ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs()
                })
                .sum();
            assert!((area - 3.0).abs() < 1e-5, "{area}");
        }
    }

    #[test]
    fn clipping() {
        let r = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(10.0, 10.0));
        let (p, q, cp, cq) = clip_rect(Pos2::new(-5.0, 5.0), Pos2::new(5.0, 5.0), r).unwrap();
        assert!(cp && !cq && p.x == 0.0 && q.x == 5.0);
        assert!(clip_rect(Pos2::new(-5.0, -5.0), Pos2::new(-1.0, 20.0), r).is_none());
        let (a, b, ca, cb) = clip_near(DVec3::new(0.0, 0.0, -1.0), DVec3::new(1.0, 0.0, 1.0)).unwrap();
        assert!(!ca && cb && a.z == -1.0 && (b.z + NEAR).abs() < 1e-12);
        assert!(clip_near(DVec3::Z, DVec3::X).is_none());
        // FigurePoint no infinito: a direção não depende da câmera.
        let cat = Catalog::default();
        let d = FigurePoint::Dir(DVec3::Y);
        assert_eq!(d.dir_from(&cat, DVec3::new(5.0, 1.0, 2.0)), DVec3::Y);
    }
}
