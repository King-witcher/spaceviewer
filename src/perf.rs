//! Medidas de desempenho para o canto da tela: fps, tempos de quadro (CPU do app e GPU) e uso
//! de CPU do processo (amostrado ~4×/s pelo sistema operacional).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Amostras guardadas por série.
pub const HISTORY: usize = 120;
const CPU_PERIOD: Duration = Duration::from_millis(250);
const FPS_PERIOD: Duration = Duration::from_millis(500);

/// Série com tamanho limitado.
#[derive(Default)]
pub struct Series(pub VecDeque<f32>);

impl Series {
    pub fn push(&mut self, v: f32) {
        if self.0.len() >= HISTORY {
            self.0.pop_front();
        }
        self.0.push_back(v);
    }

    pub fn last(&self) -> f32 {
        self.0.back().copied().unwrap_or(0.0)
    }

    pub fn max(&self) -> f32 {
        self.0.iter().copied().fold(0.0, f32::max)
    }
}

pub struct Perf {
    /// Tempo de CPU do laço do app por quadro (ms), sem a espera pela GPU e pelo present.
    pub cpu_ms: Series,
    /// Tempo de GPU por quadro (ms).
    pub gpu_ms: Series,
    /// Intervalo entre quadros (ms).
    pub frame_ms: Series,
    /// CPU do processo (% da máquina inteira, como no Gerenciador de Tarefas).
    pub cpu_pct: Series,
    pub fps: f64,
    fps_frames: u32,
    fps_t0: Instant,
    cpu_last: Option<(Instant, f64)>,
    cores: f64,
}

impl Perf {
    pub fn new() -> Self {
        Perf {
            cpu_ms: Series::default(),
            gpu_ms: Series::default(),
            frame_ms: Series::default(),
            cpu_pct: Series::default(),
            fps: 0.0,
            fps_frames: 0,
            fps_t0: Instant::now(),
            cpu_last: None,
            cores: std::thread::available_parallelism().map_or(1, |n| n.get()) as f64,
        }
    }

    /// Registra um quadro: intervalo `dt` (s), CPU do app e GPU (ms).
    pub fn frame(&mut self, dt: f64, cpu_ms: f64, gpu_ms: f32) {
        self.frame_ms.push((dt * 1e3) as f32);
        self.cpu_ms.push(cpu_ms as f32);
        self.gpu_ms.push(gpu_ms);
        self.fps_frames += 1;
        let now = Instant::now();
        let el = now - self.fps_t0;
        if el >= FPS_PERIOD || self.fps == 0.0 && self.fps_frames >= 3 {
            self.fps = self.fps_frames as f64 / el.as_secs_f64().max(1e-6);
            self.fps_frames = 0;
            self.fps_t0 = now;
        }
        if self.cpu_last.map_or(true, |(t, _)| now - t >= CPU_PERIOD) {
            if let Some(cpu_s) = process_cpu_seconds() {
                if let Some((t, c)) = self.cpu_last {
                    let wall = (now - t).as_secs_f64();
                    self.cpu_pct.push((100.0 * (cpu_s - c) / (wall * self.cores)).clamp(0.0, 100.0) as f32);
                }
                self.cpu_last = Some((now, cpu_s));
            }
        }
    }

    pub fn has_cpu_pct(&self) -> bool {
        !self.cpu_pct.0.is_empty()
    }
}

/// Tempo de CPU (usuário + núcleo) gasto pelo processo até agora, em segundos.
#[cfg(windows)]
fn process_cpu_seconds() -> Option<f64> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, c: *mut FileTime, e: *mut FileTime, k: *mut FileTime, u: *mut FileTime) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
    // SAFETY: pseudo-handle do próprio processo; ponteiros para estruturas locais válidas.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return None;
    }
    let t = |f: &FileTime| ((f.high as u64) << 32 | f.low as u64) as f64 * 1e-7;
    Some(t(&k) + t(&u))
}

/// macOS (sem /proc): getrusage(RUSAGE_SELF).
#[cfg(target_os = "macos")]
fn process_cpu_seconds() -> Option<f64> {
    #[repr(C)]
    #[derive(Default)]
    struct TimeVal {
        sec: i64,
        usec: i32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct RUsage {
        utime: TimeVal,
        stime: TimeVal,
        rest: [i64; 14],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut RUsage) -> i32;
    }
    let mut r = RUsage::default();
    // SAFETY: RUSAGE_SELF (0) e ponteiro para uma `struct rusage` local com o layout do Darwin.
    if unsafe { getrusage(0, &mut r) } != 0 {
        return None;
    }
    let t = |v: &TimeVal| v.sec as f64 + v.usec as f64 * 1e-6;
    Some(t(&r.utime) + t(&r.stime))
}

#[cfg(not(any(windows, target_os = "macos")))]
fn process_cpu_seconds() -> Option<f64> {
    // /proc/self/stat: campos 14 e 15 (utime, stime) em ticks; assume 100 ticks/s.
    let s = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rest = &s[s.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ut: f64 = f.get(11)?.parse().ok()?;
    let st: f64 = f.get(12)?.parse().ok()?;
    Some((ut + st) / 100.0)
}
