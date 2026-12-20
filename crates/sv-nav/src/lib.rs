//! Câmera e navegação estilo SpaceEngine — lógica pura, sem dependência de janela.
//!
//! O app converte teclado/mouse/gamepad em [`NavInput`] a cada quadro e chama
//! [`Controller::update`], que devolve a câmera atual e a câmera na abertura do obturador
//! (meio quadro antes) para o motion blur.
//!
//! Convenções:
//! * posições em pc no referencial de mundo de `sv-core` (`f64`);
//! * [`Camera::orient`] leva vetores do espaço da câmera para o mundo; no espaço da câmera
//!   +X é a direita, +Y é para cima e −Z é a frente (mão direita, como em OpenGL/Vulkan-view);
//! * não existe "chão": yaw, pitch e roll giram sempre em torno dos eixos LOCAIS da câmera,
//!   então não há gimbal lock nem polo privilegiado;
//! * tempos em segundos, velocidades em pc/s, ângulos em radianos.

mod autoexposure;
mod camera;
mod controller;
mod format;
mod prefs;
mod settings;

pub use camera::{Camera, HOME_DISTANCE_PC};
pub use controller::{
    CameraMotion, Controller, NavInput, NavTuning, BOOST_FACTOR, DEFAULT_SPEED, MAX_DT, MAX_SPEED, MIN_SPEED,
    SPEED_NOTCH_FACTOR, WORLD_LIMIT_PC,
};
pub use autoexposure::{
    meter, AutoExposure, AutoExposureConfig, LumHistogram, MeterTuning, Metering, Quantizer, AE_DEFAULT_MAX, AE_DEFAULT_MIN,
    AE_DEFAULT_TAU_BRIGHTEN, AE_DEFAULT_TAU_DARKEN, MAG_PER_STOP, METER_BINS,
};
pub use format::{format_distance, format_distance_ly, format_speed, C_PC_PER_S};
pub use prefs::Prefs;
pub use settings::{
    ViewSettings, WhiteBalance, DEFAULT_M_WHITE, EXPOSURE_STEP_MAG, M_WHITE_MAX, M_WHITE_MIN,
};
