#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod batch_store;
mod config;
mod decoders;
mod gemini;
mod icon;
mod pipeline;
mod prompts;

use app::PerceptionApp;
use eframe::egui;
use std::sync::Arc;

fn main() -> eframe::Result<()> {
    let app_icon = Arc::new(icon::viewport_icon());

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Nano Banana 3 — Visual Perception Studio")
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([840.0, 580.0])
            .with_decorations(false)
            .with_resizable(true)
            .with_icon(app_icon)
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "Nano Banana 3 — Visual Perception Studio",
        options,
        Box::new(|cc| Ok(Box::new(PerceptionApp::new(cc)))),
    )
}
