use eframe::egui::{ColorImage, IconData};

const EMBEDDED_ICON_PNG: &[u8] = include_bytes!("../assets/icon_128.png");

fn decoded_icon_rgba() -> (Vec<u8>, u32, u32) {
    let img = image::load_from_memory(EMBEDDED_ICON_PNG)
        .expect("embedded assets/icon_128.png must be a valid PNG")
        .to_rgba8();
    let (w, h) = img.dimensions();
    (img.into_raw(), w, h)
}

pub fn viewport_icon() -> IconData {
    let (rgba, width, height) = decoded_icon_rgba();
    IconData {
        rgba,
        width,
        height,
    }
}

pub fn brand_color_image(_size: usize) -> ColorImage {
    let (rgba, width, height) = decoded_icon_rgba();
    ColorImage::from_rgba_unmultiplied([width as usize, height as usize], &rgba)
}
