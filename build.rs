fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");

    #[cfg(target_os = "windows")]
    {
        if std::path::Path::new("assets/icon.ico").exists() {
            let mut res = winresource::WindowsResource::new();
            res.set_icon("assets/icon.ico");
            res.set("ProductName", "Nano Banana Perception Studio");
            res.set(
                "FileDescription",
                "Promptable visual perception studio powered by Gemini Nano Banana 3",
            );
            if let Err(e) = res.compile() {
                println!("cargo:warning=Could not embed Windows icon resource: {e}");
            }
        }
    }
}
