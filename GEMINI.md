# Storage & File Location Rules

- **Never write to the `C:` drive** unless the user explicitly authorizes it first.
- Always store temporary files, caches, configs, logs, scratch files, and any other generated artifacts inside `local_data/` within this project directory, and ensure `local_data/` remains listed in `.gitignore`.
- Never default to `%TEMP%`, `%APPDATA%`, `%LOCALAPPDATA%`, `C:\Users\...`, or any other `C:\` path.
