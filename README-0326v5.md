# VIctory RDNA 4 Build 0326 v5

Compilación optimizada de **VIctory** (basada en `rx9070xt-tuned` / commit `8f27a1a`) — **Build 0326 v5** (28/11/2026).

> **Aviso:** Este repositorio y paquete contienen únicamente código fuente del runtime/traductor, binario compilado, scripts de lanzamiento y DLLs de AMD FidelityFX. **No incluye archivos de ningún juego, cachés ni partidas guardadas.**

## Contenido del paquete (`VIctory-RDNA4-0326v5.zip`)
- `bin/victory.exe` — Binario `release` compilado (`target-cpu=native`, Ryzen 7 9850X3D)
- `victory-config.ps1` — Configuración optimizada (RX 9070 XT · 2560x1440 · FSR 4.1.2 · Magpie XeSS FG x3)
- `launch-victory.ps1` — Script lanzador con precompilación de shaders
- `fidelityfx/` — DLLs de AMD FidelityFX DX12
- `source/VIctory-Belobug-AMD/` — Código fuente completo del build 0326 v5
- `source/0326v5_uncommitted.patch` — Parche `git diff` sobre el commit base `8f27a1a`

## Uso rápido
1. Edita las rutas `RepoDir`, `GameExe` y `ShadersRpf` en `victory-config.ps1`.
2. Si tu CPU es distinta a Zen 5 (Ryzen 9850X3D), recompila desde `source/VIctory-Belobug-AMD`:
   ```powershell
   cargo build --release -p victory
   ```
3. Ejecuta `launch-victory.ps1`.
