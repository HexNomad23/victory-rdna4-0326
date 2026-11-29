# Lanzador autoactualizable para VIctory (VIctory-Belobug-AMD)
# Uso desde acceso directo: powershell.exe -NoProfile -ExecutionPolicy Bypass -File "C:\victory\launch-victory.ps1"
# Parametros opcionales:
#   -UpdateOnly   Solo actualiza y recompila sin abrir el juego.
#   -NoPull       Omite git fetch/pull y solo recompila cambios locales + lanza.
#   -Shaders      Pre-traduce shaders.rpf con la configuracion activa (incl. VICTORY_PORT_CBV) antes de lanzar.
#   -WarmMesh     Precompila tambien todos los pipelines mesh/mesh+pixel (geometria de ciudad/autos, ~5 min una sola vez).
#   -WarmAll      Precompila todos los pipelines conocidos en known-pipelines.bin.
param(
    [switch]$UpdateOnly,
    [switch]$NoPull,
    [switch]$Shaders,
    [switch]$WarmMesh,
    [switch]$WarmAll
)

$ErrorActionPreference = 'Continue'
$Host.UI.RawUI.WindowTitle = 'VIctory - VIctory Belobug RX 9070 XT (Auto-Update Launcher)'

# Asegurar que Cargo/Rustup y Git esten disponibles en PATH
$extraPaths = @(
    (Join-Path $env:USERPROFILE '.cargo\bin'),
    'C:\Program Files\Git\cmd'
)
foreach ($p in $extraPaths) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}

$configPath = Join-Path $PSScriptRoot 'victory-config.ps1'
if (-not (Test-Path $configPath)) {
    Write-Host "[ERROR] No se encontro $configPath" -ForegroundColor Red
    Read-Host "Pulsa Enter para cerrar"
    exit 1
}
. $configPath

$repoDir    = $LauncherConfig.RepoDir
$gameExe    = $LauncherConfig.GameExe
$shadersRpf = $LauncherConfig.ShadersRpf
$build      = $LauncherConfig.Build

if (-not (Test-Path $repoDir)) {
    Write-Host "[ERROR] No se encontro el repositorio en $repoDir" -ForegroundColor Red
    Read-Host "Pulsa Enter para cerrar"
    exit 1
}

try {
    Push-Location $repoDir

    $branch = (git rev-parse --abbrev-ref HEAD 2>$null).Trim()
    $headBefore = (git rev-parse --short HEAD 2>$null).Trim()
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  VIctory - VIctory Belobug AMD | Rama: $branch ($headBefore)" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    # 1) Comprobar actualizaciones remotas (conservando siempre parches locales)
    if ($LauncherConfig.AutoGitPull -and -not $NoPull) {
        Write-Host "[1/3] Comprobando actualizaciones en GitHub..." -ForegroundColor Yellow
        $dirty = git status --porcelain 2>$null
        $upstreamRef = (git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>$null)
        if ($upstreamRef) { $upstreamRef = $upstreamRef.Trim() }
        try {
            $fetchTarget = if ($upstreamRef) { ($upstreamRef -split '/')[1] } else { 'a-publier' }
            $fetchJob = Start-Job -ScriptBlock { param($d, $b) git -C $d fetch origin $b 2>&1 } -ArgumentList $repoDir, $fetchTarget
            if (Wait-Job $fetchJob -Timeout 15) {
                Receive-Job $fetchJob | Out-Null
            } else {
                Stop-Job $fetchJob | Out-Null
                Write-Host "      Aviso: git fetch tardo demasiado, continuando con copia local." -ForegroundColor DarkYellow
            }
            Remove-Job $fetchJob -Force -ErrorAction SilentlyContinue

            if ($upstreamRef) {
                $behind = (git rev-list --count "HEAD..$upstreamRef" 2>$null)
                $ahead  = (git rev-list --count "$upstreamRef..HEAD" 2>$null)
                if ($behind -and [int]$behind -gt 0) {
                    if ($dirty -or ($ahead -and [int]$ahead -gt 0)) {
                        Write-Host "      Hay $behind commit(s) nuevo(s) en $upstreamRef; se conservan tus parches locales." -ForegroundColor DarkYellow
                    } else {
                        Write-Host "      Aplicando $behind commit(s) nuevo(s) de $upstreamRef..." -ForegroundColor Green
                        git pull --ff-only
                        $headAfter = (git rev-parse --short HEAD 2>$null).Trim()
                        Write-Host "      Actualizado: $headBefore -> $headAfter" -ForegroundColor Green
                    }
                } else {
                    Write-Host "      Repositorio listo ($headBefore)." -ForegroundColor Gray
                }
            } else {
                $upBehind = (git rev-list --count "HEAD..origin/a-publier" 2>$null)
                if ($upBehind -and [int]$upBehind -gt 0) {
                    Write-Host "      Rama local '$branch' activa ($upBehind commit(s) nuevos disponibles en origin/a-publier)." -ForegroundColor Gray
                } else {
                    Write-Host "      Rama local '$branch' al dia con parches RDNA 4 ($headBefore)." -ForegroundColor Gray
                }
            }
        } catch {
            Write-Host "      Sin conexion o error al consultar remoto; continuando en local." -ForegroundColor DarkYellow
        }
    }

    # 2) Compilacion incremental automatica
    $victoryExe = Join-Path $repoDir "target\$build\victory.exe"
    if ($LauncherConfig.AutoBuild -or -not (Test-Path $victoryExe)) {
        Write-Host "[2/3] Verificando / compilando VIctory ($build, target-cpu=native)..." -ForegroundColor Yellow
        $env:RUSTFLAGS = '-C target-cpu=native'
        $buildArgs = if ($build -eq 'release') {
            @('build', '--release', '-p', 'victory')
        } else {
            @('build', '--profile', 'diag', '-p', 'victory', '--features', 'diagnostics')
        }
        $lockDirty = git status --porcelain -- Cargo.toml Cargo.lock 2>$null
        if (-not $lockDirty) {
            $buildArgs = @('build', '--locked') + $buildArgs[1..($buildArgs.Length - 1)]
        }

        & cargo @buildArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Fallo la compilacion de cargo (codigo $LASTEXITCODE)."
        }
        Write-Host "      Binario listo: $victoryExe" -ForegroundColor Green
    }

    # Pre-traducir shaders si se solicita con -Shaders (exportando todas las VICTORY_* de la config)
    if ($Shaders -and (Test-Path $shadersRpf)) {
        Write-Host "[*] Pre-traduciendo shaders ($shadersRpf)..." -ForegroundColor Yellow
        if ($LauncherConfig.More) {
            foreach ($kv in $LauncherConfig.More.GetEnumerator()) {
                Set-Item -Path "Env:$($kv.Key)" -Value ([string]$kv.Value)
            }
        }
        & $victoryExe shaders $shadersRpf
        if ($LASTEXITCODE -ne 0) {
            Write-Host "    Aviso: traduccion de shaders termino con codigo $LASTEXITCODE." -ForegroundColor DarkYellow
        }
    }

    # Precompilacion de shaders fuera del proceso del juego (0 MB extra de RAM -> cache AMD DxcCache)
    $knownPipelines = 'C:\victory\cache\pipelines\known-pipelines.bin'
    if (Test-Path $knownPipelines) {
        if ($LauncherConfig.More) {
            foreach ($kv in $LauncherConfig.More.GetEnumerator()) {
                Set-Item -Path "Env:$($kv.Key)" -Value ([string]$kv.Value)
            }
        }
        # AMD Adrenalin triggers DXGI_ERROR_DEVICE_REMOVED at >= 12 concurrent D3D12 devices;
        # cap at 8 processes for 100% reliable shader/PSO precompilation.
        $warmJobs = [Math]::Min(8, [Math]::Max(2, [Environment]::ProcessorCount))
        Write-Host "[*] Precompilando shaders (1/2: usados en partidas anteriores)..." -ForegroundColor Cyan
        & $victoryExe warm --used --jobs $warmJobs 2>&1 | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
        if ($LauncherConfig.WarmCompute -or $WarmMesh -or $WarmAll) {
            Write-Host "[*] Precompilando shaders (2/2: todos los compute -> 0 tirones de 500 ms)..." -ForegroundColor Cyan
            & $victoryExe warm --stages compute --jobs $warmJobs 2>&1 | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
        }
        if ($WarmAll) {
            Write-Host "[*] Precompilando TODOS los shaders conocidos (una sola vez por driver)..." -ForegroundColor Cyan
            & $victoryExe warm --jobs $warmJobs 2>&1 | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
        } elseif ($WarmMesh -or $LauncherConfig.WarmMesh) {
            Write-Host "[*] Precompilando shaders de geometria mundial (mesh/mesh+pixel, una sola vez por driver)..." -ForegroundColor Cyan
            & $victoryExe warm --stages mesh --jobs $warmJobs 2>&1 | ForEach-Object { Write-Host "      $_" -ForegroundColor Gray }
        }
    }

    if ($UpdateOnly) {
        Write-Host "[OK] Actualizacion y compilacion completadas." -ForegroundColor Green
        exit 0
    }

    # 3) Iniciar AMDNR Anywhere (Magpie XeSS FG x3) en segundo plano si esta habilitado
    $startedMagpie = $false
    $magpieProc = $null
    if ($LauncherConfig.FrameGenX3 -and $LauncherConfig.MagpieExe -and (Test-Path $LauncherConfig.MagpieExe)) {
        $existingMagpie = Get-Process -Name 'Magpie' -ErrorAction SilentlyContinue
        if (-not $existingMagpie) {
            $magpieDir = Split-Path -Parent $LauncherConfig.MagpieExe
            Write-Host "[+] Iniciando AMDNR Anywhere (XeSS Frame Generation x3 + AMD Optical Flow)..." -ForegroundColor Cyan
            $magpieProc = Start-Process -FilePath $LauncherConfig.MagpieExe -ArgumentList '-t' -WorkingDirectory $magpieDir -PassThru
            $startedMagpie = $true
            Start-Sleep -Milliseconds 1200
        } else {
            Write-Host "[+] AMDNR Anywhere (Magpie) ya activo en segundo plano (perfil VIctory XeSS FG x3)." -ForegroundColor Cyan
        }
        Write-Host "    Atajos FG x3: Win+Shift+A (activar/desactivar) | Win+Shift+P (FPS) | Win+Shift+E (ajustes x2/x3/x4)" -ForegroundColor Gray
    }

    # 4) Lanzar VIctory usando scripts\play.ps1 y la configuracion actual
    if (-not (Test-Path $gameExe)) {
        throw "No se encontro el ejecutable del juego en $gameExe"
    }

    Write-Host "[3/3] Iniciando VIctory via VIctory-Belobug-AMD ($build)..." -ForegroundColor Green
    $playScript = Join-Path $repoDir 'scripts\play.ps1'
    $playParams = @{
        Exe   = $gameExe
        Build = $build
        More  = $LauncherConfig.More
    }
    if ($LauncherConfig.Safe)       { $playParams.Safe = $true }
    if ($LauncherConfig.RayTracing) { $playParams.RayTracing = $true }
    if ($LauncherConfig.SeriesS)    { $playParams.SeriesS = $true }
    if ($LauncherConfig.FsrPC)      { $playParams.FsrPC = $true }
    if ($LauncherConfig.Fsr4K)      { $playParams.Fsr4K = $LauncherConfig.Fsr4K }

    & $playScript @playParams
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Host ""
        Write-Host "[AVISO] VIctory salio con codigo $exitCode." -ForegroundColor Yellow
        Read-Host "Pulsa Enter para cerrar esta ventana"
    }
} catch {
    Write-Host ""
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    Read-Host "Pulsa Enter para cerrar esta ventana"
    exit 1
} finally {
    if ($startedMagpie -and $magpieProc -and -not $magpieProc.HasExited) {
        Stop-Process -Id $magpieProc.Id -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}

