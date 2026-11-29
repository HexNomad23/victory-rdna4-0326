# Configuracion del lanzador autoactualizable de VIctory (VIctory-Belobug-AMD).
# Optimizada para Ryzen 7 9850X3D (8C/16T) + 32 GB RAM + AMD Radeon RX 9070 XT (RDNA 4, 16 GB GDDR6, ReBAR/SAM)
# Monitor nativo 2560x1440 | Calidad completa Series X | Bus CPU<->GPU<->RAM rapido + Magpie XeSS FG x3 (90 FPS suaves).

$logicalCores = [Environment]::ProcessorCount
$hasSmt16 = ($logicalCores -ge 12)

$LauncherConfig = @{
    # Rutas principales
    RepoDir       = 'C:\victory\VIctory-Belobug-AMD'
    GameExe       = 'C:\path\to\your\game_scarlett_master.exe'
    ShadersRpf    = 'C:\path\to\your\shaders.rpf'

    # Autoactualizacion y recompilacion al abrir el acceso directo
    AutoGitPull   = $true     # Comprueba actualizaciones remotas sin pisar nuestros parches locales
    AutoBuild     = $true     # Recompila incrementalmente cada vez que hagamos un cambio

    # Perfil 'release': thin LTO + codegen-units=1 sin sobrecarga DRED (maximo rendimiento CPU y menor RAM)
    Build         = 'release'

    # Opciones de scripts\play.ps1
    SeriesS       = $false    # Calidad completa Series X (sin perder calidad grafica)
    FsrPC         = $true     # AMD FSR 4.1.2 por IA (FP8 RDNA 4): nitidez tipo Series X nativo en 2K
    Safe          = $false    # Activa VICTORY_THIN, UPLOAD_AHEAD y JOIN_PARTS
    RayTracing    = $false    # RT desactivado para sostener 30 FPS base estables (90 FPS con XeSS FG x3)
    Fsr4K         = ''        # Vacio: evitamos renderizar a 4K en monitor 1440p

    # Precompilacion de shaders fuera del juego (0 MB extra de RAM en VIctory -> cache AMD DxcCache)
    WarmCompute   = $true     # Precompila los 2,734 pipelines compute (elimina tirones de 500 ms, ~1 min una sola vez)
    WarmMesh      = $true     # Precompila tambien los 29,898 mesh/mesh+pixel de ciudad/autos (una sola vez por driver AMD)

    # Generacion de fotogramas x3 via AMDNR Anywhere (Magpie 0.6.8 + XeSS FG x3 + AMD Optical Flow)
    # Multiplica 30.0 FPS base exactos -> 90.0 FPS suaves en 2560x1440 @ 180 Hz VRR (sin hooks invasivos en VIctory)
    FrameGenX3    = $true
    MagpieExe     = "$env:LOCALAPPDATA\AMDNR\anywhere\0.6.8-experimental.1\Magpie.exe"

    # Variables adicionales (VICTORY_*) pasadas con -More
    More          = @{
        # Resolucion nativa 2K (2560x1440) con AMD RDNA 4 FSR 4.1.2 (1715x964 -> 2560x1440 por IA FP8)
        # - Un solo reloj unificado (VICTORY_FRAME_INTERVAL_MS=33.333 en frame.rs con timer de alta resolucion):
        #   elimina el conflicto 30 Hz vs 25 Hz y la burbuja de 15-22 ms en victory-submit!
        VICTORY_OUTPUT                     = '2560x1440'
        VICTORY_FRAME_INTERVAL_MS          = '33.333'
        VICTORY_UPSCALER                   = '7'
        VICTORY_FFX_SCALE                  = '0.67'

        # Parches del renderizador + integridad total de skinning de personajes (sin deformaciones ni parpadeos)
        # - VICTORY_PORT_CONSTANTS=1: heap grafico de 32 bits (185 MB) in-place sin copias ni remapeos
        # - VICTORY_PICKED_WRITES=1 + VICTORY_PICKED_MB=4: protege el buffer bindless de 24 MB de skinning de peds
        VICTORY_PICKED_WRITES              = '1'
        VICTORY_PICKED_MB                  = '4'
        VICTORY_PORT_CONSTANTS             = '1'
        VICTORY_PORT_CONSTANTS_ORDER_ALONE = '0'
        VICTORY_PORT_DESCRIPTORS           = '1'
        VICTORY_PORT_DESCRIPTORS_CHECK     = '1'
        VICTORY_PORT_DESCRIPTORS_EVERY     = '64'
        VICTORY_PORT_CBV                   = '1'
        VICTORY_PORT_CBV_DIRECT            = '0'
        VICTORY_PORT_GUARD                 = '1'
        VICTORY_PORT_JOURNAL               = '1'

        # Comunicacion rapida CPU <-> GPU <-> RAM (RX 9070 XT 16 GB GDDR6 @ 640 GB/s + ReBAR/SAM + 32 GB DDR5)
        # - Base probada de la-golosa (0 parpadeos + streaming rapido 'handles' + 4 hilos xmem con skip de paginas sin cambios)
        #   combinada con las mejoras seguras de Zen 5 AVX-512, LARGE_READ_POOL, sub-paginas 4 KiB y retries 8x mas rapidos (500 ms).
        VICTORY_UPLOAD_AHEAD               = '1'
        VICTORY_TEXTURE_NO_WAIT            = '1'
        VICTORY_KEEP_SHOWN                 = '1'
        VICTORY_TEXTURE_AWAY_MS            = '6000'
        VICTORY_AMBIENT_SETTLE             = '350,0'
        VICTORY_RELAY_COPY                 = '1'
        VICTORY_FETCH_CHECK                = '1'
        VICTORY_INDIRECT_REST              = '0'
        VICTORY_CARD_STEPS_LEARN           = '0'
        VICTORY_CARD_STEPS_POOL            = '24'
        VICTORY_PLACED_ORDER               = '1'
        VICTORY_LATE_WAIT_LISTS            = '512'
        VICTORY_IDLE_LISTS                 = '256'
        VICTORY_PRELUDE_POOL               = '128'
        VICTORY_ASK_SPREAD                 = '1'
        VICTORY_TEXTURE_MAX                = '2048'
        VICTORY_TEXTURE_ROOM_PERCENT       = '92'
        VICTORY_CARD_ROOM_FOR_TARGETS_MB   = '2304'
        VICTORY_RIPE_BLOCKS                = '12'
        VICTORY_DSTORAGE_IO                = 'handles'
        VICTORY_DSTORAGE_STAGING_MB        = '256'
        VICTORY_INPLACE                    = '0'
        VICTORY_WINDOWS_BAR_MB             = '1280'
        VICTORY_WINDOW_BUDGET_MB           = '896'

        # Gestion de memoria y transferencias async CopyQueue + GPU compare
        VICTORY_RESIDENCY                  = '1'
        VICTORY_KEEP_FREED                 = '0'
        VICTORY_WAIT_RESIDENT              = 'textures'
        VICTORY_CARD_BUFFERS_MIN_KB        = '64'
        VICTORY_CARD_BUFFERS_MB            = '1664'
        VICTORY_SUBMIT_FRAMES              = '2'
        VICTORY_JOIN_BARRIERS              = '1'
        VICTORY_SYNC_FINE                  = '1'
        VICTORY_HEAP_SYNC_EARLY            = '2'
        VICTORY_COPY_BESIDE                = '1'
        VICTORY_STORE_BESIDE               = '1'
        VICTORY_UP_QUEUE                   = '1'
        VICTORY_LAND_SKIP                  = '1'

        # Pipelines rapidos desde cache (carga a NORMAL en boot, REQUESTED a BELOW_NORMAL al conducir, fondo a LOWEST)
        VICTORY_PIPELINE_BOOK              = '1'
        VICTORY_PIPELINE_EAGER             = '64'
        VICTORY_PIPELINE_WAIT_MS           = '32'
        VICTORY_COMPUTE_WAIT_MS            = '500'
        VICTORY_SCREEN_WAIT_MS             = '500'
        VICTORY_PIPELINE_WORKERS           = '2'
        VICTORY_PIPELINE_LOWEST            = '1'
        VICTORY_D3D12_BACKGROUND           = '0'

        # Hilos balanceados para Ryzen 7 9850X3D (8 nucleos fisicos / 16 hilos Zen 5) CON margen real para Magpie XeSS FG x3:
        # - VICTORY_LANE_CORE=1 aisla 1 nucleo fisico para victory-submit; los otros 7 nucleos se reparten sin sobresuscripcion.
        # - VICTORY_MAP_THREADS=4 + skip de paginas sin cambios: streaming rapido de ciudad sin tormenta VAD/TLB.
        # - VICTORY_DSTORAGE_IO=handles + 4 workers: usa cache RAM de Windows para lecturas .rpf instantaneas al girar/conducir.
        # - VICTORY_TEXTURE_LOOK_MS=500 + EARLY=6 ms + HEAP=3 ms + STAGE_MB=256: texturas nitidas cargan 8x mas rapido!
        VICTORY_TITLE_PRIORITIES           = '2'
        VICTORY_LANE_CORE                  = '1'
        VICTORY_MAP_THREADS                = $(if ($hasSmt16) { '4' } else { '2' })
        VICTORY_DSTORAGE_WORKERS           = $(if ($hasSmt16) { '4' } else { '2' })
        VICTORY_WIDE_THREADS               = $(if ($hasSmt16) { '4' } else { '2' })
        VICTORY_WIDE_SPIN                  = '8'
        VICTORY_JOIN_PARTS                 = '16'
        VICTORY_JOIN_LISTS                 = '128'
        VICTORY_THIN_THREADS               = $(if ($hasSmt16) { '5' } else { '3' })
        VICTORY_VIEW_THREADS               = '2'
        VICTORY_RECORD_THREADS             = $(if ($hasSmt16) { '3' } else { '2' })
        VICTORY_UNDER_THREADS              = $(if ($hasSmt16) { '3' } else { '2' })
        VICTORY_LAND_THREADS               = $(if ($hasSmt16) { '3' } else { '2' })
        VICTORY_AHEAD_THREADS              = $(if ($hasSmt16) { '4' } else { '2' })
        VICTORY_EARLY_TEXTURES_MS          = '6'
        VICTORY_HEAP_TEXTURES_MS           = '3'
        VICTORY_TEXTURE_STAGE_MB           = '256'
        VICTORY_TEXTURE_LOOK_MS            = '500'
        VICTORY_TEXTURE_STORE              = 'C:\victory\data\texstore'
        VICTORY_TEXTURE_STORE_RAM_MB       = '0'
        VICTORY_TEXTURE_STORE_DISK_MB      = '4096'
        VICTORY_LOG                        = 'error'
        VICTORY_KBM_GTA                    = '1'
    }
}

