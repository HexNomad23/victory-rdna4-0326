using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace VIctoryLauncher
{
    internal sealed class LauncherSettings
    {
        public string GameExe { get; set; }
        public string OutputResolution { get; set; }
        public bool FrameGenAuto { get; set; }
        public bool WarmShaders { get; set; }
        public bool SafeMode { get; set; }
        public bool SeriesS { get; set; }

        public LauncherSettings()
        {
            FrameGenAuto = true;
            WarmShaders = true;
            SafeMode = false;
            SeriesS = false;
        }
    }

    internal static class Program
    {
        private const string TargetExeName = "game_scarlett_master.exe";
        private const string CompanionFile = "shaders.rpf";

        private static readonly HashSet<string> SkipDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "Windows", "ProgramData", "AppData", "$Recycle.Bin", "$WINDOWS.~BT", "$WinREAgent",
            "System Volume Information", "Recovery", "PerfLogs", "MSOCache", "OneDriveTemp",
            "node_modules", ".git", ".gemini", "target", "victory-cache", "victory-data",
            "exports", "Intel", "AMD", "NVIDIA", "Common Files", "WindowsApps", "dotnet", "Temp"
        };

        [STAThread]
        private static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            Console.Title = "VIctory Launcher (RDNA 4 / golosa-plus)";

            bool findOnly = args.Any(a => a.Equals("--find-only", StringComparison.OrdinalIgnoreCase));
            bool forcePick = args.Any(a => a.Equals("--pick", StringComparison.OrdinalIgnoreCase))
                             || (Control.ModifierKeys & Keys.Shift) == Keys.Shift;
            bool argSafe = args.Any(a => a.Equals("--safe", StringComparison.OrdinalIgnoreCase));
            bool argNoFg = args.Any(a => a.Equals("--no-fg", StringComparison.OrdinalIgnoreCase));
            bool argNoWarm = args.Any(a => a.Equals("--no-warm", StringComparison.OrdinalIgnoreCase));
            bool argSeriesS = args.Any(a => a.Equals("--series-s", StringComparison.OrdinalIgnoreCase));

            string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            string settingsPath = Path.Combine(baseDir, "launcher-settings.json");
            LauncherSettings settings = LoadSettings(settingsPath);

            PrintHeader();

            // 1) Locate victory.exe
            string victoryExe = FindVictoryExe(baseDir);
            if (victoryExe == null)
            {
                WriteColor("[ERROR] No se encontro victory.exe junto al lanzador (bin\\victory.exe).", ConsoleColor.Red);
                PauseIfInteractive(findOnly);
                return 1;
            }
            WriteColor("[OK] Runtime:     " + victoryExe, ConsoleColor.Green);

            // 2) Locate target title executable automatically
            string gameExe = null;
            if (!forcePick && !string.IsNullOrWhiteSpace(settings.GameExe) && File.Exists(settings.GameExe))
            {
                gameExe = Path.GetFullPath(settings.GameExe);
                WriteColor("[OK] Archivos:    " + gameExe + " (guardado)", ConsoleColor.Green);
            }
            else
            {
                if (!forcePick)
                {
                    WriteColor("[*] Buscando archivos automaticamente en tus discos...", ConsoleColor.Yellow);
                    gameExe = AutoDiscoverGameExe(baseDir);
                }

                if (gameExe != null)
                {
                    WriteColor("[OK] Encontrado:  " + gameExe, ConsoleColor.Green);
                }
                else
                {
                    WriteColor("[!] No se detecto automaticamente. Selecciona '" + TargetExeName + "' en la ventana...", ConsoleColor.DarkYellow);
                    if (findOnly)
                    {
                        WriteColor("[INFO] Modo --find-only activo: omitiendo selector interactivo.", ConsoleColor.Gray);
                        return 2;
                    }
                    gameExe = PickGameExeDialog();
                    if (string.IsNullOrWhiteSpace(gameExe) || !File.Exists(gameExe))
                    {
                        WriteColor("[CANCELADO] No se selecciono ningun archivo ejecutable.", ConsoleColor.Yellow);
                        PauseIfInteractive(findOnly);
                        return 1;
                    }
                    WriteColor("[OK] Seleccionado: " + gameExe, ConsoleColor.Green);
                }

                settings.GameExe = gameExe;
                SaveSettings(settingsPath, settings);
            }

            // 3) Resolve portable or existing sibling cache/data/fidelityfx directories
            string gameDir = Path.GetDirectoryName(gameExe);
            string cacheDir = ResolveDataDir(baseDir, "victory-cache", "cache");
            string dataDir = ResolveDataDir(baseDir, "victory-data", "data");
            string texStoreDir = Path.Combine(dataDir, "texstore");
            string ffxDir = FindFidelityFxDir(baseDir);

            Directory.CreateDirectory(cacheDir);
            Directory.CreateDirectory(dataDir);
            Directory.CreateDirectory(texStoreDir);

            // 4) Detect hardware profile
            int logicalCores = Math.Max(2, Environment.ProcessorCount);
            bool hasSmt16 = logicalCores >= 12;
            string outputRes = ResolveOutputResolution(settings.OutputResolution);
            bool hasFfx = ffxDir != null && File.Exists(Path.Combine(ffxDir, "amd_fidelityfx_loader_dx12.dll"));
            string magpieExe = (!argNoFg && settings.FrameGenAuto) ? FindMagpieExe() : null;

            WriteColor(string.Format("[OK] Perfil HW:   {0} hilos logicos | Resolucion: {1} | FSR PC: {2}",
                logicalCores, outputRes, hasFfx ? "ON" : "OFF"), ConsoleColor.Cyan);
            WriteColor("[OK] Cache/Data:  " + cacheDir + " | " + dataDir, ConsoleColor.Gray);
            if (magpieExe != null)
            {
                WriteColor("[OK] FrameGen:    " + magpieExe, ConsoleColor.Gray);
            }

            // 5) Build tuned golosa-plus environment dictionary
            bool safeMode = argSafe || settings.SafeMode;
            bool seriesS = argSeriesS || settings.SeriesS;
            Dictionary<string, string> envVars = BuildEnvironment(
                gameDir, cacheDir, dataDir, texStoreDir, ffxDir,
                hasFfx, hasSmt16, outputRes, safeMode);

            if (findOnly)
            {
                WriteColor("[OK] Verificacion --find-only completada con exito.", ConsoleColor.Green);
                return 0;
            }

            // 6) Optional shader pre-warming if known-pipelines.bin already exists
            string knownPipelines = Path.Combine(cacheDir, "pipelines", "known-pipelines.bin");
            if (!argNoWarm && settings.WarmShaders && File.Exists(knownPipelines))
            {
                WriteColor("[*] Precompilando shaders en cache (rapido si ya estan en disco)...", ConsoleColor.Cyan);
                RunChildProcess(victoryExe, string.Format("warm --used --jobs {0}", logicalCores), baseDir, envVars, true);
                RunChildProcess(victoryExe, string.Format("warm --stages compute --jobs {0}", logicalCores), baseDir, envVars, true);
            }

            // 7) Optional AMDNR Anywhere (Magpie) auto-start
            Process startedMagpie = null;
            if (magpieExe != null)
            {
                try
                {
                    if (Process.GetProcessesByName("Magpie").Length == 0)
                    {
                        WriteColor("[+] Iniciando AMDNR Anywhere (Magpie) en segundo plano...", ConsoleColor.Cyan);
                        ProcessStartInfo msi = new ProcessStartInfo
                        {
                            FileName = magpieExe,
                            Arguments = "-t",
                            WorkingDirectory = Path.GetDirectoryName(magpieExe),
                            UseShellExecute = false
                        };
                        startedMagpie = Process.Start(msi);
                        System.Threading.Thread.Sleep(1000);
                    }
                    else
                    {
                        WriteColor("[+] AMDNR Anywhere (Magpie) ya activo en segundo plano.", ConsoleColor.Gray);
                    }
                }
                catch (Exception ex)
                {
                    WriteColor("[AVISO] No se pudo iniciar Magpie: " + ex.Message, ConsoleColor.DarkYellow);
                }
            }

            // 8) Launch VIctory automatically
            string consoleMode = seriesS ? "series-s" : "series-x";
            string runArgs = string.Format("run \"{0}\" --execute --console {1}", gameExe, consoleMode);
            WriteColor("", ConsoleColor.White);
            WriteColor("[>>>] Iniciando VIctory (golosa-plus | " + consoleMode + ")...", ConsoleColor.Green);
            WriteColor("      Consejo: manten pulsado SHIFT al abrir este icono si quieres cambiar de carpeta.", ConsoleColor.DarkGray);
            WriteColor("", ConsoleColor.White);

            int exitCode = 0;
            try
            {
                exitCode = RunChildProcess(victoryExe, runArgs, baseDir, envVars, false);
            }
            catch (Exception ex)
            {
                WriteColor("[ERROR] Fallo al iniciar VIctory: " + ex.Message, ConsoleColor.Red);
                exitCode = 1;
            }
            finally
            {
                if (startedMagpie != null)
                {
                    try
                    {
                        if (!startedMagpie.HasExited) startedMagpie.Kill();
                    }
                    catch { }
                }
            }

            if (exitCode != 0)
            {
                WriteColor("", ConsoleColor.White);
                WriteColor("[AVISO] VIctory cerro con codigo " + exitCode + ".", ConsoleColor.Yellow);
                PauseIfInteractive(false);
            }
            return exitCode;
        }

        private static void PrintHeader()
        {
            WriteColor("============================================================", ConsoleColor.Cyan);
            WriteColor("  VIctory Auto-Launcher | Build golosa-plus (RDNA 4 / x64)", ConsoleColor.Cyan);
            WriteColor("============================================================", ConsoleColor.Cyan);
        }

        private static string FindVictoryExe(string baseDir)
        {
            string parent = Directory.GetParent(baseDir) != null ? Directory.GetParent(baseDir).FullName : null;
            string[] candidates = new[]
            {
                Path.Combine(baseDir, "bin", "victory.exe"),
                Path.Combine(baseDir, "victory.exe"),
                Path.Combine(baseDir, "target", "release", "victory.exe"),
                parent != null ? Path.Combine(parent, "VIctory-Belobug-AMD", "target", "release", "victory.exe") : null,
                Path.Combine(baseDir, "VIctory-Belobug-AMD", "target", "release", "victory.exe")
            };

            foreach (string c in candidates)
            {
                if (!string.IsNullOrEmpty(c) && File.Exists(c))
                    return Path.GetFullPath(c);
            }
            return null;
        }

        private static string FindFidelityFxDir(string baseDir)
        {
            string parent = Directory.GetParent(baseDir) != null ? Directory.GetParent(baseDir).FullName : null;
            string[] candidates = new[]
            {
                Path.Combine(baseDir, "fidelityfx"),
                parent != null ? Path.Combine(parent, "fidelityfx") : null
            };
            foreach (string c in candidates)
            {
                if (!string.IsNullOrEmpty(c) && Directory.Exists(c))
                    return Path.GetFullPath(c);
            }
            return null;
        }

        private static string ResolveDataDir(string baseDir, string existingSiblingName, string portableName)
        {
            string directExisting = Path.Combine(baseDir, existingSiblingName);
            if (Directory.Exists(directExisting))
                return Path.GetFullPath(directExisting);

            return Path.Combine(baseDir, portableName);
        }

        private static string FindMagpieExe()
        {
            try
            {
                string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                string root = Path.Combine(localApp, "AMDNR", "anywhere");
                if (!Directory.Exists(root)) return null;

                var dirs = Directory.GetDirectories(root)
                    .OrderByDescending(d => d, StringComparer.OrdinalIgnoreCase);
                foreach (string d in dirs)
                {
                    string exe = Path.Combine(d, "Magpie.exe");
                    if (File.Exists(exe)) return exe;
                }
            }
            catch { }
            return null;
        }

        private static string AutoDiscoverGameExe(string baseDir)
        {
            List<string> matches = new List<string>();
            HashSet<string> visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            // 1) Immediate neighborhood (launcher folder + parent folder)
            SearchDirectory(baseDir, 2, visited, matches);
            DirectoryInfo parent = Directory.GetParent(baseDir);
            if (parent != null) SearchDirectory(parent.FullName, 2, visited, matches);
            string best = PickBestMatch(matches);
            if (best != null) return best;

            // 2) User folders (Desktop, Downloads, Documents)
            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            foreach (string sub in new[] { "Desktop", "Downloads", "Documents", "Games", "Juegos" })
            {
                string p = Path.Combine(userProfile, sub);
                if (Directory.Exists(p)) SearchDirectory(p, 3, visited, matches);
            }
            best = PickBestMatch(matches);
            if (best != null) return best;

            // 3) All fixed drives (root subfolders up to depth 3)
            foreach (DriveInfo drive in DriveInfo.GetDrives())
            {
                try
                {
                    if (drive.DriveType != DriveType.Fixed || !drive.IsReady) continue;
                    SearchDirectory(drive.RootDirectory.FullName, 3, visited, matches);
                    best = PickBestMatch(matches);
                    if (best != null) return best;
                }
                catch { }
            }

            return PickBestMatch(matches);
        }

        private static void SearchDirectory(string dir, int maxDepth, HashSet<string> visited, List<string> matches)
        {
            if (maxDepth < 0 || string.IsNullOrEmpty(dir)) return;
            string full;
            try { full = Path.GetFullPath(dir); }
            catch { return; }

            if (!visited.Add(full)) return;

            try
            {
                string direct = Path.Combine(full, TargetExeName);
                if (File.Exists(direct))
                {
                    matches.Add(direct);
                    if (File.Exists(Path.Combine(full, CompanionFile)))
                        return;
                }
            }
            catch { return; }

            if (maxDepth == 0) return;

            string[] subDirs;
            try { subDirs = Directory.GetDirectories(full); }
            catch { return; }

            foreach (string sub in subDirs)
            {
                string name = Path.GetFileName(sub);
                if (string.IsNullOrEmpty(name)) continue;
                if (name.StartsWith(".") || SkipDirs.Contains(name)) continue;

                SearchDirectory(sub, maxDepth - 1, visited, matches);
                if (matches.Any(m => File.Exists(Path.Combine(Path.GetDirectoryName(m), CompanionFile))))
                    return;
            }
        }

        private static string PickBestMatch(List<string> matches)
        {
            if (matches.Count == 0) return null;
            foreach (string m in matches)
            {
                string dir = Path.GetDirectoryName(m);
                if (dir != null && File.Exists(Path.Combine(dir, CompanionFile)))
                    return Path.GetFullPath(m);
            }
            return Path.GetFullPath(matches[0]);
        }

        private static string PickGameExeDialog()
        {
            using (OpenFileDialog dlg = new OpenFileDialog())
            {
                dlg.Title = "Selecciona el ejecutable principal (" + TargetExeName + ")";
                dlg.Filter = "Title Executable (" + TargetExeName + ")|" + TargetExeName + "|Executables (*.exe)|*.exe";
                dlg.CheckFileExists = true;
                dlg.RestoreDirectory = true;
                return dlg.ShowDialog() == DialogResult.OK ? dlg.FileName : null;
            }
        }

        private static string ResolveOutputResolution(string configured)
        {
            if (!string.IsNullOrWhiteSpace(configured))
                return configured.Trim();
            try
            {
                var bounds = Screen.PrimaryScreen.Bounds;
                if (bounds.Width >= 1280 && bounds.Height >= 720)
                {
                    // Cap at 2560x1440 by default for stable 30/90 FPS pacing on 4K displays
                    if (bounds.Width > 2560 || bounds.Height > 1440)
                        return "2560x1440";
                    return bounds.Width + "x" + bounds.Height;
                }
            }
            catch { }
            return "2560x1440";
        }

        private static Dictionary<string, string> BuildEnvironment(
            string gameDir,
            string cacheDir,
            string dataDir,
            string texStoreDir,
            string ffxDir,
            bool hasFfx,
            bool hasSmt16,
            string outputRes,
            bool safeMode)
        {
            var env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                // Paths
                { "VICTORY_GAME_DIR",                   gameDir },
                { "VICTORY_CACHE_DIR",                  cacheDir },
                { "VICTORY_DATA_DIR",                   dataDir },
                { "VICTORY_TEXTURE_STORE",              texStoreDir },

                // Core play.ps1 baseline
                { "VICTORY_TEXTURE_NO_WAIT",            "1" },
                { "VICTORY_RELAY",                      "2" },
                { "VICTORY_WIDE_BACK",                  "1" },
                { "VICTORY_CARD_REHASH_RUNS",           "1" },
                { "VICTORY_JOIN_COPIES",                "1" },
                { "VICTORY_INDIRECT_WINDOW",            "1" },
                { "VICTORY_RELAY_COPY",                 "1" },
                { "VICTORY_CARD_STEPS",                 "2" },
                { "VICTORY_INDIRECT_BATCH",             "2" },
                { "VICTORY_CARD_AWAKE",                 "1" },
                { "VICTORY_SHOW_AFTER",                 "1" },
                { "VICTORY_AMBIENT",                    "0.8" },

                // Display + unified 30 Hz pacing
                { "VICTORY_OUTPUT",                     outputRes },
                { "VICTORY_FRAME_INTERVAL_MS",          "33.333" },
                { "VICTORY_UPSCALER",                   "7" },
                { "VICTORY_FFX_SCALE",                  "0.67" },

                // Renderer patches + anti-flicker skinning integrity
                { "VICTORY_PICKED_WRITES",              "1" },
                { "VICTORY_PICKED_MB",                  "4" },
                { "VICTORY_PORT_CONSTANTS",             "1" },
                { "VICTORY_PORT_CONSTANTS_ORDER_ALONE", "0" },
                { "VICTORY_PORT_DESCRIPTORS",           "1" },
                { "VICTORY_PORT_DESCRIPTORS_CHECK",     "1" },
                { "VICTORY_PORT_DESCRIPTORS_EVERY",     "64" },
                { "VICTORY_PORT_CBV",                   "1" },
                { "VICTORY_PORT_CBV_DIRECT",            "0" },
                { "VICTORY_PORT_GUARD",                 "1" },
                { "VICTORY_PORT_JOURNAL",               "1" },

                // Fast CPU <-> GPU <-> RAM streaming (golosa-plus)
                { "VICTORY_UPLOAD_AHEAD",               "1" },
                { "VICTORY_KEEP_SHOWN",                 "1" },
                { "VICTORY_TEXTURE_AWAY_MS",            "6000" },
                { "VICTORY_AMBIENT_SETTLE",             "350,0" },
                { "VICTORY_FETCH_CHECK",                "1" },
                { "VICTORY_INDIRECT_REST",              "0" },
                { "VICTORY_CARD_STEPS_LEARN",           "0" },
                { "VICTORY_CARD_STEPS_POOL",            "24" },
                { "VICTORY_PLACED_ORDER",               "1" },
                { "VICTORY_LATE_WAIT_LISTS",            "512" },
                { "VICTORY_IDLE_LISTS",                 "256" },
                { "VICTORY_PRELUDE_POOL",               "128" },
                { "VICTORY_ASK_SPREAD",                 "1" },
                { "VICTORY_TEXTURE_MAX",                "2048" },
                { "VICTORY_TEXTURE_ROOM_PERCENT",       "92" },
                { "VICTORY_CARD_ROOM_FOR_TARGETS_MB",   "2304" },
                { "VICTORY_RIPE_BLOCKS",                "12" },
                { "VICTORY_DSTORAGE_IO",                "handles" },
                { "VICTORY_DSTORAGE_STAGING_MB",        "256" },
                { "VICTORY_INPLACE",                    "0" },
                { "VICTORY_WINDOWS_BAR_MB",             "1280" },
                { "VICTORY_WINDOW_BUDGET_MB",           "896" },

                // Residency + async CopyQueue
                { "VICTORY_RESIDENCY",                  "1" },
                { "VICTORY_KEEP_FREED",                 "0" },
                { "VICTORY_WAIT_RESIDENT",              "textures" },
                { "VICTORY_CARD_BUFFERS_MIN_KB",        "64" },
                { "VICTORY_CARD_BUFFERS_MB",            "1664" },
                { "VICTORY_SUBMIT_FRAMES",              "2" },
                { "VICTORY_JOIN_BARRIERS",              "1" },
                { "VICTORY_SYNC_FINE",                  "1" },
                { "VICTORY_HEAP_SYNC_EARLY",            "2" },
                { "VICTORY_COPY_BESIDE",                "1" },
                { "VICTORY_STORE_BESIDE",               "1" },
                { "VICTORY_UP_QUEUE",                   "1" },
                { "VICTORY_LAND_SKIP",                  "1" },

                // Pipelines
                { "VICTORY_PIPELINE_BOOK",              "1" },
                { "VICTORY_PIPELINE_EAGER",             "64" },
                { "VICTORY_PIPELINE_WAIT_MS",           "32" },
                { "VICTORY_COMPUTE_WAIT_MS",            "500" },
                { "VICTORY_SCREEN_WAIT_MS",             "500" },
                { "VICTORY_PIPELINE_WORKERS",           "2" },
                { "VICTORY_PIPELINE_LOWEST",            "1" },
                { "VICTORY_D3D12_BACKGROUND",           "0" },

                // Hardware-adaptive thread pools (golosa-plus)
                { "VICTORY_TITLE_PRIORITIES",           "2" },
                { "VICTORY_LANE_CORE",                  "1" },
                { "VICTORY_MAP_THREADS",                hasSmt16 ? "4" : "2" },
                { "VICTORY_DSTORAGE_WORKERS",           hasSmt16 ? "4" : "2" },
                { "VICTORY_WIDE_THREADS",               hasSmt16 ? "4" : "2" },
                { "VICTORY_WIDE_SPIN",                  "8" },
                { "VICTORY_JOIN_PARTS",                 "16" },
                { "VICTORY_JOIN_LISTS",                 "128" },
                { "VICTORY_THIN_THREADS",               hasSmt16 ? "5" : "3" },
                { "VICTORY_VIEW_THREADS",               "2" },
                { "VICTORY_RECORD_THREADS",             hasSmt16 ? "3" : "2" },
                { "VICTORY_UNDER_THREADS",              hasSmt16 ? "3" : "2" },
                { "VICTORY_LAND_THREADS",               hasSmt16 ? "3" : "2" },
                { "VICTORY_AHEAD_THREADS",              hasSmt16 ? "4" : "2" },
                { "VICTORY_EARLY_TEXTURES_MS",          "6" },
                { "VICTORY_HEAP_TEXTURES_MS",           "3" },
                { "VICTORY_TEXTURE_STAGE_MB",           "256" },
                { "VICTORY_TEXTURE_LOOK_MS",            "500" },
                { "VICTORY_TEXTURE_STORE_RAM_MB",       "0" },
                { "VICTORY_TEXTURE_STORE_DISK_MB",      "4096" },
                { "VICTORY_LOG",                        "error" },
                { "VICTORY_KBM_GTA",                    "1" }
            };

            if (safeMode)
            {
                env["VICTORY_UNDER_WIDE"] = "0";
                env["VICTORY_LAND_ECHO"] = "0";
            }
            else
            {
                env["VICTORY_THIN"] = "1";
            }

            if (hasFfx && !string.IsNullOrEmpty(ffxDir))
            {
                env["VICTORY_FIDELITYFX_DIR"] = ffxDir;
                env["VICTORY_FSR_PC"] = "1";
            }

            return env;
        }

        private static int RunChildProcess(string exe, string arguments, string workDir, Dictionary<string, string> envVars, bool ignoreExit)
        {
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = exe,
                Arguments = arguments,
                WorkingDirectory = workDir,
                UseShellExecute = false
            };

            // Clear stale VICTORY_* from parent shell before applying clean profile
            var existingKeys = new List<string>();
            foreach (System.Collections.DictionaryEntry de in psi.EnvironmentVariables)
            {
                string key = de.Key as string;
                if (key != null && key.StartsWith("VICTORY_", StringComparison.OrdinalIgnoreCase))
                    existingKeys.Add(key);
            }
            foreach (string k in existingKeys) psi.EnvironmentVariables.Remove(k);
            foreach (var kv in envVars) psi.EnvironmentVariables[kv.Key] = kv.Value;

            using (Process p = Process.Start(psi))
            {
                if (p == null) return 1;
                p.WaitForExit();
                return ignoreExit ? 0 : p.ExitCode;
            }
        }

        private static LauncherSettings LoadSettings(string path)
        {
            try
            {
                if (File.Exists(path))
                {
                    var js = new JavaScriptSerializer();
                    var loaded = js.Deserialize<LauncherSettings>(File.ReadAllText(path, Encoding.UTF8));
                    if (loaded != null) return loaded;
                }
            }
            catch { }
            return new LauncherSettings();
        }

        private static void SaveSettings(string path, LauncherSettings settings)
        {
            try
            {
                var js = new JavaScriptSerializer();
                File.WriteAllText(path, js.Serialize(settings), Encoding.UTF8);
            }
            catch { }
        }

        private static void WriteColor(string text, ConsoleColor color)
        {
            ConsoleColor prev = Console.ForegroundColor;
            Console.ForegroundColor = color;
            Console.WriteLine(text);
            Console.ForegroundColor = prev;
        }

        private static void PauseIfInteractive(bool skip)
        {
            if (skip) return;
            Console.WriteLine();
            Console.Write("Pulsa Enter para cerrar...");
            Console.ReadLine();
        }
    }
}
