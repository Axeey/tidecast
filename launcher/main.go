//go:build windows

package main

import (
	"bytes"
	_ "embed"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

//go:embed tidecast_app.zip
var embeddedAppZip []byte

var (
	user32                  = syscall.NewLazyDLL("user32.dll")
	procMessageBoxW         = user32.NewProc("MessageBoxW")
	procEnumWindows         = user32.NewProc("EnumWindows")
	procGetWindowTextW      = user32.NewProc("GetWindowTextW")
	procGetClassNameW       = user32.NewProc("GetClassNameW")
	procIsWindowVisible     = user32.NewProc("IsWindowVisible")
	procIsIconic            = user32.NewProc("IsIconic")
	procShowWindow          = user32.NewProc("ShowWindow")
	procSetForegroundWindow = user32.NewProc("SetForegroundWindow")

	kernel32               = syscall.NewLazyDLL("kernel32.dll")
	procAllocConsole       = kernel32.NewProc("AllocConsole")
	procFreeConsole        = kernel32.NewProc("FreeConsole")
	procSetConsoleTitleW   = kernel32.NewProc("SetConsoleTitleW")
	procSetConsoleOutputCP = kernel32.NewProc("SetConsoleOutputCP")
	procCreateMutexW       = kernel32.NewProc("CreateMutexW")

	urlmon          = syscall.NewLazyDLL("urlmon.dll")
	procURLDownload = urlmon.NewProc("URLDownloadToFileW")
)

const (
	mbOK              = 0x00000000
	mbIconError       = 0x00000010
	mbIconInformation = 0x00000040
	mbSetForeground   = 0x00010000

	swShow    = 5
	swRestore = 9

	createNoWindow        = 0x08000000
	createNewProcessGroup = 0x00000200

	errorAlreadyExists = syscall.Errno(183)
	cpUTF8             = 65001

	pythonInstallerURL      = "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe"
	pythonInstallerFilename = "tidecast-python-3.12.8-amd64.exe"
)

var (
	logFile        *os.File
	consoleActive  bool
	consoleOutFile *os.File
)

func logf(format string, args ...any) {
	msg := fmt.Sprintf(format, args...)
	line := fmt.Sprintf("[%s] %s\n", time.Now().Format("15:04:05"), msg)
	if logFile != nil {
		_, _ = logFile.WriteString(line)
	}
	if consoleActive && consoleOutFile != nil {
		_, _ = consoleOutFile.WriteString("[tidecast.] " + msg + "\r\n")
	}
}

func showDialog(title, text string, flags uintptr) {
	t, _ := syscall.UTF16PtrFromString(title)
	m, _ := syscall.UTF16PtrFromString(text)
	_, _, _ = procMessageBoxW.Call(0, uintptr(unsafe.Pointer(m)), uintptr(unsafe.Pointer(t)), flags|mbSetForeground)
}

func showError(title, text string) {
	showDialog(title, text, mbOK|mbIconError)
}

func showInfo(title, text string) {
	showDialog(title, text, mbOK|mbIconInformation)
}

func acquireLauncherMutex(name string) (syscall.Handle, bool) {
	ptr, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return 0, true
	}
	h, _, callErr := procCreateMutexW.Call(0, 0, uintptr(unsafe.Pointer(ptr)))
	if h == 0 {
		return 0, true
	}
	if callErr == errorAlreadyExists {
		_ = syscall.CloseHandle(syscall.Handle(h))
		return 0, false
	}
	return syscall.Handle(h), true
}

func findRunningTidecastWindow() uintptr {
	var found uintptr
	cb := syscall.NewCallback(func(hwnd uintptr, _ uintptr) uintptr {
		vis, _, _ := procIsWindowVisible.Call(hwnd)
		iconic, _, _ := procIsIconic.Call(hwnd)
		if vis == 0 && iconic == 0 {
			return 1
		}
		var clsBuf [64]uint16
		clsLen, _, _ := procGetClassNameW.Call(hwnd, uintptr(unsafe.Pointer(&clsBuf[0])), uintptr(len(clsBuf)))
		if clsLen == 0 || syscall.UTF16ToString(clsBuf[:clsLen]) != "TkTopLevel" {
			return 1
		}
		var titleBuf [256]uint16
		tLen, _, _ := procGetWindowTextW.Call(hwnd, uintptr(unsafe.Pointer(&titleBuf[0])), uintptr(len(titleBuf)))
		if tLen == 0 {
			return 1
		}
		title := syscall.UTF16ToString(titleBuf[:tLen])
		if strings.HasPrefix(title, "tidecast.") && !strings.Contains(title, "First-Time Setup") {
			found = hwnd
			return 0
		}
		return 1
	})
	_, _, _ = procEnumWindows.Call(cb, 0)
	return found
}

func focusWindow(hwnd uintptr) {
	if hwnd == 0 {
		return
	}
	if iconic, _, _ := procIsIconic.Call(hwnd); iconic != 0 {
		_, _, _ = procShowWindow.Call(hwnd, swRestore)
	} else {
		_, _, _ = procShowWindow.Call(hwnd, swShow)
	}
	_, _, _ = procSetForegroundWindow.Call(hwnd)
}

func openSetupConsole() {
	if consoleActive {
		return
	}
	r, _, _ := procAllocConsole.Call()
	if r != 0 {
		consoleActive = true
		_, _, _ = procSetConsoleOutputCP.Call(cpUTF8)
		titlePtr, _ := syscall.UTF16PtrFromString("tidecast. — First-Time Setup")
		_, _, _ = procSetConsoleTitleW.Call(uintptr(unsafe.Pointer(titlePtr)))
		if f, err := os.OpenFile("CONOUT$", os.O_WRONLY, 0); err == nil {
			consoleOutFile = f
		}
	}
}

func closeSetupConsole() {
	if consoleOutFile != nil {
		_ = consoleOutFile.Close()
		consoleOutFile = nil
	}
	if consoleActive {
		_, _, _ = procFreeConsole.Call()
		consoleActive = false
	}
}

func downloadFile(url, destPath string) error {
	uPtr, err := syscall.UTF16PtrFromString(url)
	if err != nil {
		return err
	}
	dPtr, err := syscall.UTF16PtrFromString(destPath)
	if err != nil {
		return err
	}
	hr, _, _ := procURLDownload.Call(0, uintptr(unsafe.Pointer(uPtr)), uintptr(unsafe.Pointer(dPtr)), 0, 0)
	if hr == 0 {
		if info, statErr := os.Stat(destPath); statErr == nil && info.Size() > 1024*1024 {
			return nil
		}
	}
	// Fallback to built-in Windows 10/11 curl.exe if urlmon fails or returns a truncated response
	_ = os.Remove(destPath)
	if out, cErr := runHidden("", "curl.exe", "-fsSL", "--retry", "2", "-o", destPath, url); cErr == nil {
		if info, statErr := os.Stat(destPath); statErr == nil && info.Size() > 1024*1024 {
			return nil
		}
		return fmt.Errorf("downloaded installer was incomplete (%s)", strings.TrimSpace(out))
	}
	return fmt.Errorf("URLDownloadToFileW failed with HRESULT 0x%X", uint32(hr))
}

func runHidden(workDir, name string, args ...string) (string, error) {
	cmd := exec.Command(name, args...)
	if workDir != "" {
		cmd.Dir = workDir
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: createNoWindow,
	}
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func runVisible(workDir, name string, args ...string) error {
	cmd := exec.Command(name, args...)
	if workDir != "" {
		cmd.Dir = workDir
	}
	cmd.Env = append(os.Environ(),
		"PYTHONUNBUFFERED=1",
		"PIP_DISABLE_PIP_VERSION_CHECK=1",
		"PIP_NO_COLOR=1",
	)
	cmd.SysProcAttr = &syscall.SysProcAttr{
		HideWindow:    true,
		CreationFlags: createNoWindow,
	}
	var buf bytes.Buffer
	if consoleActive && consoleOutFile != nil {
		cmd.Stdout = io.MultiWriter(consoleOutFile, &buf)
		cmd.Stderr = io.MultiWriter(consoleOutFile, &buf)
	} else {
		cmd.Stdout = &buf
		cmd.Stderr = &buf
	}
	err := cmd.Run()
	if logFile != nil && buf.Len() > 0 {
		_, _ = logFile.Write(buf.Bytes())
		_, _ = logFile.WriteString("\n")
	}
	if err != nil {
		return fmt.Errorf("%v\n%s", err, strings.TrimSpace(buf.String()))
	}
	return nil
}

type pyCandidate struct {
	exe  string
	args []string
}

// isWindowsStoreStub detects the 0-byte Windows App Execution Alias redirector in
// %LocalAppData%\Microsoft\WindowsApps that prompts to open the Microsoft Store.
func isWindowsStoreStub(path string) bool {
	lower := strings.ToLower(filepath.Clean(path))
	if !strings.Contains(lower, `\microsoft\windowsapps\`) {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.Size() == 0
}

func findWorkingPython() (pyCandidate, bool) {
	const checkCode = "import sys, tkinter, venv, ensurepip; assert sys.version_info >= (3, 10); print('TIDECAST_PY_OK')"
	var candidates []pyCandidate
	seen := make(map[string]bool)

	addCandidate := func(exe string, args ...string) {
		key := strings.ToLower(exe) + "\x00" + strings.Join(args, " ")
		if seen[key] {
			return
		}
		seen[key] = true
		candidates = append(candidates, pyCandidate{exe: exe, args: args})
	}

	localApp := os.Getenv("LOCALAPPDATA")
	progFiles := os.Getenv("ProgramFiles")
	winDir := os.Getenv("SystemRoot")
	if winDir == "" {
		winDir = `C:\Windows`
	}

	// 1. Official Windows Python Launcher (py.exe), preferring wheel-ready 3.12 / 3.13 / 3.11 / 3.10.
	pyLaunchers := []string{}
	if p, err := exec.LookPath("py"); err == nil {
		pyLaunchers = append(pyLaunchers, p)
	}
	for _, fallback := range []string{
		filepath.Join(winDir, "py.exe"),
		filepath.Join(localApp, "Programs", "Python", "Launcher", "py.exe"),
	} {
		if fileExists(fallback) {
			pyLaunchers = append(pyLaunchers, fallback)
		}
	}
	for _, launcher := range pyLaunchers {
		for _, verArg := range []string{"-3.12", "-3.13", "-3.11", "-3.10", "-3"} {
			addCandidate(launcher, verArg)
		}
	}

	// 2. Standard per-user and machine-wide python.org install paths (works even before PATH refreshes).
	versions := []string{"312", "313", "311", "310", "314", "315"}
	for _, v := range versions {
		if localApp != "" {
			p := filepath.Join(localApp, "Programs", "Python", "Python"+v, "python.exe")
			if fileExists(p) {
				addCandidate(p)
			}
		}
		if progFiles != "" {
			p := filepath.Join(progFiles, "Python"+v, "python.exe")
			if fileExists(p) {
				addCandidate(p)
			}
		}
		pRoot := filepath.Join(`C:\`, "Python"+v, "python.exe")
		if fileExists(pRoot) {
			addCandidate(pRoot)
		}
	}

	// 3. PATH python / python3, skipping 0-byte Microsoft Store WindowsApps redirector stubs.
	for _, name := range []string{"python", "python3"} {
		resolved, err := exec.LookPath(name)
		if err != nil {
			continue
		}
		if isWindowsStoreStub(resolved) {
			logf("Skipping Microsoft Store alias stub: %s", resolved)
			continue
		}
		addCandidate(resolved)
	}

	for _, c := range candidates {
		args := append(append([]string{}, c.args...), "-c", checkCode)
		if out, err := runHidden("", c.exe, args...); err == nil && strings.Contains(out, "TIDECAST_PY_OK") {
			return c, true
		}
	}
	return pyCandidate{}, false
}

func installPythonAuto() error {
	logf("Downloading official Python 3.12 installer from python.org...")
	installerPath := filepath.Join(os.TempDir(), pythonInstallerFilename)
	_ = os.Remove(installerPath)

	if err := downloadFile(pythonInstallerURL, installerPath); err == nil {
		defer os.Remove(installerPath)
		logf("Installing Python 3.12 silently (takes ~20 seconds, first time only)...")
		err = runVisible("", installerPath,
			"/quiet",
			"InstallAllUsers=0",
			"PrependPath=1",
			"Include_test=0",
			"Include_tcltk=1",
			"Include_pip=1",
		)
		if err == nil {
			return nil
		}
		logf("Direct installer returned error, trying winget fallback: %v", err)
	} else {
		logf("Direct download failed (%v), trying winget fallback...", err)
	}

	return runVisible("", "winget",
		"install", "-e", "--id", "Python.Python.3.12",
		"--accept-package-agreements", "--accept-source-agreements", "--silent",
	)
}

// syncLauncherCopy keeps a stable copy of tidecast.exe inside appDir so Desktop and
// Start Menu shortcuts never break if the user deletes the original file from Downloads.
func syncLauncherCopy(appDir string, allowOverwrite bool) (targetExe string, runningExe string) {
	installedExe := filepath.Join(appDir, "tidecast.exe")
	exePath, err := os.Executable()
	if err != nil {
		if fileExists(installedExe) {
			return installedExe, ""
		}
		return "", ""
	}
	runningExe = filepath.Clean(exePath)
	if strings.EqualFold(runningExe, filepath.Clean(installedExe)) {
		return installedExe, runningExe
	}

	if !fileExists(installedExe) || allowOverwrite {
		tmpExe := installedExe + ".tmp"
		if src, err := os.Open(runningExe); err == nil {
			if dst, err := os.OpenFile(tmpExe, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755); err == nil {
				_, copyErr := io.Copy(dst, src)
				closeErr := dst.Close()
				_ = src.Close()
				if copyErr == nil && closeErr == nil {
					if renameErr := os.Rename(tmpExe, installedExe); renameErr != nil {
						_ = os.Remove(tmpExe)
					}
				} else {
					_ = os.Remove(tmpExe)
				}
			} else {
				_ = src.Close()
			}
		}
	}

	if fileExists(installedExe) {
		return installedExe, runningExe
	}
	return runningExe, runningExe
}

// createShortcuts installs a Start Menu shortcut and (when not already launched directly
// from Desktop) a Desktop shortcut pointing to the stable installed tidecast.exe.
func createShortcuts(appDir, targetExe, runningExe string) {
	if targetExe == "" {
		return
	}
	iconLoc := targetExe + ",0"
	esc := func(s string) string { return strings.ReplaceAll(s, "'", "''") }
	ps := fmt.Sprintf(
		"$ws=New-Object -ComObject WScript.Shell;"+
			"$target='%s';$work='%s';$icon='%s';$run='%s';"+
			"$startDir=Join-Path ([Environment]::GetFolderPath('StartMenu')) 'Programs';"+
			"if($startDir -and (Test-Path -LiteralPath $startDir)){"+
			"$s=$ws.CreateShortcut((Join-Path $startDir 'tidecast.lnk'));"+
			"$s.TargetPath=$target;$s.WorkingDirectory=$work;$s.IconLocation=$icon;"+
			"$s.Description='tidecast. — Fisch Screen-Vision Macro';$s.Save()};"+
			"$desk=[Environment]::GetFolderPath('Desktop');"+
			"$runDir=if($run){(Split-Path -Parent $run).TrimEnd('\\')}else{''};"+
			"if($desk -and ($runDir -ine $desk.TrimEnd('\\'))){"+
			"$d=$ws.CreateShortcut((Join-Path $desk 'tidecast.lnk'));"+
			"$d.TargetPath=$target;$d.WorkingDirectory=$work;$d.IconLocation=$icon;"+
			"$d.Description='tidecast. — Fisch Screen-Vision Macro';$d.Save()}",
		esc(targetExe),
		esc(appDir),
		esc(iconLoc),
		esc(runningExe),
	)
	_, _ = runHidden("", "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps)
}

func verifyVenvDepsQuick(venvPy string) bool {
	out, err := runHidden("", venvPy, "-c",
		"import customtkinter, mss, numpy, pynput, PIL; print('TIDECAST_DEPS_OK')")
	return err == nil && strings.Contains(out, "TIDECAST_DEPS_OK")
}

func main() {
	baseDir := os.Getenv("LOCALAPPDATA")
	if baseDir == "" {
		home, _ := os.UserHomeDir()
		baseDir = home
	}
	appDir := filepath.Join(baseDir, "tidecast")
	_ = os.MkdirAll(appDir, 0o755)

	mutexHandle, acquired := acquireLauncherMutex(`Local\tidecast_launcher_mutex`)
	if !acquired {
		if hwnd := findRunningTidecastWindow(); hwnd != 0 {
			focusWindow(hwnd)
			return
		}
		showInfo("tidecast.", "tidecast. is already starting up or completing setup.")
		return
	}
	if mutexHandle != 0 {
		defer syscall.CloseHandle(mutexHandle)
	}

	// If tidecast. GUI is already open, bring it to front instead of launching a duplicate.
	if hwnd := findRunningTidecastWindow(); hwnd != 0 {
		embVer, hasEmb := readEmbeddedVersion(embeddedAppZip)
		instVer, hasInst := readInstalledVersion(appDir)
		focusWindow(hwnd)
		if hasEmb && hasInst && compareVersionStrings(embVer, instVer) > 0 {
			showInfo("tidecast. — Update Ready",
				fmt.Sprintf("tidecast. v%s is currently running.\n\nClose the open window first, then double-click tidecast.exe again to update to v%s.", instVer, embVer))
		}
		return
	}

	logPath := filepath.Join(appDir, "launch.log")
	if f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644); err == nil {
		logFile = f
		defer logFile.Close()
	}

	logf("Starting tidecast. launcher in %s", appDir)
	extractRes, err := extractAppZip(appDir, embeddedAppZip)
	if err != nil {
		showError("tidecast. — Extraction Error", fmt.Sprintf("Failed to unpack app files:\n%v\n\nLog: %s", err, logPath))
		os.Exit(1)
	}
	if extractRes.KeptNewer {
		logf("Installed version v%s is newer than launcher bundle v%s — preserving auto-updated install.",
			extractRes.InstalledVersion, extractRes.EmbeddedVersion)
	} else if extractRes.Extracted {
		logf("Synchronized app bundle v%s into %s (config.json, profiles, and .venv preserved).",
			extractRes.EmbeddedVersion, appDir)
	}

	targetExe, runningExe := syncLauncherCopy(appDir, extractRes.Extracted)

	venvDir := filepath.Join(appDir, ".venv")
	venvPy := filepath.Join(venvDir, "Scripts", "python.exe")
	venvPyW := filepath.Join(venvDir, "Scripts", "pythonw.exe")
	depsMarker := filepath.Join(venvDir, ".deps_ready_v2")

	reqHash, hasReqHash := requirementsHash(appDir)
	expectedMarker := "ok"
	if hasReqHash {
		expectedMarker = "req:" + reqHash
	}

	venvBroken := !fileExists(venvPyW) || !fileExists(venvPy) || !isVenvHealthy(appDir, "python.exe")
	needsSetup := venvBroken
	if !needsSetup {
		rawMarker, err := os.ReadFile(depsMarker)
		markerVal := strings.TrimSpace(string(rawMarker))
		if err != nil {
			needsSetup = true
		} else if markerVal != expectedMarker {
			// Seamless migration from legacy "ok" marker without flashing a setup console.
			if markerVal == "ok" && verifyVenvDepsQuick(venvPy) {
				_ = os.WriteFile(depsMarker, []byte(expectedMarker), 0o644)
			} else {
				needsSetup = true
			}
		}
	}

	if needsSetup {
		openSetupConsole()
		logf("Welcome to tidecast.! Running automatic setup...")

		py, ok := findWorkingPython()
		if !ok {
			if err := installPythonAuto(); err != nil {
				closeSetupConsole()
				showError("tidecast. — Python Setup Needed",
					fmt.Sprintf("Could not auto-install Python 3.12.\nPlease check your internet connection or install Python 3.12 from python.org.\n\nDetails:\n%v\n\nLog: %s", err, logPath))
				os.Exit(1)
			}
			py, ok = findWorkingPython()
			if !ok {
				closeSetupConsole()
				showError("tidecast. — Python Not Found",
					fmt.Sprintf("Python installed, but was not detected yet. Please double-click tidecast.exe once more.\n\nLog: %s", logPath))
				os.Exit(1)
			}
		}
		logf("Found Python: %s %v", py.exe, py.args)

		if venvBroken {
			if _, err := os.Stat(venvDir); err == nil {
				logf("Rebuilding stale virtual environment...")
				_ = os.RemoveAll(venvDir)
			}
			logf("Creating isolated app environment...")
			args := append(append([]string{}, py.args...), "-m", "venv", ".venv")
			if err := runVisible(appDir, py.exe, args...); err != nil {
				closeSetupConsole()
				showError("tidecast. — Setup Failed", fmt.Sprintf("Failed to create environment:\n%v\n\nLog: %s", err, logPath))
				os.Exit(1)
			}
		}

		logf("Installing app packages (customtkinter, mss, numpy, pynput, Pillow)...")
		_ = runVisible(appDir, venvPy, "-m", "pip", "install", "--disable-pip-version-check", "--quiet", "--upgrade", "pip")
		if err := runVisible(appDir, venvPy, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"); err != nil {
			closeSetupConsole()
			showError("tidecast. — Package Install Failed",
				fmt.Sprintf("Could not install required packages. Check your internet connection and retry.\n\nDetails:\n%v\n\nLog: %s", err, logPath))
			os.Exit(1)
		}
		_ = os.WriteFile(depsMarker, []byte(expectedMarker), 0o644)
		createShortcuts(appDir, targetExe, runningExe)
		logf("Setup complete! Opening tidecast....")
		time.Sleep(350 * time.Millisecond)
		closeSetupConsole()
	} else if extractRes.Extracted {
		createShortcuts(appDir, targetExe, runningExe)
	}

	// Launch GUI cleanly without a black console window
	runner := venvPyW
	if !fileExists(runner) {
		runner = venvPy
	}
	errLogPath := filepath.Join(appDir, "runtime_error.log")
	errFile, _ := os.Create(errLogPath)

	cmd := exec.Command(runner, filepath.Join(appDir, "main.py"))
	cmd.Dir = appDir
	cmd.SysProcAttr = &syscall.SysProcAttr{
		CreationFlags: createNoWindow | createNewProcessGroup,
	}
	if errFile != nil {
		cmd.Stdout = errFile
		cmd.Stderr = errFile
	}

	if err := cmd.Start(); err != nil {
		if errFile != nil {
			_ = errFile.Close()
		}
		showError("tidecast. — Launch Failed", fmt.Sprintf("Could not launch tidecast.:\n%v\n\nLog: %s", err, logPath))
		os.Exit(1)
	}

	// Wait briefly to catch any immediate startup crash and show the user a clear dialog
	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()

	select {
	case err := <-done:
		if errFile != nil {
			_ = errFile.Close()
		}
		if err != nil {
			errText, _ := os.ReadFile(errLogPath)
			msg := strings.TrimSpace(string(errText))
			if len(msg) > 900 {
				msg = msg[len(msg)-900:]
			}
			if msg == "" {
				msg = err.Error()
			}
			showError("tidecast. — Startup Error", fmt.Sprintf("tidecast. closed unexpectedly:\n\n%s\n\nFull log: %s", msg, errLogPath))
			os.Exit(1)
		}
	case <-time.After(2500 * time.Millisecond):
		// Running cleanly! Detach and exit the launcher.
		if errFile != nil {
			_ = errFile.Close()
		}
	}
}
