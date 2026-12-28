//go:build windows

package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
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
	user32               = syscall.NewLazyDLL("user32.dll")
	procMessageBoxW      = user32.NewProc("MessageBoxW")
	kernel32             = syscall.NewLazyDLL("kernel32.dll")
	procAllocConsole     = kernel32.NewProc("AllocConsole")
	procFreeConsole      = kernel32.NewProc("FreeConsole")
	procSetConsoleTitleW = kernel32.NewProc("SetConsoleTitleW")
	urlmon               = syscall.NewLazyDLL("urlmon.dll")
	procURLDownload      = urlmon.NewProc("URLDownloadToFileW")
)

const (
	mbOK        = 0x00000000
	mbIconError = 0x00000010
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

func showError(title, text string) {
	t, _ := syscall.UTF16PtrFromString(title)
	m, _ := syscall.UTF16PtrFromString(text)
	_, _, _ = procMessageBoxW.Call(0, uintptr(unsafe.Pointer(m)), uintptr(unsafe.Pointer(t)), mbOK|mbIconError)
}

func openSetupConsole() {
	if consoleActive {
		return
	}
	r, _, _ := procAllocConsole.Call()
	if r != 0 {
		consoleActive = true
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
	if hr != 0 {
		return fmt.Errorf("URLDownloadToFileW failed with HRESULT 0x%X", uint32(hr))
	}
	return nil
}

func runHidden(workDir, name string, args ...string) (string, error) {
	cmd := exec.Command(name, args...)
	if workDir != "" {
		cmd.Dir = workDir
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func runVisible(workDir, name string, args ...string) error {
	cmd := exec.Command(name, args...)
	if workDir != "" {
		cmd.Dir = workDir
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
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

func extractEmbeddedApp(appDir string) error {
	sum := sha256.Sum256(embeddedAppZip)
	verHash := hex.EncodeToString(sum[:8])
	verFile := filepath.Join(appDir, ".app_version")
	if existing, err := os.ReadFile(verFile); err == nil && strings.TrimSpace(string(existing)) == verHash {
		if _, err := os.Stat(filepath.Join(appDir, "main.py")); err == nil {
			return nil
		}
	}

	zr, err := zip.NewReader(bytes.NewReader(embeddedAppZip), int64(len(embeddedAppZip)))
	if err != nil {
		return err
	}

	cleanBase := filepath.Clean(appDir) + string(os.PathSeparator)
	for _, f := range zr.File {
		rel := strings.TrimPrefix(f.Name, "tidecast/")
		if rel == "" || rel == "config.json" || strings.HasPrefix(rel, "profiles/") {
			continue
		}
		target := filepath.Join(appDir, filepath.FromSlash(rel))
		if !strings.HasPrefix(filepath.Clean(target), cleanBase) {
			continue
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		data, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			return err
		}
		if err := os.WriteFile(target, data, 0o644); err != nil {
			return err
		}
	}
	return os.WriteFile(verFile, []byte(verHash), 0o644)
}

type pyCandidate struct {
	exe  string
	args []string
}

func findWorkingPython() (pyCandidate, bool) {
	checkCode := "import sys, tkinter; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
	candidates := []pyCandidate{
		{exe: "py", args: []string{"-3"}},
		{exe: "python", args: nil},
	}

	localApp := os.Getenv("LOCALAPPDATA")
	progFiles := os.Getenv("ProgramFiles")
	versions := []string{"315", "314", "313", "312", "311", "310"}
	for _, v := range versions {
		if localApp != "" {
			p := filepath.Join(localApp, "Programs", "Python", "Python"+v, "python.exe")
			candidates = append(candidates, pyCandidate{exe: p})
		}
		if progFiles != "" {
			p := filepath.Join(progFiles, "Python"+v, "python.exe")
			candidates = append(candidates, pyCandidate{exe: p})
		}
	}

	for _, c := range candidates {
		if strings.Contains(c.exe, string(os.PathSeparator)) {
			if _, err := os.Stat(c.exe); err != nil {
				continue
			}
		}
		args := append(append([]string{}, c.args...), "-c", checkCode)
		if _, err := runHidden("", c.exe, args...); err == nil {
			return c, true
		}
	}
	return pyCandidate{}, false
}

func installPythonAuto() error {
	logf("Downloading official Python 3.12 installer from python.org...")
	installerPath := filepath.Join(os.TempDir(), "tidecast-python-3.12.8-amd64.exe")
	_ = os.Remove(installerPath)

	url := "https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe"
	if err := downloadFile(url, installerPath); err == nil {
		defer os.Remove(installerPath)
		logf("Installing Python 3.12 silently (this takes ~20 seconds, first time only)...")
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

func createDesktopShortcut(appDir string) {
	exePath, err := os.Executable()
	if err != nil {
		return
	}
	icoPath := filepath.Join(appDir, "assets", "tidecast.ico")
	ps := fmt.Sprintf(
		"$ws=New-Object -ComObject WScript.Shell;"+
			"$desk=[Environment]::GetFolderPath('Desktop');"+
			"if($desk){"+
			"$s=$ws.CreateShortcut((Join-Path $desk 'tidecast.lnk'));"+
			"$s.TargetPath='%s';"+
			"$s.WorkingDirectory='%s';"+
			"$s.IconLocation='%s';"+
			"$s.Description='tidecast. — Fisch Screen-Vision Macro';"+
			"$s.Save()}",
		strings.ReplaceAll(exePath, "'", "''"),
		strings.ReplaceAll(appDir, "'", "''"),
		strings.ReplaceAll(icoPath, "'", "''"),
	)
	_, _ = runHidden("", "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps)
}

func main() {
	baseDir := os.Getenv("LOCALAPPDATA")
	if baseDir == "" {
		home, _ := os.UserHomeDir()
		baseDir = home
	}
	appDir := filepath.Join(baseDir, "tidecast")
	_ = os.MkdirAll(appDir, 0o755)

	logPath := filepath.Join(appDir, "launch.log")
	if f, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644); err == nil {
		logFile = f
		defer logFile.Close()
	}

	logf("Starting tidecast. launcher in %s", appDir)
	if err := extractEmbeddedApp(appDir); err != nil {
		showError("tidecast. — Extraction Error", fmt.Sprintf("Failed to unpack app files:\n%v\n\nLog: %s", err, logPath))
		os.Exit(1)
	}

	venvPy := filepath.Join(appDir, ".venv", "Scripts", "python.exe")
	venvPyW := filepath.Join(appDir, ".venv", "Scripts", "pythonw.exe")
	depsMarker := filepath.Join(appDir, ".venv", ".deps_ready_v2")

	needsSetup := false
	if _, err := os.Stat(venvPyW); err != nil {
		needsSetup = true
	} else if _, err := os.Stat(depsMarker); err != nil {
		needsSetup = true
	}

	if needsSetup {
		openSetupConsole()
		logf("Welcome to tidecast.! Running automatic one-time setup...")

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

		if _, err := os.Stat(venvPy); err != nil {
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
		_ = os.WriteFile(depsMarker, []byte("ok"), 0o644)
		createDesktopShortcut(appDir)
		logf("Setup complete! Opening tidecast....")
		time.Sleep(400 * time.Millisecond)
		closeSetupConsole()
	}

	// Launch GUI cleanly without a black console window
	runner := venvPyW
	if _, err := os.Stat(runner); err != nil {
		runner = venvPy
	}
	errLogPath := filepath.Join(appDir, "runtime_error.log")
	errFile, _ := os.Create(errLogPath)

	cmd := exec.Command(runner, filepath.Join(appDir, "main.py"))
	cmd.Dir = appDir
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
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
	case <-time.After(2 * time.Second):
		// Running cleanly! Detach and exit the launcher.
		if errFile != nil {
			_ = errFile.Close()
		}
	}
}
