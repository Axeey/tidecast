package main

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var (
	versionAssignRe = regexp.MustCompile(`(?m)^\s*__version__\s*=\s*["']([^"']+)["']`)
	digitRunRe      = regexp.MustCompile(`\d+`)
)

// extractResult describes the outcome of synchronizing the embedded app bundle into appDir.
type extractResult struct {
	Extracted        bool
	KeptNewer        bool
	EmbeddedVersion  string
	InstalledVersion string
}

// parseVersion parses a semantic version string such as "v2.3.1" or "2.3.0-rc1"
// into a comparable integer slice, matching fisch_macro/updater.py:parse_version.
func parseVersion(raw string) []int {
	cleaned := strings.TrimSpace(raw)
	cleaned = strings.TrimLeft(cleaned, "vV")
	if idx := strings.IndexAny(cleaned, "-+"); idx >= 0 {
		cleaned = cleaned[:idx]
	}
	matches := digitRunRe.FindAllString(cleaned, -1)
	if len(matches) == 0 {
		return []int{0}
	}
	nums := make([]int, 0, len(matches))
	for _, m := range matches {
		n, err := strconv.Atoi(m)
		if err != nil {
			n = 0
		}
		nums = append(nums, n)
	}
	return nums
}

// compareVersions compares two parsed semantic version slices, returning
// -1 if a < b, 0 if a == b, and +1 if a > b.
func compareVersions(a, b []int) int {
	maxLen := len(a)
	if len(b) > maxLen {
		maxLen = len(b)
	}
	for i := 0; i < maxLen; i++ {
		va, vb := 0, 0
		if i < len(a) {
			va = a[i]
		}
		if i < len(b) {
			vb = b[i]
		}
		if va < vb {
			return -1
		}
		if va > vb {
			return 1
		}
	}
	return 0
}

// compareVersionStrings compares two version strings (e.g. "2.4.0" vs "2.3.0").
func compareVersionStrings(a, b string) int {
	return compareVersions(parseVersion(a), parseVersion(b))
}

// extractVersionFromInitPy extracts the __version__ literal from fisch_macro/__init__.py content.
func extractVersionFromInitPy(content string) (string, bool) {
	m := versionAssignRe.FindStringSubmatch(content)
	if len(m) < 2 {
		return "", false
	}
	ver := strings.TrimSpace(strings.TrimLeft(m[1], "vV"))
	if ver == "" {
		return "", false
	}
	return ver, true
}

// readInstalledVersion reads __version__ from an existing intact installation in appDir.
// Returns ("", false) if main.py or fisch_macro/__init__.py is missing or unreadable.
func readInstalledVersion(appDir string) (string, bool) {
	if _, err := os.Stat(filepath.Join(appDir, "main.py")); err != nil {
		return "", false
	}
	raw, err := os.ReadFile(filepath.Join(appDir, "fisch_macro", "__init__.py"))
	if err != nil {
		return "", false
	}
	return extractVersionFromInitPy(string(raw))
}

// normalizeZipRel cleans a zip member path, strips an optional "tidecast/" prefix,
// and returns ("", false) if the entry is empty, unsafe (path traversal / drive letter), or a root directory.
func normalizeZipRel(name string) (string, bool) {
	clean := strings.ReplaceAll(name, "\\", "/")
	clean = strings.TrimPrefix(clean, "/")
	clean = strings.TrimPrefix(clean, "tidecast/")
	clean = strings.TrimPrefix(clean, "/")
	if clean == "" {
		return "", false
	}
	parts := strings.Split(clean, "/")
	for _, p := range parts {
		if p == ".." || strings.Contains(p, ":") {
			return "", false
		}
	}
	return clean, true
}

// isPreservedUserPath returns true for paths inside appDir that the launcher must NEVER overwrite.
func isPreservedUserPath(rel string) bool {
	lower := strings.ToLower(strings.TrimRight(rel, "/"))
	switch lower {
	case "config.json", "config.json.bak", "profiles", ".venv", "_update_backup",
		"launch.log", "runtime_error.log", "tidecast.exe", ".app_version":
		return true
	}
	if strings.HasPrefix(lower, "profiles/") ||
		strings.HasPrefix(lower, ".venv/") ||
		strings.HasPrefix(lower, "_update_backup/") ||
		strings.HasSuffix(lower, ".log") {
		return true
	}
	return false
}

// readEmbeddedVersion reads fisch_macro/__init__.py from zipBytes and returns its __version__.
func readEmbeddedVersion(zipBytes []byte) (string, bool) {
	zr, err := zip.NewReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	if err != nil {
		return "", false
	}
	for _, f := range zr.File {
		rel, ok := normalizeZipRel(f.Name)
		if !ok || f.FileInfo().IsDir() {
			continue
		}
		if strings.EqualFold(rel, "fisch_macro/__init__.py") {
			rc, err := f.Open()
			if err != nil {
				return "", false
			}
			data, err := io.ReadAll(io.LimitReader(rc, 64*1024))
			_ = rc.Close()
			if err != nil {
				return "", false
			}
			return extractVersionFromInitPy(string(data))
		}
	}
	return "", false
}

// extractAppZip unpacks zipBytes into appDir unless:
//   - An intact installation already has a strictly newer __version__ (e.g. from in-app Auto-Update), OR
//   - The same zip hash is already extracted and main.py exists.
//
// User files (config.json, config.json.bak, profiles/, .venv/, *.log) are ALWAYS preserved.
func extractAppZip(appDir string, zipBytes []byte) (extractResult, error) {
	var res extractResult
	if len(zipBytes) == 0 {
		return res, errors.New("embedded application bundle is empty")
	}

	embVer, hasEmbVer := readEmbeddedVersion(zipBytes)
	instVer, hasInstVer := readInstalledVersion(appDir)
	res.EmbeddedVersion = embVer
	res.InstalledVersion = instVer

	// CRITICAL auto-update guard: never downgrade a newer installed version.
	if hasInstVer && hasEmbVer && compareVersionStrings(instVer, embVer) > 0 {
		res.KeptNewer = true
		return res, nil
	}

	sum := sha256.Sum256(zipBytes)
	verHash := hex.EncodeToString(sum[:8])
	verFile := filepath.Join(appDir, ".app_version")
	if existing, err := os.ReadFile(verFile); err == nil && strings.TrimSpace(string(existing)) == verHash {
		if hasInstVer || fileExists(filepath.Join(appDir, "main.py")) {
			return res, nil
		}
	}

	zr, err := zip.NewReader(bytes.NewReader(zipBytes), int64(len(zipBytes)))
	if err != nil {
		return res, fmt.Errorf("invalid embedded archive: %w", err)
	}

	absBase, err := filepath.Abs(appDir)
	if err != nil {
		return res, err
	}
	cleanBase := filepath.Clean(absBase) + string(os.PathSeparator)

	for _, f := range zr.File {
		rel, ok := normalizeZipRel(f.Name)
		if !ok || isPreservedUserPath(rel) {
			continue
		}
		target := filepath.Join(absBase, filepath.FromSlash(rel))
		cleanedTarget := filepath.Clean(target)
		if !strings.HasPrefix(cleanedTarget, cleanBase) {
			continue
		}
		if f.FileInfo().IsDir() {
			if err := os.MkdirAll(cleanedTarget, 0o755); err != nil {
				return res, err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(cleanedTarget), 0o755); err != nil {
			return res, err
		}
		rc, err := f.Open()
		if err != nil {
			return res, err
		}
		data, err := io.ReadAll(rc)
		_ = rc.Close()
		if err != nil {
			return res, err
		}
		if err := os.WriteFile(cleanedTarget, data, 0o644); err != nil {
			return res, err
		}
	}

	if err := os.WriteFile(verFile, []byte(verHash), 0o644); err != nil {
		return res, err
	}
	res.Extracted = true
	if embVer != "" {
		res.InstalledVersion = embVer
	}
	return res, nil
}

// requirementsHash returns a short SHA-256 hex digest of appDir/requirements.txt.
func requirementsHash(appDir string) (string, bool) {
	raw, err := os.ReadFile(filepath.Join(appDir, "requirements.txt"))
	if err != nil {
		return "", false
	}
	normalized := strings.ReplaceAll(string(raw), "\r\n", "\n")
	sum := sha256.Sum256([]byte(strings.TrimSpace(normalized)))
	return hex.EncodeToString(sum[:8]), true
}

// isVenvHealthy checks that appDir/.venv/pyvenv.cfg exists and its base Python interpreter
// has not been uninstalled. Permission errors (e.g. Store WindowsApps) are treated as healthy.
func isVenvHealthy(appDir, pythonExeName string) bool {
	cfgPath := filepath.Join(appDir, ".venv", "pyvenv.cfg")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return false
	}

	var homeDir, executable string
	for _, line := range strings.Split(string(raw), "\n") {
		line = strings.TrimSpace(line)
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key := strings.ToLower(strings.TrimSpace(k))
		val := strings.TrimSpace(v)
		switch key {
		case "home":
			homeDir = val
		case "executable":
			executable = val
		}
	}

	if executable != "" {
		if _, err := os.Stat(executable); os.IsNotExist(err) {
			return false
		}
		return true
	}
	if homeDir != "" {
		target := filepath.Join(homeDir, pythonExeName)
		if _, err := os.Stat(target); os.IsNotExist(err) {
			return false
		}
		return true
	}
	return false
}

func fileExists(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}
