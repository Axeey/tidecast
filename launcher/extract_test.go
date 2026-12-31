package main

import (
	"archive/zip"
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func buildTestZip(t *testing.T, files map[string]string) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatalf("zip create %q: %v", name, err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatalf("zip write %q: %v", name, err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("zip close: %v", err)
	}
	return buf.Bytes()
}

func TestCompareVersionStrings(t *testing.T) {
	cases := []struct {
		a, b string
		want int
	}{
		{"2.3.0", "2.2.3", 1},
		{"2.2.3", "2.3.0", -1},
		{"2.10.0", "2.3.0", 1},
		{"v2.3.0", "2.3.0", 0},
		{"2.3", "2.3.0", 0},
		{"2.3.0-rc1", "2.3.0", 0},
		{"2.4.0", "2.3.9", 1},
		{"3.0.0", "2.99.99", 1},
	}
	for _, tc := range cases {
		if got := compareVersionStrings(tc.a, tc.b); got != tc.want {
			t.Errorf("compareVersionStrings(%q, %q) = %d, want %d", tc.a, tc.b, got, tc.want)
		}
	}
}

func TestExtractVersionFromInitPy(t *testing.T) {
	cases := []struct {
		src  string
		want string
		ok   bool
	}{
		{`"""tidecast."""` + "\n\n__version__ = \"2.3.0\"\n", "2.3.0", true},
		{`__version__ = 'v2.4.1'`, "2.4.1", true},
		{`  __version__="2.2.3"`, "2.2.3", true},
		{`# no version here`, "", false},
	}
	for _, tc := range cases {
		got, ok := extractVersionFromInitPy(tc.src)
		if ok != tc.ok || got != tc.want {
			t.Errorf("extractVersionFromInitPy(%q) = (%q, %v), want (%q, %v)", tc.src, got, ok, tc.want, tc.ok)
		}
	}
}

func TestExtractFreshAndIdempotent(t *testing.T) {
	dir := t.TempDir()
	zipBytes := buildTestZip(t, map[string]string{
		"main.py":                 "print('v2.3.0')\n",
		"requirements.txt":        "mss>=9.0.1\n",
		"fisch_macro/__init__.py": "__version__ = \"2.3.0\"\n",
		"fisch_macro/vision.py":   "# vision v2.3.0\n",
	})

	res, err := extractAppZip(dir, zipBytes)
	if err != nil {
		t.Fatalf("first extract failed: %v", err)
	}
	if !res.Extracted || res.KeptNewer || res.EmbeddedVersion != "2.3.0" {
		t.Fatalf("unexpected first extract result: %+v", res)
	}

	// Second run with same bundle should be a fast no-op.
	res2, err := extractAppZip(dir, zipBytes)
	if err != nil {
		t.Fatalf("second extract failed: %v", err)
	}
	if res2.Extracted || res2.KeptNewer {
		t.Fatalf("expected idempotent skip, got: %+v", res2)
	}

	// Deleting main.py forces clean recovery even with matching .app_version.
	if err := os.Remove(filepath.Join(dir, "main.py")); err != nil {
		t.Fatal(err)
	}
	res3, err := extractAppZip(dir, zipBytes)
	if err != nil {
		t.Fatalf("recovery extract failed: %v", err)
	}
	if !res3.Extracted {
		t.Fatalf("expected recovery re-extraction when main.py missing, got: %+v", res3)
	}
}

func TestExtractNeverDowngradesAutoUpdatedInstall(t *testing.T) {
	dir := t.TempDir()

	// Simulate an in-app auto-updated v2.4.0 install with an old/different .app_version hash.
	if err := os.MkdirAll(filepath.Join(dir, "fisch_macro"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "main.py"), []byte("# v2.4.0 main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "fisch_macro", "__init__.py"), []byte("__version__ = \"2.4.0\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "fisch_macro", "vision.py"), []byte("# v2.4.0 vision\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".app_version"), []byte("stalehash1234567"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Launch an older v2.3.0 exe bundle against the v2.4.0 directory.
	olderZip := buildTestZip(t, map[string]string{
		"main.py":                 "# v2.3.0 main\n",
		"fisch_macro/__init__.py": "__version__ = \"2.3.0\"\n",
		"fisch_macro/vision.py":   "# v2.3.0 vision\n",
	})

	res, err := extractAppZip(dir, olderZip)
	if err != nil {
		t.Fatalf("extractAppZip failed: %v", err)
	}
	if res.Extracted || !res.KeptNewer {
		t.Fatalf("expected KeptNewer=true and Extracted=false, got: %+v", res)
	}

	gotVision, err := os.ReadFile(filepath.Join(dir, "fisch_macro", "vision.py"))
	if err != nil {
		t.Fatal(err)
	}
	if string(gotVision) != "# v2.4.0 vision\n" {
		t.Fatalf("newer auto-updated file was clobbered! got %q", string(gotVision))
	}
}

func TestExtractUpgradesWhilePreservingUserData(t *testing.T) {
	dir := t.TempDir()

	// Seed an older v2.2.3 install + user config, profiles, and venv.
	for _, sub := range []string{"fisch_macro", "profiles", ".venv/Scripts"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	seedFiles := map[string]string{
		"main.py":                 "# v2.2.3\n",
		"fisch_macro/__init__.py": "__version__ = \"2.2.3\"\n",
		"config.json":             `{"rod":"Black Fairy"}`,
		"config.json.bak":         `{"rod":"Old"}`,
		"profiles/blackfairy.json": `{"kp":1.5}`,
		".venv/Scripts/marker":    "keep-venv",
	}
	for rel, content := range seedFiles {
		if err := os.WriteFile(filepath.Join(dir, rel), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// Upgrade bundle (even if zip mistakenly included config/profiles/venv or traversal).
	newerZip := buildTestZip(t, map[string]string{
		"tidecast/main.py":                   "# v2.3.0\n",
		"tidecast/fisch_macro/__init__.py":   "__version__ = \"2.3.0\"\n",
		"tidecast/config.json":               `{"rod":"OVERWRITTEN"}`,
		"tidecast/profiles/blackfairy.json":  `{"kp":999}`,
		"tidecast/.venv/Scripts/marker":      "clobbered",
		"../escaped.txt":                     "evil",
		"tidecast/../../escaped2.txt":        "evil2",
		"C:/evil_drive.txt":                  "evil3",
	})

	res, err := extractAppZip(dir, newerZip)
	if err != nil {
		t.Fatalf("upgrade extract failed: %v", err)
	}
	if !res.Extracted || res.KeptNewer {
		t.Fatalf("expected upgrade extraction, got: %+v", res)
	}

	// Verify code updated
	gotMain, _ := os.ReadFile(filepath.Join(dir, "main.py"))
	if string(gotMain) != "# v2.3.0\n" {
		t.Fatalf("main.py was not upgraded: %q", string(gotMain))
	}
	// Verify all user data preserved untouched
	checks := map[string]string{
		"config.json":              `{"rod":"Black Fairy"}`,
		"config.json.bak":          `{"rod":"Old"}`,
		"profiles/blackfairy.json": `{"kp":1.5}`,
		".venv/Scripts/marker":     "keep-venv",
	}
	for rel, want := range checks {
		got, err := os.ReadFile(filepath.Join(dir, rel))
		if err != nil {
			t.Fatalf("missing preserved file %s: %v", rel, err)
		}
		if string(got) != want {
			t.Fatalf("preserved file %s changed: got %q want %q", rel, string(got), want)
		}
	}
	// Verify traversal files were NOT created outside dir
	if fileExists(filepath.Join(filepath.Dir(dir), "escaped.txt")) {
		t.Fatal("path traversal escaped temp dir!")
	}
}

func TestIsVenvHealthyAndRequirementsHash(t *testing.T) {
	dir := t.TempDir()
	basePyDir := t.TempDir()
	basePy := filepath.Join(basePyDir, "python.exe")
	if err := os.WriteFile(basePy, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}

	venvDir := filepath.Join(dir, ".venv")
	if err := os.MkdirAll(venvDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := "home = " + basePyDir + "\nexecutable = " + basePy + "\n"
	if err := os.WriteFile(filepath.Join(venvDir, "pyvenv.cfg"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	if !isVenvHealthy(dir, "python.exe") {
		t.Fatal("expected healthy venv when base python exists")
	}

	// Delete base Python -> venv should be detected as broken!
	if err := os.Remove(basePy); err != nil {
		t.Fatal(err)
	}
	if isVenvHealthy(dir, "python.exe") {
		t.Fatal("expected unhealthy venv after base python removed")
	}

	// Check requirementsHash sensitivity
	if err := os.WriteFile(filepath.Join(dir, "requirements.txt"), []byte("mss>=9.0.1\r\nnumpy>=1.26.0\r\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	h1, ok1 := requirementsHash(dir)
	if !ok1 || len(h1) != 16 {
		t.Fatalf("unexpected requirementsHash: %q %v", h1, ok1)
	}
	if err := os.WriteFile(filepath.Join(dir, "requirements.txt"), []byte("mss>=9.0.1\nnumpy>=1.26.0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	h2, _ := requirementsHash(dir)
	if h1 != h2 {
		t.Fatalf("CRLF vs LF should normalize identically: %q != %q", h1, h2)
	}
	if err := os.WriteFile(filepath.Join(dir, "requirements.txt"), []byte("mss>=9.0.1\nnumpy>=1.26.0\nscipy>=1.11\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	h3, _ := requirementsHash(dir)
	if h3 == h1 {
		t.Fatal("requirementsHash failed to detect added dependency")
	}
}
