# vsvx-engine

Builds of open-source tools used by the VSVX Softkeys panel for After Effects.

- **whisper-cli for macOS** (Apple Silicon and Intel), built by GitHub Actions from
  [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT license), build `b5130`.
  Download: see Releases.
- **whisper-cli for Windows x64, fallback engines** (release tag `whisper-win-b5130`, not "latest"):
  `whisper-cli-win-x64-compat.zip` (official whisper.cpp b5130 binaries + app-local Microsoft Visual C++ runtime DLLs) and
  `whisper-cli-win-x64-noavx.zip` (built from source: static runtime, no OpenMP, SSE2 only). Workflow `whisper-win.yml`, run by hand.
