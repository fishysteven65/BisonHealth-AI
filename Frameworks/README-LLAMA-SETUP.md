# llama.cpp On-Device LLM Setup

The on-device llama.cpp provider uses a pre-compiled `llama.xcframework` to run GGUF-format
language models locally on iPhone and iPad. The framework is **not committed to git** (it's
~624 MB and architecture-specific), so each developer must install it locally.

## Framework Location

```
BisonHealth-AI/
├── HealthApp/                 # Xcode project
└── Frameworks/
    └── llama.xcframework/     # <- Place framework here (gitignored)
```

## Initial Setup

### Step 1: Get the Framework

Choose one source:

**Option A — Download a prebuilt release (recommended):**

1. Visit https://github.com/ggml-org/llama.cpp/releases
2. Download `llama-bXXXX-xcframework.zip` (where `XXXX` is the build number)
3. Extract and copy:

```bash
cd ~/Downloads
unzip llama-bXXXX-xcframework.zip
mkdir -p /Users/$USER/Sources/BisonHealth-AI/Frameworks
cp -R llama.xcframework /Users/$USER/Sources/BisonHealth-AI/Frameworks/
```

**Option B — Build from source:**

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
./scripts/build-xcframework.sh
cp -R build/llama.xcframework /Users/$USER/Sources/BisonHealth-AI/Frameworks/
```

**Option C — Copy from BisonNotes-Ai if you already have it:**

```bash
cp -R /path/to/BisonNotes-Ai/Frameworks/llama.xcframework \
      /Users/$USER/Sources/BisonHealth-AI/Frameworks/
```

### Step 2: Add to the Xcode Project

The framework cannot be wired up by the code in this repo — it must be added through
the Xcode UI:

1. Open `HealthApp/HealthApp.xcodeproj` in Xcode
2. Select the project in the navigator
3. Select the **HealthApp** target
4. **General** tab → **Frameworks, Libraries, and Embedded Content**
5. Click **+** → **Add Other...** → **Add Files...**
6. Navigate to `Frameworks/llama.xcframework` and select it
7. Ensure it's set to **Embed & Sign**

### Step 3: Verify Build Settings (only if Xcode reports "module not found")

1. Target → **Build Settings**
2. Search "Framework Search Paths" → add `$(PROJECT_DIR)/../Frameworks` (recursive)
3. Search "Header Search Paths" → add `$(PROJECT_DIR)/../Frameworks/llama.xcframework/Headers` (recursive)

### Step 4: Build and Test

The Swift side of the integration is already in place under
`HealthApp/HealthApp/LlamaCppOnDevice/`. Once the framework is linked, the project
should build and **Settings → AI Provider → llama.cpp On-Device** becomes a usable option.

## Updating the Framework

When a new llama.cpp release ships:

1. Download the new `llama-bXXXX-xcframework.zip`
2. Replace `Frameworks/llama.xcframework/` with the new contents
3. In Xcode: **Product → Clean Build Folder** (⌘⇧K)
4. Delete the app from simulator/device, then rebuild

The Swift bridge code calls a small set of llama.cpp C functions. Most releases are
compatible, but breaking renames in the C API can require code updates — check
`HealthApp/HealthApp/LlamaCppOnDevice/LlamaCppEngine.swift` if you see compile errors
after an update.

## Framework Slices

The prebuilt `llama.xcframework` contains:

- `ios-arm64`              — Physical iPhone/iPad
- `ios-arm64_x86_64-simulator` — iOS Simulator
- `macos-arm64_x86_64`     — macOS

BisonHealth-AI does not currently ship a Mac Catalyst target, so the maccatalyst slice
is not needed. If you ever add Mac Catalyst support, see the matching guide in
BisonNotes-Ai for the manual slice-creation steps (requires `lipo` + `vtool`).

## Model Storage

Downloaded GGUF models live at:

```
Application Support/LlamaCppOnDeviceModels/
```

This directory is excluded from iCloud backup. Models are downloaded from Hugging
Face on first use through the in-app settings screen — they are not bundled with
the app.

## Recommended Quantization

The catalog ships with Q4_K_M (good quality + size balance). Other quantizations the
framework supports:

| Quant | Quality | Notes |
|-------|---------|-------|
| Q2_K  | Lower   | Not recommended |
| Q4_K_M | Good   | ✅ Default |
| Q5_K_M | Better  | If RAM allows |
| Q8_0  | Best    | Large; only for high-RAM devices |

## Troubleshooting

**"No such module 'llama'"** — Step 2 was skipped or "Embed & Sign" wasn't selected.

**Metal errors in the iOS Simulator** — Expected. The engine compiles out the
llama.cpp code paths inside the simulator (`#if !targetEnvironment(simulator)`). To
actually run inference you need a physical device.

**Out-of-memory crashes during inference** — The device doesn't have headroom for the
chosen model. Pick a smaller quantization or model. Inference also needs the
`com.apple.developer.kernel.increased-memory-limit` entitlement on iOS to use more
than ~3 GB.

## Why isn't the framework committed?

It's ~624 MB and platform/build-specific. Committing it would bloat clone times and
make framework upgrades noisy in diffs. Keeping it out of git mirrors the same
arrangement used in BisonNotes-Ai.
