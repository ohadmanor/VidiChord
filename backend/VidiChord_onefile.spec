# -*- mode: python ; coding: utf-8 -*-
"""Single-file PyInstaller build for VidiChord.

Produces one self-contained ``VidiChord.exe`` holding the Angular app, ffmpeg,
the Essentia binaries and every Python dependency, so the machine it runs on
needs no Python, no Node and no installs.

Build it with ``devops/scripts/build_release.bat``, which builds the frontend,
runs the tests and stamps the version first. This is the only build the
project ships: one file to hand over, at the cost of unpacking on launch.

Onefile means the bootloader unpacks the whole bundle - a good fraction of a
gigabyte - into a temporary directory on *every* launch, before any Python
runs. That wait is why the console window stays on: without it the delay looks
like a hang.

Written for PyInstaller 6.x. It deliberately avoids the ``cipher`` and
``win_private_assemblies`` arguments that version removed.
"""

import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

BACKEND_DIR = Path(SPECPATH).resolve()
REPO_DIR = BACKEND_DIR.parent
FRONTEND_DIST = REPO_DIR / "frontend" / "dist" / "frontend" / "browser"
ESSENTIA_DIR = BACKEND_DIR / "vidichord" / "vendor" / "essentia"
FFMPEG_DIR = BACKEND_DIR / "ffmpeg"
BUILD_DIR = BACKEND_DIR / "build"

# --- sanity checks ---------------------------------------------------------
# Failing here is far kinder than shipping an exe that serves a blank page or
# cannot decode audio.

if not (FRONTEND_DIST / "index.html").is_file():
    raise SystemExit(
        f"The Angular app is not built: no index.html under {FRONTEND_DIST}.\n"
        "Run devops/scripts/build_release.bat, or `npm run build` in frontend/."
    )

# Essentia no longer runs unless VIDICHORD_ESSENTIA=1 (lv-chordia and BTC made
# it redundant), so its binaries are bundled when present and skipped when not.
# Deleting vidichord/vendor/essentia leaves its AGPL binaries out of the exe.
BUNDLE_ESSENTIA = (ESSENTIA_DIR / "bin" / "streaming_extractor_music.exe").is_file()
if not BUNDLE_ESSENTIA:
    print(f"*** Building WITHOUT Essentia: no binaries in {ESSENTIA_DIR}.")


# --- version ---------------------------------------------------------------

def _read_version() -> str:
    """Pull ``__version__`` out of the package, the single source of truth."""
    source = (BACKEND_DIR / "vidichord" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', source, re.M)
    if not match:
        raise SystemExit("Could not find __version__ in vidichord/__init__.py")
    return match.group(1)


VERSION = _read_version()

# Windows wants exactly four numbers; "1.0.0" becomes (1, 0, 0, 0).
_parts = [int(part) for part in re.findall(r"\d+", VERSION)][:4]
_parts += [0] * (4 - len(_parts))
FILEVERS = tuple(_parts)

VERSION_RESOURCE = BUILD_DIR / "VidiChord_version.txt"
BUILD_DIR.mkdir(parents=True, exist_ok=True)
VERSION_RESOURCE.write_text(
    f"""VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={FILEVERS},
    prodvers={FILEVERS},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0),
  ),
  kids=[
    StringFileInfo([
      StringTable(
        '040904B0',
        [StringStruct('FileDescription', 'VidiChord - chord sheets from YouTube links'),
         StringStruct('FileVersion', '{VERSION}'),
         StringStruct('InternalName', 'VidiChord'),
         StringStruct('OriginalFilename', 'VidiChord.exe'),
         StringStruct('ProductName', 'VidiChord'),
         StringStruct('ProductVersion', '{VERSION}')])
    ]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""",
    encoding="utf-8",
)

ICON = BACKEND_DIR / "VidiChord.ico"
ICON_ARG = str(ICON) if ICON.is_file() else None

# Build a clean splash card (dark background + centered logo + room for status
# text) so the ~20 s onefile unpack has immediate visual feedback with no
# console window.
SPLASH_PNG = BUILD_DIR / "VidiChord_splash.png"
_LOGO_PNG = REPO_DIR / "frontend" / "public" / "VidiChord.png"
if _LOGO_PNG.is_file():
    try:
        from PIL import Image

        _card = Image.new("RGB", (340, 320), (24, 24, 27))
        _logo = Image.open(_LOGO_PNG).convert("RGBA")
        _logo.thumbnail((220, 220), Image.Resampling.LANCZOS)
        _x = (_card.width - _logo.width) // 2
        _y = 26
        _card.paste(_logo, (_x, _y), _logo)
        _card.save(SPLASH_PNG)
    except Exception as _splash_err:
        print(f"*** Note: could not generate splash image: {_splash_err}")
        SPLASH_PNG = _LOGO_PNG
else:
    SPLASH_PNG = None


# --- payload ---------------------------------------------------------------

datas = [
    # The server serves this directory; config.frontend_dir() looks for it
    # under sys._MEIPASS first.
    (str(FRONTEND_DIST), "frontend/dist/frontend/browser"),
]
if BUNDLE_ESSENTIA:
    # config.ESSENTIA_BIN resolves relative to the package directory, so this
    # has to land beside the (frozen) vidichord package, DLLs included.
    datas.append((str(ESSENTIA_DIR), "vidichord/vendor/essentia"))

# ffmpeg is normally downloaded on first use, but in a onefile build the
# download target lives inside the temporary extraction directory and is thrown
# away when the app exits - so it would be re-fetched on every launch. Bundling
# it is what makes the single file genuinely standalone.
if (FFMPEG_DIR / "ffmpeg.exe").is_file() and (FFMPEG_DIR / "ffprobe.exe").is_file():
    datas.append((str(FFMPEG_DIR), "ffmpeg"))
else:
    print("*** WARNING: backend/ffmpeg is missing ffmpeg.exe/ffprobe.exe.")
    print("*** The exe will download ffmpeg on every launch. Run")
    print("*** devops/scripts/build_release.bat, which fetches it before building.")

binaries = []
hiddenimports = [
    # uvicorn picks its loop, protocol and lifespan implementations by name at
    # runtime, so the analysis cannot see them.
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "python_multipart",
    "multipart",
    "ctranslate2",
    "soundfile",
    "soxr",
    "audioread",
    "pooch",
    "sklearn.utils._typedefs",
    "sklearn.neighbors._partition_nodes",
]

# librosa lazy-loads its submodules, faster-whisper ships the Silero VAD model
# as a data file, and yt-dlp imports its extractors by name - every one of
# these is invisible to static analysis.
for package in ("vidichord", "librosa", "faster_whisper", "yt_dlp"):
    hiddenimports += collect_submodules(package)

# yt-dlp and yt_dlp_ejs carry the JavaScript that answers YouTube's signature
# challenges, and read it back with importlib.resources - so it has to be
# bundled as data or every download is refused in the frozen build.
for package in ("librosa", "faster_whisper", "_soundfile_data", "yt_dlp", "yt_dlp_ejs"):
    try:
        datas += collect_data_files(package)
    except Exception as error:  # a missing optional package must not stop the build
        print(f"*** Note: no data files collected for {package}: {error}")

# The exe updates yt-dlp itself, into a folder beside it, and has to know which
# release it was built with to tell whether a download is newer. The package
# metadata says, once it is bundled: importlib.metadata then finds it.
datas += copy_metadata("yt-dlp")

# That loop cannot report the failure that matters: collect_data_files returns
# an empty list for a package that is not installed rather than raising, so a
# venv predating yt-dlp-ejs would build a green exe that refuses every YouTube
# download - the exact bug this release fixes. Nothing else catches it either:
# the test suite never builds a bundle, and the start-up check only asks the
# exe for /api/config. So check here, where it can still stop the build.
#
# The two packages must also agree: yt-dlp verifies the solver script's version
# and hash against its own vendored manifest and silently discards a mismatch,
# leaving Node with no script to run.
try:
    import yt_dlp_ejs
    from yt_dlp.extractor.youtube.jsc._builtin import vendor as _yt_dlp_vendor
except ImportError as error:
    raise SystemExit(
        f"*** {error}\n"
        "*** yt-dlp-ejs supplies the JavaScript that signs YouTube download\n"
        "*** links; without it the exe cannot download anything from YouTube.\n"
        "*** Run devops\\scripts\\build_release.bat, or: .venv\\Scripts\\pip install -r requirements.txt"
    )

if yt_dlp_ejs.version.split(".")[:2] != _yt_dlp_vendor.VERSION.split(".")[:2]:
    raise SystemExit(
        f"*** yt-dlp-ejs {yt_dlp_ejs.version} does not match the {_yt_dlp_vendor.VERSION}\n"
        "*** that this yt-dlp expects, so its solver script would be rejected at\n"
        "*** run time and YouTube downloads would fail. Reinstall the pair together:\n"
        "***   .venv\\Scripts\\pip install -U \"yt-dlp[default]\""
    )

# collect_data_files yields (source file, destination *directory*), so the
# filename to test is the first element.
_solver_scripts = [source for source, _ in datas if str(source).endswith(".js")]
if not _solver_scripts:
    raise SystemExit(
        "*** No JavaScript solver scripts were collected, so the exe could not\n"
        "*** sign a YouTube download link. Expected them from yt_dlp and yt_dlp_ejs."
    )
print(f"*** Bundling yt-dlp-ejs {yt_dlp_ejs.version} ({len(_solver_scripts)} solver scripts).")

for package in ("ctranslate2", "onnxruntime", "av"):
    try:
        binaries += collect_dynamic_libs(package)
    except Exception as error:
        print(f"*** Note: no dynamic libraries collected for {package}: {error}")

# madmom is optional: it supplies the beat grid's DBN decoder and one of the
# four chord engines, and needs Python <= 3.12 plus a C compiler. Without it the app still runs, so
# the build must not require it - but when it is installed its neural network
# models have to come along or every engine call fails at runtime.
try:
    import madmom  # noqa: F401

    hiddenimports += collect_submodules("madmom")
    datas += collect_data_files("madmom")
    print(f"*** Bundling madmom {madmom.__version__} (beat decoder, fourth chord engine).")
except Exception:
    print("*** Building WITHOUT madmom: beats from Beat This! peaks, three chord engines.")

# Stem separation is part of the app: Demucs, and the PyTorch it runs on. It is
# imported lazily, inside the function that separates, which PyInstaller's
# analysis still follows - but Demucs names its model classes in the model
# files it loads, and reads the list of models from YAML files in its own
# package, so both its submodules and its data have to be named here. PyTorch
# comes through the hook pyinstaller-hooks-contrib ships for it, which also
# keeps the Python source torch.jit needs at import time.
#
# A build without it must not pass for a complete one - the exe would say
# "not installed" to everyone who opens the mixer - so a venv without Demucs
# stops the build, as a venv without yt-dlp-ejs does above.
try:
    import demucs
    import demucs.api  # noqa: F401  (4.1 is the first release on PyPI with it)
    import torch
except ImportError as error:
    raise SystemExit(
        f"*** {error}\n"
        "*** Demucs and PyTorch separate every song into stems, and the exe is built\n"
        "*** with them. Run devops\\scripts\\build_release.bat, or:\n"
        "***   .venv\\Scripts\\pip install -r requirements.txt"
    )
hiddenimports += collect_submodules("demucs")
datas += collect_data_files("demucs")
print(f"*** Bundling Demucs {demucs.__version__} on torch {torch.__version__} (stem separation).")

# Beat This! tracks the beats on that same PyTorch. Its network is vendored in
# vidichord.vendor.beat_this, which the vidichord submodules above already
# cover; what it imports is named here because the import sits inside the
# function that loads it. Its checkpoint downloads on first use, as Demucs'
# model does.
hiddenimports += ["einops", "rotary_embedding_torch"]

# lv-chordia is the large-vocabulary chord engine. Its chord dictionaries are
# package data, read with importlib.resources, and its weights are installed
# outside the package (<prefix>/share/lv-chordia/cache_data), so both are named
# here; chordia_engine looks for the weights under "lv_chordia_weights". It is
# optional like madmom: without it the fusion runs on the other engines.
try:
    import lv_chordia  # noqa: F401

    _chordia_weights = Path(sys.prefix) / "share" / "lv-chordia" / "cache_data"
    if not any(_chordia_weights.glob("*.sdict")):
        raise ImportError(f"no weights in {_chordia_weights}")
    hiddenimports += collect_submodules("lv_chordia")
    datas += collect_data_files("lv_chordia")
    datas.append((str(_chordia_weights), "lv_chordia_weights"))
    print("*** Bundling lv-chordia (large-vocabulary chords).")
except ImportError as error:
    print(f"*** Building WITHOUT lv-chordia ({error}): no sevenths or inversions from it.")

# OpenVINO runs transcription and separation on an Intel GPU when asked to
# (VIDICHORD_WHISPER_BACKEND / VIDICHORD_DEMUCS_BACKEND=openvino). No PyInstaller
# hook exists for it, so its runtime is collected here, keeping the package's
# own layout (openvino/libs), where it looks for its device plugins. Left out:
# the NPU compiler (96 MB; neither model runs on this NPU) and the model
# converters the app never uses - only the IR reader and the PyTorch converter
# (the Demucs export) stay. The CPU plugin stays too: OpenVINO GenAI runs
# Whisper's tokenizer on it. Optional: without it both stages run as before.
_OPENVINO_SKIP = (
    "openvino_intel_npu_", "openvino_onnx_frontend", "openvino_tensorflow",
    "openvino_paddle_frontend", "openvino_gguf_frontend", "openvino_jax_frontend",
)
_OPENVINO_SKIP_MODULES = (
    "openvino.frontend.tensorflow", "openvino.frontend.paddle",
    "openvino.frontend.jax", "openvino.frontend.onnx",
)
try:
    import openvino  # noqa: F401
    import openvino_genai  # noqa: F401
    import openvino_tokenizers  # noqa: F401

    for package in ("openvino", "openvino_genai", "openvino_tokenizers"):
        hiddenimports += collect_submodules(
            package, filter=lambda name: not name.startswith(_OPENVINO_SKIP_MODULES))
        binaries += [entry for entry in collect_dynamic_libs(package)
                     if not Path(entry[0]).name.startswith(_OPENVINO_SKIP)]
        datas += collect_data_files(
            package, excludes=["**/*.dll", "**/*.lib", "**/*.pyi", "include/**", "cmake/**"])
    print("*** Bundling OpenVINO (Intel GPU transcription and separation).")
except ImportError as error:
    print(f"*** Building WITHOUT OpenVINO ({error}): no Intel GPU backend.")

a = Analysis(
    [str(BACKEND_DIR / "main.py")],
    pathex=[str(BACKEND_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Nothing here is imported by the app, and each one costs tens of
    # megabytes in a file users have to download.
    excludes=[
        # Demucs 4.1 reads and writes audio without it; only its training
        # extra wants it, and a developer's venv may have it for other work.
        "torchaudio",
        "tkinter",
        "matplotlib",
        "pytest",
        "_pytest",
        "Cython",
        "pyximport",
        "IPython",
        "notebook",
        # Pillow is a build-time dependency only - it converts the app logo
        # into the exe icon. The analysis reaches it through
        # sklearn.datasets, where the import sits inside a try/except in a
        # function VidiChord never calls.
        "PIL",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

splash = (
    Splash(
        str(SPLASH_PNG),
        binaries=a.binaries,
        datas=a.datas,
        text_pos=(20, 286),
        text_size=10,
        text_color="#d4d4d8",
        text_default="Loading VidiChord...",
        minify_script=True,
        always_on_top=False,
    )
    if SPLASH_PNG is not None and SPLASH_PNG.is_file()
    else None
)

exe = EXE(
    pyz,
    a.scripts,
    *([splash, splash.binaries] if splash is not None else []),
    a.binaries,
    a.datas,
    [],
    name="VidiChord",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX is off on purpose. It mangles the ctranslate2 and onnxruntime DLLs
    # this app loads, and packed executables trip antivirus heuristics - a bad
    # trade for a file people are asked to download and trust.
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    # Windowless build: a splash screen covers the unpack wait, a system tray
    # icon provides Open / Open Log / Quit, and stdout/stderr go to VidiChord.log.
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON_ARG,
    version=str(VERSION_RESOURCE),
)
