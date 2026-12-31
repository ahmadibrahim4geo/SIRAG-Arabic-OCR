# Changelog

## [3.0.1](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/compare/v3.0.0...v3.0.1) (2026-12-31)


### Documentation

* cross-link live Hugging Face Space demo across README and GitHub Pages ([331fc16](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/commit/331fc16c0bf112ca6642901b00cc6968add4a534))

## [3.0.0](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/compare/v2.0.0...v3.0.0) (2026-12-31)


### Features

* **Next-generation V6/S4 neural OCR bundle (8 embedded ONNX models, 157.1 MB total):**
  * Refreshed primary Arabic reader (`models/v2.onnx`, `v6-s4-aligned_soup_v6_plus-fp16w`, 284-character alphabet) lowering real-book holdout Strict CER to **0.717%** (Exact Match **70.83%**, DER **0.0%**) and stress holdout CER to **5.002%** (Exact Match **54.75%**), alongside INT8 `models/v2-int8.onnx` and FP32 safetensors weights.
  * Added dedicated `book/table_unet.onnx` (3.65 MB) table grid segmentation model with multi-page table stitching and native Excel (`.xlsx`) export.
  * Optimized `book/layout.onnx` from 163.8 MB down to **82.4 MB** while preserving 20-class academic & heritage layout fidelity.
  * Added 7-type mathematical & scientific equation recognition with 100% valid Word OMML & HTML MathML output, Word-to-PDF confidence repair, and camera perspective & book-spine dewarping.
* **Major Arabic RTL Desktop GUI overhaul:**
  * Master-Detail multi-file workspace: non-overflowing vertical file queue cards with live per-file status badges, independent per-file output folders (or optional merge), instant per-file Outputs, Text Preview (with live search & font zoom), and color-coded live Operation Logs.
  * Automatic hardware detection (CPU model, logical cores, free RAM, ONNX accelerator) in the redesigned **«الإعدادات» (Settings)** dialog with persistent `QSettings`, smart-locked interdependent options, model selector (`v2` / `v2-int8`), Excel export toggle, and TTA max-accuracy mode.
  * Added **«عن البرنامج» (About)** dialog with developer attribution (Ahmad Ibrahim) and direct links to Portfolio, GitHub, Hugging Face, and Project Page.
  * 100% Arabic RTL splash screen (`splash.png`) and installer banners featuring the official SIRAG emblem and developer credit.
* **Clean-upgrade Windows Setup Installer (`SIRAG-Arabic-OCR-Setup-3.0.0.exe`):** automatically detects and cleanly removes any previous installation from its roots before installing v3.0.0.
* **Interactive GitHub Pages portal (`index.html`):** designed with TAFi Design Skill v0.2.4, cross-linked with GitHub Releases, README, and Hugging Face Model Hub.


### Bug Fixes

* **Quick image-to-text & clipboard paste (`Ctrl+V`):** fixed broken `analyze_page` and `load_models_from_paths` calls in GUI quick-image mode and ensured `.txt` artifacts are written and displayed in Outputs.


## [2.0.0](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/compare/v0.1.2...v2.0.0) (2026-12-27)


### Features

* **v3 improved neural reader (soup25):** publish refreshed v2 ONNX/PyTorch model artifacts trained on the cleaned v3 corpus, lowering strict CER on the held-out evaluation while preserving the Arabic empty-output guard (`all_empty=True`).
* **1-to-1 spatial page layout engine:** native Word tables (`w:gridSpan` / `w:vMerge`), numbered and bulleted lists, cover-safe page numbering, locked two-column layouts, and searchable PDF export.
* **Hybrid digital + neural OCR engine:** detect corrupted CMap/PUA layers and fall back to the embedded `v2.onnx` reader.
* **Redesigned Arabic RTL desktop GUI:** compact 940x650 layout with dedicated Properties dialog, sheet-based page range, and offline-first defaults.
* **Reproducible evaluation and release tooling:** dataset lockfiles, contamination audit, v3 data builders, model-soup script, and Windows PyInstaller/Inno Setup packaging (`SIRAG-Arabic-OCR-Setup-2.0.0.exe`).


### Bug Fixes

* **Portability and test reliability:** make the evaluation harness Windows-compatible (`resource` fallback, font discovery, `waraqa-v1` acceptance fixture path) and resolve all repository lint/format findings.
* **Release metadata:** align `VERSION`, `CHANGELOG.md`, and `.release-please-manifest.json` with the published `v2.0.0` release.


## [0.1.2](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/compare/v0.1.1...v0.1.2) (2026-12-14)


### Bug Fixes

* address all 42 deep-dive audit findings and benchmark overlap audit ([#2](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/issues/2)) ([e2cafa9](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/commit/e2cafa90793e15fa19d52de7220103b2743e9d25))
