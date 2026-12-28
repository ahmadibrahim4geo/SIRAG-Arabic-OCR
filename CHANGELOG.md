# Changelog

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
