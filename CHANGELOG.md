# Changelog

All notable changes to **FlashBEV**, newest first. Dates are `YYYY-MM-DD`.
Format follows [Keep a Changelog](https://keepachangelog.com/);
versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

_Upcoming features land here, then ship in the next dated release._

## [1.0.0] — 2026-07-25 · Initial release

- **📄 Paper released** — preprint on arXiv ([2607.10071](https://arxiv.org/abs/2607.10071)); accepted to **ECCV 2026** (Springer LNCS proceedings to appear ~Sept 2026).
- **💻 Code released** — first public version.

### Added
- **FlashBEV** view-transformation operator (PyTorch + fused, IO-aware CUDA kernel): mathematically exact to Tensorized Sampling-VT, **>37× lower peak GPU memory** (independent of height bins), **~5× faster** forward.
- **TensorRT plugin** for FlashBEV (exact, `MaxErr = 0`).
- **FlashSCA** operator — the FlashBEV idea extended to BEVFormer's Spatial Cross-Attention.
- Reproduction scripts for the paper's operator-level results (numerical equivalence, VT forward/backward latency & memory, Z/BEV-grid/channel scaling, fixed-budget capacity, multi-GPU speedup, TensorRT Table 6).
- [Project page](https://yokosyun.github.io/FlashBEV/) and documentation.

[Unreleased]: https://github.com/yokosyun/FlashBEV/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/yokosyun/FlashBEV/releases/tag/v1.0.0
