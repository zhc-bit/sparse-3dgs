# Round 42 preregistration, 2026-12-18
Parent 4b0d1d7914f57c22ae4be52e4efec04ed31139eb. Only DTU 24 37 40 106, input 22 25 28. No video. No transfer or test scans.
A. Reload sealed K on three saved cameras for RGB, alpha, median and integrity checks. Independent K from verified triplet manifests. Record nondeterminism separately from reload. Repeat cold and warm empty-output fits on one device for timing, no intermediate reuse. Verify SHA256, view counts and 3*672*504.
B. Matched, native, native with unavailable border masked. Require maximum analytic projection error <=0.05px, at least 3/4 lower full L200, common CD increase <=0.02mm mean and <=0.05mm each for native selection.
C. Full MAtCha DA2 vs DA3-LARGE-1.1 single image inverse depth, common MASt3R anchors and 7000 steps. No fallback.
D. 25 held-out cameras, seed 23. Report both DTU directions, F1/F5, L5/L200 with full miss penalty, per-view then per-scene means, dark pixels separate from missing geometry. Report cold/warm timings and failures. Reassessment on matched K first.
