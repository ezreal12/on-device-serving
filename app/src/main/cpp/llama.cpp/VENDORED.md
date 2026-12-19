# Vendored llama.cpp

- upstream: https://github.com/ggml-org/llama.cpp
- base commit: `94f3af3d09e74a0fb35f703194318d3b4037714a` (2026-11-22, "mtmd: speed up shared audio FFT (#32815)")
- vendored: 2026-11-25

## 정책

이 디렉터리는 **우리 저장소가 직접 관리하는 소스**다. 업스트림 `.git` 은 제거했다.
커스텀 네이티브 수정(Hexagon HTP 경로, 백엔드 튜닝 등)은 이 트리에서 직접 하고, 우리 저장소 커밋으로 기록한다.

제외된 경로(디스크에는 있으나 git 미추적):

- `models/` — 테스트용 GGUF 어휘 파일(약 75MB)
- `docs/` — 업스트림 문서 이미지(약 46MB)
- `.git/` — 제거함

업스트림 변경을 가져올 때는 별도 브랜치에서 `git remote add upstream` + `git subtree`/수동 diff 로 병합한다.
