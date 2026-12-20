# On-Device Serving

Last updated: 2026-12-20

Android 기기에서 로컬 LLM(gguf)을 `llama.cpp`로 실행하고, 같은 기기에서 HTTP API 서버로 제공하는 앱입니다.

## 주요 기능

- **로컬 추론 엔진**: `app/src/main/cpp/llama.cpp`를 JNI(`libondevice_llm.so`)로 감싸 GGUF 모델을 로드·생성합니다.
- **백엔드 선택**: `CPU`, `OPENCL`, `HEXAGON`(HTP/NPU) 중 하나를 선택합니다. 별도 선택이 없으면 `HEXAGON`을 먼저 시도하고 실패 시 `CPU`로 1회 폴백합니다. 명시 선택 시 폴백하지 않습니다.
- **HTTP 서버 (기본 포트 8080, `0.0.0.0` 바인딩)**
  - `GET /`: 인증 없는 웹 채팅 페이지
  - `GET /health`: 상태(`ok`/`not_ready`), 모델, 백엔드 반환 (인증 없음)
  - `GET /v1/models`, `POST /v1/chat/completions`: `Authorization: Bearer <apiKey>` 인증. OpenAI 형식 요청/응답과 SSE 스트리밍(`stream: true`)을 지원합니다.
  - `GET /admin/state`, `GET /metrics/summary`: 루프백 클라이언트 전용(그 외에는 404로 숨김). 요청 수, TTFT, decode/prefill 속도, 오류 집계를 반환합니다.
- **모델 카탈로그**: Hugging Face API에서 GGUF 모델을 검색하고, 이어받기와 SHA-256 검증을 포함해 `filesDir/models`로 다운로드합니다.
- **UI**: 메인 화면에서 모델 경로·프롬프트 추론, 서버 시작/정지, API 키 확인을 수행합니다. `CatalogActivity`는 Hugging Face 모델 검색/다운로드, `SettingsActivity`는 `files/config.json`의 `hfApiKey` 저장을 담당합니다.
- **Foreground Service**: `ServingService`(타입 `specialUse`)가 로드된 모델을 상주시키며 서버를 유지합니다.

## API 사용 예시

서버 시작 시 `files/config.json`에 `apiKey`가 없으면 자동 생성되어 저장됩니다. 앱 화면에서 키를 확인할 수 있습니다.

```bash
curl http://<기기-IP>:8080/health

curl http://<기기-IP>:8080/v1/models \
  -H "Authorization: Bearer <apiKey>"

curl http://<기기-IP>:8080/v1/chat/completions \
  -H "Authorization: Bearer <apiKey>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "<활성 모델 id>",
    "messages": [{"role": "user", "content": "안녕하세요"}],
    "stream": false
  }'
```

- `model` 필드는 현재 활성 모델 id(앱에서 로드한 모델 경로 문자열)와 정확히 일치해야 합니다.
- `messages`의 `content`는 텍스트 문자열만 지원합니다. 이미지/오디오 content-part 배열과 `n != 1`, 지원하지 않는 최상위 파라미터는 거절됩니다.
- 지원 파라미터: `model`, `messages`, `stream`, `stream_options`, `max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `stop`, `n`, `user`.

## 실행 방법

앱을 빌드해 Android 기기(arm64-v8a)에 설치한 뒤:

1. 메인 화면에서 모델 경로를 입력하거나 `CatalogActivity`에서 GGUF 모델을 검색·다운로드합니다.
2. "서버 시작"으로 모델을 로드하고 Foreground Service를 시작합니다. (또는 "추론 실행"으로 화면에서 바로 추론)
3. 브라우저에서 `http://<기기-IP>:8080/`을 열거나 위 API를 호출합니다.

`adb` 인텐트 extra로 자동 실행도 가능합니다 (`MainActivity` 기준): `autorun`, `startServer`, `stopServer`, `model`, `backend`(`CPU`/`OPENCL`/`HEXAGON`).

```bash
adb shell am start -n com.ezreal12.ondeviceserve/.MainActivity \
  --ez startServer true \
  --es model /path/to/model.gguf
```

## 저장소 구조

```
.
├── build.gradle.kts          # AGP 8.6.1, Kotlin 2.0.21
├── settings.gradle.kts       # rootProject.name = "ondevice-llm", include(":app")
├── gradle.properties
├── gradlew / gradlew.bat     # Gradle 8.10.2 wrapper
└── app/
    ├── build.gradle.kts      # applicationId com.ezreal12.ondeviceserve, minSdk 34, targetSdk 35
    └── src/main/
        ├── AndroidManifest.xml
        ├── java/com/ezreal12/ondeviceserve/
        │   ├── MainActivity.kt
        │   ├── catalog/      # Hugging Face 검색(HfCatalogImpl), 다운로드/저장(ModelStoreImpl)
        │   ├── engine/       # LlamaEngine, LlamaNative(JNI), Backend
        │   ├── http/         # ApiServer, ChatHandler, ChatPage, AdminEndpoints, Auth
        │   ├── metrics/      # 요청 로그 SQLite 저장
        │   ├── service/      # ServingRuntime, ServingService(Foreground)
        │   ├── telemetry/    # 전력/프로세스 텔레메트리
        │   ├── experiment/   # 실험 훅
        │   └── ui/           # CatalogActivity, SettingsActivity
        └── cpp/
            ├── CMakeLists.txt
            ├── jni/llm_bridge.cpp
            ├── llama.cpp/            # vendored llama.cpp
            ├── third_party/OpenCL-Headers
            ├── third_party/opencl-stub
            └── jni/libomp
```

## 요구사항 / 주의사항

- **빌드 환경**: compileSdk 35, minSdk 34(Android 14), NDK `27.0.12077973`, CMake `3.22.1`, JDK 17, Gradle 8.10.2. ABI는 `arm64-v8a`만 포함합니다.
- **로컬 경로 의존성**: `app/build.gradle.kts`에 `C:\Android\ndk\27.0.12077973`, `C:\Android\cmake\3.22.1`, `<repoRoot>/tools/ninja/ninja.exe` 같은 로컬 경로가 들어 있습니다. 다른 환경에서는 이 경로들을 맞춰야 합니다.
- **Hexagon SDK**: NPU 백엔드 빌드는 `HEXAGON_SDK_ROOT`(후보 `<repoRoot>/.tools/Hexagon_SDK/6.7.0.0` 등)와 `HEXAGON_TOOLS_ROOT`가 필요하며, 없으면 Gradle 설정 단계에서 실패합니다. `-PhexagonSdkRoot`, `-PhexagonToolsRoot` 또는 환경 변수로 지정할 수 있습니다.
- **OpenCL**: OpenCL 백엔드는 `third_party/OpenCL-Headers`와 링크 스텁을 사용하고, 런타임에는 기기의 `/vendor/lib64/libOpenCL.so`가 필요합니다. 매니페스트에 `libOpenCL.so`, `libcdsprpc.so` `uses-library`가 선언되어 있습니다.
- `files/config.json`의 `apiKey`와 `hfApiKey`는 비밀 값입니다. `/admin/state`는 키를 마스킹해 반환하지만, 기기 파일을 직접 다룰 때는 노출에 주의해야 합니다.
- 생성 중단 API가 없어 요청을 중단해도 네이티브 루프는 끝까지 실행됩니다(`LlamaEngine` 주석 기준).
