package com.ezreal12.ondeviceserve.engine

/**
 * M2: CPU / OpenCL(Adreno) / Hexagon 중 하나를 준비·검증.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M2), §4-5.
 * 배타 선택(D-12). 자동 폴백 없음(R-a).
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */

/** 백엔드 종류. 동시 선택 없음(D-12). */
enum class BackendKind {
    CPU,
    OPENCL,
    HEXAGON,
}

/** 사용 가능 여부와 사유. */
data class ProbeResult(
    val available: Boolean,
    val reason: String? = null,
)

/** 준비 단계 결과. */
data class PrepareResult(
    val ready: Boolean,
    val reason: String? = null,
)

/**
 * Hexagon(HTP) 런타임 장치 이름. llama 의 장치 선택 API 에 그대로 넣는 문자열이다.
 * 근거: vendored ggml-hexagon.cpp:3823 `opt_device_configs[0].name = "HTP0";`,
 * 장치 속성 이름도 이 구성 이름에서 온다(같은 파일 :3093 `props->name =
 * ggml_backend_hexagon_device_get_name(dev);`).
 */
const val HEXAGON_DEVICE_NAME: String = "HTP0"

interface Backend {
    val kind: BackendKind
    suspend fun probe(): ProbeResult
    suspend fun prepare(): PrepareResult
}
