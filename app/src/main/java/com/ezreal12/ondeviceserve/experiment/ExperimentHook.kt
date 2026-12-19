package com.ezreal12.ondeviceserve.experiment

/**
 * M6: 요청 경로에 꽂히는 교체 지점(프리필/디코드/샘플링 전후).
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M6), §7.
 *
 * 기본 구현은 설계상 no-op 이며, 실험은 이 인터페이스의 구현 교체로 한다(D-17).
 * 구현: [com.ezreal12.ondeviceserve.experiment.hooks.NoOpHook],
 *       [com.ezreal12.ondeviceserve.experiment.hooks.StopAtNewlineHook].
 *
 * 생성 중단: 브리지에 중단 API 가 없으므로(LlamaEngine KDoc 4) 중단 지점은 수집자 쪽이다.
 * [onTokenChunk] 가 true 를 돌려주면 수집자가 Flow 수집을 끝낸다(네이티브 루프는 끝까지 돈다).
 * 구현 클래스는 아직 없다.
 */

/** 훅이 받는 생성 문맥. */
data class GenContext(
    val requestId: String,
    val modelId: String,
    val promptTokens: Int = 0,
    val generatedTokens: Int = 0,
)

interface ExperimentHook {
    /** 실험 기록(experiment.variant)에 남는 식별자. */
    val id: String

    suspend fun beforePrefill(ctx: GenContext) {}
    suspend fun afterPrefill(ctx: GenContext) {}
    suspend fun beforeDecode(ctx: GenContext) {}

    /**
     * 디코드 조각 1건이 도착할 때마다 호출된다.
     * @return true 면 그 조각을 마지막으로 수집을 끝낸다(생성 중단).
     */
    suspend fun onTokenChunk(ctx: GenContext, chunk: String): Boolean = false

    suspend fun afterDecode(ctx: GenContext) {}
}
