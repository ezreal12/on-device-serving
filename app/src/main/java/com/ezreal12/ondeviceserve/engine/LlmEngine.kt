package com.ezreal12.ondeviceserve.engine

/**
 * M1: 모델 로드/언로드, 토큰 생성, 엔진 수준 지표, 능력 질의.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M1).
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */
import kotlinx.coroutines.flow.Flow

/** 로드 대상 모델 참조. */
data class ModelRef(
    val id: String,
    val displayName: String,
    val quantization: String,
)

/** 모델 로드 결과. 실패 사유를 숨기지 않는다(R-a). */
data class LoadResult(
    val ok: Boolean,
    val reason: String? = null,
)

/** 채팅 메시지 1건. */
data class ChatMessage(
    val role: String,
    val content: String,
)

/** 생성 요청. temperature/topP/maxTokens 는 서버 기본값을 쓰면 null. */
data class ChatRequest(
    val model: String,
    val messages: List<ChatMessage>,
    val temperature: Double? = null,
    val topP: Double? = null,
    val maxTokens: Int? = null,
    val stream: Boolean = true,
    /**
     * OpenAI `stop` 파라미터. 문자열 1개 또는 배열이 [com.ezreal12.ondeviceserve.http.ChatHandler]
     * 에서 이 목록으로 정규화된다. 엔진은 이 값을 네이티브 stop 키
     * (`ONDEVICE_LLM_STOP_SEQ`, 쉼표 구분)로 넘긴다.
     */
    val stop: List<String>? = null,
)

/** 스트리밍 이벤트. */
sealed interface TokenEvent {
    data class Token(val text: String) : TokenEvent
    /**
     * 생성 1건의 정상 종료.
     *
     * @param finishReason 브리지의 종료 이유 코드를 옮긴 값: "stop"(EOG) | "length" | "stop_sequence".
     * @param cacheHitTokens 프리픽스 캐시로 재사용한 프롬프트 토큰 수(실측, 미지원이면 0).
     */
    data class Done(
        val promptTokens: Int,
        val completionTokens: Int,
        val finishReason: String = "stop",
        val cacheHitTokens: Int = 0,
    ) : TokenEvent
    data class Failed(val errorType: String, val message: String) : TokenEvent
}

/** 엔진 수준 지표. 측정 불가 항목은 null. */
data class EngineMetrics(
    val ttftMs: Long? = null,
    val prefillTokPerSec: Double? = null,
    val decodeTokPerSec: Double? = null,
    val peakRssKb: Long? = null,
)

/** 엔진 능력 질의 결과. */
data class Capabilities(
    val contextLength: Int,
    val quantization: String,
    val backendKind: BackendKind,
)

interface LlmEngine {
    suspend fun load(model: ModelRef, backend: BackendKind): LoadResult
    suspend fun unload()
    fun generate(req: ChatRequest): Flow<TokenEvent>
    fun metrics(): EngineMetrics
    fun capabilities(): Capabilities

    /**
     * 모델 내장 채팅 템플릿으로 메시지를 프롬프트 문자열로 바꿉니다.
     *
     * 템플릿을 적용할 수 없으면 `null` 을 돌려줍니다(사유는 구현체가 로그/오류로 남깁니다).
     * 기본 구현은 템플릿을 모르므로 항상 `null` 입니다.
     */
    fun applyChatTemplate(messages: List<ChatMessage>): String? = null
}
