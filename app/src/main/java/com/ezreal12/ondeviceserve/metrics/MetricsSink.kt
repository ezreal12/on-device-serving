package com.ezreal12.ondeviceserve.metrics

/**
 * M5: 요청/자원 레코드 저장, 조회, 내보내기.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M5), §6-1.
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */

/** 내보내기 형식(D-16: JSONL / CSV). */
enum class ExportFormat {
    JSONL,
    CSV,
}

/** 조회 필터. null 필드는 조건 없음. */
data class MetricFilter(
    val modelId: String? = null,
    val backend: String? = null,
    val status: Int? = null,
    val fromEpochMs: Long? = null,
    val toEpochMs: Long? = null,
)

/** request_log 1행(§6-1). 원문을 저장한다(D-16). */
data class RequestRecord(
    val id: String,
    val startedAt: Long,
    val firstTokenAt: Long? = null,
    val endedAt: Long? = null,
    val clientIp: String,
    val userAgent: String? = null,
    val modelId: String,
    val backend: String,
    val paramsJson: String,
    val promptText: String,
    val responseText: String? = null,
    val promptTokens: Int? = null,
    val completionTokens: Int? = null,
    val ttftMs: Long? = null,
    val prefillTokPerSec: Double? = null,
    val decodeTokPerSec: Double? = null,
    val status: Int,
    val errorType: String? = null,
    val expRunId: String? = null,
)

/** 내보내기 결과. */
data class ExportResult(
    val path: String,
    val bytes: Long,
)

interface MetricsSink {
    suspend fun record(rec: RequestRecord)
    suspend fun query(filter: MetricFilter): List<RequestRecord>
    suspend fun export(format: ExportFormat): ExportResult
}
