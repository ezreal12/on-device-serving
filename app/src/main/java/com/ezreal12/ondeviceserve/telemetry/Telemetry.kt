package com.ezreal12.ondeviceserve.telemetry

/**
 * M7: /proc·/sys 시도, 배터리·열·메모리 스냅샷, 실패 항목 폴백.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M7), §8-1.
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */

/** resource_sample 1행(§6-2). 접근 실패 항목은 null 이고 procJson 에 사유를 남긴다. */
data class ResourceSnapshot(
    val sampledAt: Long,
    val batteryPct: Int? = null,
    val currentUa: Int? = null,
    val tempC: Double? = null,
    val thermalStatus: String? = null,
    val rssKb: Long? = null,
    val procJson: String? = null,
)

interface Telemetry {
    suspend fun snapshot(): ResourceSnapshot
}
