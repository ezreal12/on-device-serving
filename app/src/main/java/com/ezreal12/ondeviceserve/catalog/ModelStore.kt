package com.ezreal12.ondeviceserve.catalog

/**
 * M3: 다운로드·이어받기·SHA 검증·삭제·용량.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M3), R-c.
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */

/** 다운로드 결과. */
data class DownloadResult(
    val id: String,
    val ok: Boolean,
    val bytes: Long,
    val reason: String? = null,
)

/** 저장소 사용량. */
data class StorageUsage(
    val usedBytes: Long,
    val freeBytes: Long,
)

interface ModelStore {
    suspend fun download(file: RepoFile, onProgress: (Long, Long) -> Unit): DownloadResult
    suspend fun verify(id: String, sha256: String): Boolean
    suspend fun delete(id: String)
    fun usage(): StorageUsage
}
