package com.ezreal12.ondeviceserve.catalog

/**
 * M3: HF API 실시간 조회 + 앱 측 필터(GGUF, 파일 단위).
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M3).
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */

/** 카탈로그 검색 조건. */
data class CatalogQuery(
    val text: String,
    val ggufOnly: Boolean = true,
    val limit: Int = 20,
)

/** 검색 결과 1건(모델 저장소 단위). */
data class CatalogEntry(
    val repoId: String,
    val modelName: String,
    val downloads: Long? = null,
    val license: String? = null,
)

/** 저장소 내 파일 1건. */
data class RepoFile(
    val repoId: String,
    val path: String,
    val sizeBytes: Long,
    val sha256: String? = null,
    val quantization: String? = null,
)

interface ModelCatalog {
    suspend fun search(query: CatalogQuery): List<CatalogEntry>
    suspend fun files(repo: String): List<RepoFile>
}
