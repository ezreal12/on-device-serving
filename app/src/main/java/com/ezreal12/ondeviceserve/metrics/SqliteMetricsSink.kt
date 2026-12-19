package com.ezreal12.ondeviceserve.metrics

import android.content.Context
import java.io.File

/**
 * M5: [MetricsSink] 의 SQLite 구현.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M5), §6-1, §6-6 (D-16).
 *
 * - `record`: 호출 스레드에서 즉시 INSERT 한다(버퍼링·배치 없음). 실패 요청도 `status`/`error_type`
 *   을 그대로 가진 채 같은 경로로 저장된다.
 * - `query`: `started_at DESC` 기준 최근 [queryLimit] 건. 더 세밀한 개수는 [queryRecent] 로 받는다.
 * - `export`: `exportDir()/request_log.jsonl` 또는 `request_log.csv` 에 **추가** 기록한다.
 *   경로는 기기에서 `Environment.getExternalStorageDirectory()` 기준이 아니라 앱 전용 외부 저장소
 *   (`getExternalFilesDir(null)/export`)이며, 외부 저장소를 못 쓰면 내부 `filesDir/export` 로 떨어진다.
 *
 * 종료 시 [close] 를 호출해 DB 커넥션을 닫는다.
 */
class SqliteMetricsSink(
    context: Context,
    private val queryLimit: Int = DEFAULT_QUERY_LIMIT,
) : MetricsSink {

    private val appContext: Context = context.applicationContext
    private val appDb: AppDb = AppDb(appContext)

    init {
        require(queryLimit > 0) { "queryLimit must be > 0: $queryLimit" }
    }

    /** 즉시 INSERT. 반환 전에 행이 커밋된다. */
    override suspend fun record(rec: RequestRecord) {
        appDb.insert(rec)
    }

    /** 최근 [queryLimit] 건. */
    override suspend fun query(filter: MetricFilter): List<RequestRecord> =
        appDb.queryRecent(queryLimit, filter)

    /** 임의 개수 조회. */
    suspend fun queryRecent(limit: Int, filter: MetricFilter = MetricFilter()): List<RequestRecord> =
        appDb.queryRecent(limit, filter)

    /** 필터에 맞는 행 수(내보내기 검증용). */
    fun count(filter: MetricFilter = MetricFilter()): Int = appDb.count(filter)

    override suspend fun export(format: ExportFormat): ExportResult {
        val file = exportFile(format)
        val bytes = when (format) {
            ExportFormat.JSONL -> appDb.exportJsonl(file)
            ExportFormat.CSV -> appDb.exportCsv(file)
        }
        return ExportResult(path = file.absolutePath, bytes = bytes)
    }

    /** 내보내기 대상 경로. 실제 파일은 export 호출 시 만들어진다. */
    fun exportFile(format: ExportFormat): File {
        val dir = File(appContext.getExternalFilesDir(null) ?: appContext.filesDir, "export")
        return File(dir, fileName(format))
    }

    fun close() {
        appDb.close()
    }

    companion object {
        const val DEFAULT_QUERY_LIMIT = 200

        private fun fileName(format: ExportFormat): String = when (format) {
            ExportFormat.JSONL -> "request_log.jsonl"
            ExportFormat.CSV -> "request_log.csv"
        }
    }
}
