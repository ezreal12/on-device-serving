package com.ezreal12.ondeviceserve.service

import android.content.Context
import com.ezreal12.ondeviceserve.metrics.AppDb
import com.ezreal12.ondeviceserve.metrics.ExportFormat
import com.ezreal12.ondeviceserve.metrics.ExportResult
import com.ezreal12.ondeviceserve.metrics.MetricFilter
import com.ezreal12.ondeviceserve.metrics.MetricsSink
import com.ezreal12.ondeviceserve.metrics.RequestRecord
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * [MetricsSink] 의 서비스용 구현.
 *
 * `AppDb` 에 1행을 INSERT 한 직후 `files/export/request_log.jsonl` 을 **전체 재생성**한다.
 * 기존 `SqliteMetricsSink.export` 는 append 라서 폴링할 때마다 줄이 중복되므로, 여기서는 파일을
 * 지우고 다시 써서 항상 DB 의 현재 내용과 같은 스냅샷을 남긴다. 경로를 내부 저장소(`filesDir`)로
 * 고정한 이유는 검증 명령이 `adb shell run-as ... cat files/export/request_log.jsonl` 이기 때문이다.
 *
 * 저장 자체는 원문 그대로다(D-16). 실패 요청도 status/error_type 과 함께 남는다.
 */
class ExportingMetricsSink(context: Context) : MetricsSink {

    private val appContext: Context = context.applicationContext
    private val appDb: AppDb = AppDb(appContext)
    private val exportDir: File = File(appContext.filesDir, "export")
    private val exportFile: File = File(exportDir, "request_log.jsonl")
    private val csvFile: File = File(exportDir, "request_log.csv")

    override suspend fun record(rec: RequestRecord) = withContext(Dispatchers.IO) {
        appDb.insert(rec)
        refreshJsonl()
    }

    override suspend fun query(filter: MetricFilter): List<RequestRecord> = withContext(Dispatchers.IO) {
        appDb.queryRecent(DEFAULT_QUERY_LIMIT, filter)
    }

    override suspend fun export(format: ExportFormat): ExportResult = withContext(Dispatchers.IO) {
        when (format) {
            ExportFormat.JSONL -> {
                refreshJsonl()
                ExportResult(exportFile.absolutePath, exportFile.length())
            }

            ExportFormat.CSV -> {
                exportDir.mkdirs()
                csvFile.delete()
                appDb.exportCsv(csvFile)
                ExportResult(csvFile.absolutePath, csvFile.length())
            }
        }
    }

    /** 앱 종료 시 DB 커넥션을 닫는다. */
    fun close() {
        appDb.close()
    }

    private fun refreshJsonl() {
        exportDir.mkdirs()
        exportFile.delete()
        appDb.exportJsonl(exportFile)
    }

    private companion object {
        const val DEFAULT_QUERY_LIMIT = 200
    }
}
