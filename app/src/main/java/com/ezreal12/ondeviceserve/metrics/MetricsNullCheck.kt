package com.ezreal12.ondeviceserve.metrics

/**
 * 오프디바이스 검사: null 지표가 저장 계층에서 NULL 로 보존되는지 확인한다.
 *
 * 기기 없이 실행한다(Android 클래스 미사용). 출력은 두 구역이다.
 * - `### VALUES`: [MetricRowCodec.insertValues] 가 만든 값(200/401/404 3건).
 * - `### SCRIPT`: 실제 SQLite 에 넣을 DDL + INSERT + SELECT.
 *
 * 실행 예:
 * `java -cp <app/build/tmp/kotlin-classes/debug>;<kotlin-stdlib.jar> com.ezreal12.ondeviceserve.metrics.MetricsNullCheck`
 */
object MetricsNullCheck {

    private const val BASE_STARTED_AT = 1_795_000_000_000L

    private fun record(requestId: String, status: Int, ttftMs: Long?, decodeTokPerSec: Double?): RequestRecord =
        RequestRecord(
            id = requestId,
            startedAt = BASE_STARTED_AT + status,
            clientIp = "127.0.0.1",
            userAgent = "null-metric-check",
            modelId = if (status == 404) "does-not-exist" else "test-model",
            backend = "CPU",
            paramsJson = "{}",
            promptText = "user: hi",
            responseText = if (status == 200) " Hi!" else null,
            promptTokens = if (status == 200) 0 else null,
            completionTokens = if (status == 200) 2 else null,
            ttftMs = ttftMs,
            prefillTokPerSec = null,
            decodeTokPerSec = decodeTokPerSec,
            status = status,
            errorType = when (status) {
                401 -> "invalid_api_key"
                404 -> "model_not_found"
                else -> null
            },
        )

    @JvmStatic
    fun main(args: Array<String>) {
        val rows = listOf(
            record("req-check-200", 200, 1234L, 2.5),
            record("req-check-401", 401, null, null),
            record("req-check-404", 404, null, null),
        ).map { MetricRowCodec.insertValues(it) }

        println("### VALUES")
        rows.forEachIndexed { index, values ->
            println(
                "row${index + 1} status=${values[AppDb.COL_STATUS]}" +
                    " ttft_ms=${values[AppDb.COL_TTFT_MS]}" +
                    " prefill_tok_per_s=${values[AppDb.COL_PREFILL_TOK_PER_S]}" +
                    " decode_tok_per_s=${values[AppDb.COL_DECODE_TOK_PER_S]}",
            )
        }

        println("### SCRIPT")
        println(MetricRowCodec.CREATE_TABLE_SQL.trim() + ";")
        rows.forEach { println(MetricRowCodec.insertSql(it)) }
        println(
            "SELECT ${AppDb.COL_ID}, ${AppDb.COL_STATUS}, ${AppDb.COL_TTFT_MS}, " +
                "${AppDb.COL_PREFILL_TOK_PER_S}, ${AppDb.COL_DECODE_TOK_PER_S} " +
                "FROM ${AppDb.TABLE_REQUEST_LOG} ORDER BY ${AppDb.COL_ID};",
        )
    }
}
