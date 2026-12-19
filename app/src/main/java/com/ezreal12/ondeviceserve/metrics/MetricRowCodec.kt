package com.ezreal12.ondeviceserve.metrics

/**
 * M5: `request_log` 스키마와 INSERT 매핑.
 *
 * Android 타입(`ContentValues`/`Cursor`)을 쓰지 않는 순수 Kotlin 이다. 그래서 기기 없이 JVM 에서
 * 그대로 실행해 "null 지표가 실제 SQL 에서 NULL 이 되는가" 를 확인할 수 있다([MetricsNullCheck]).
 *
 * - [AppDb] 의 `CREATE_REQUEST_LOG` 는 이 파일의 [CREATE_TABLE_SQL] 을 그대로 쓴다(스키마 단일 소스).
 * - [AppDb.insert] 는 [insertValues] 가 만든 맵을 그대로 `ContentValues` 로 옮긴다(매핑 단일 소스).
 *
 * 지표 3종(`ttft_ms`, `prefill_tok_per_s`, `decode_tok_per_s`)은 **nullable** 이다. 엔진을 호출하지 않은
 * 실패 요청(401/404)은 측정값이 없고, 그 없음을 0 이나 이전 요청 값으로 바꾸지 않고 NULL 로 보존한다.
 */
internal object MetricRowCodec {

    /**
     * `request_log` DDL. 컬럼 지표 3종에 NOT NULL 을 붙이지 않는다.
     * (붙이면 401/404 처럼 측정값이 없는 행을 저장할 수 없다.)
     */
    val CREATE_TABLE_SQL: String = """
            CREATE TABLE IF NOT EXISTS ${AppDb.TABLE_REQUEST_LOG} (
                ${AppDb.COL_ID} INTEGER PRIMARY KEY AUTOINCREMENT,
                ${AppDb.COL_STARTED_AT} INTEGER NOT NULL,
                ${AppDb.COL_FIRST_TOKEN_AT} INTEGER,
                ${AppDb.COL_ENDED_AT} INTEGER,
                ${AppDb.COL_CLIENT_IP} TEXT NOT NULL,
                ${AppDb.COL_USER_AGENT} TEXT,
                ${AppDb.COL_MODEL_ID} TEXT NOT NULL,
                ${AppDb.COL_BACKEND} TEXT NOT NULL,
                ${AppDb.COL_PARAMS_JSON} TEXT NOT NULL,
                ${AppDb.COL_PROMPT_TEXT} TEXT NOT NULL,
                ${AppDb.COL_RESPONSE_TEXT} TEXT,
                ${AppDb.COL_PROMPT_TOKENS} INTEGER,
                ${AppDb.COL_COMPLETION_TOKENS} INTEGER,
                ${AppDb.COL_TTFT_MS} INTEGER,
                ${AppDb.COL_PREFILL_TOK_PER_S} REAL,
                ${AppDb.COL_DECODE_TOK_PER_S} REAL,
                ${AppDb.COL_STATUS} INTEGER NOT NULL,
                ${AppDb.COL_ERROR_TYPE} TEXT,
                ${AppDb.COL_EXP_RUN_ID} TEXT,
                ${AppDb.COL_REQUEST_ID} TEXT NOT NULL
            )
        """

    /** 1행 INSERT 에 쓸 값. 순서는 `request_log` 컬럼 순서(id 제외)와 같다. */
    fun insertValues(rec: RequestRecord): LinkedHashMap<String, Any?> {
        val values = LinkedHashMap<String, Any?>(COLUMN_COUNT)
        values[AppDb.COL_REQUEST_ID] = rec.id
        values[AppDb.COL_STARTED_AT] = rec.startedAt
        values[AppDb.COL_FIRST_TOKEN_AT] = rec.firstTokenAt
        values[AppDb.COL_ENDED_AT] = rec.endedAt
        values[AppDb.COL_CLIENT_IP] = rec.clientIp
        values[AppDb.COL_USER_AGENT] = rec.userAgent
        values[AppDb.COL_MODEL_ID] = rec.modelId
        values[AppDb.COL_BACKEND] = rec.backend
        values[AppDb.COL_PARAMS_JSON] = rec.paramsJson
        values[AppDb.COL_PROMPT_TEXT] = rec.promptText
        values[AppDb.COL_RESPONSE_TEXT] = rec.responseText
        values[AppDb.COL_PROMPT_TOKENS] = rec.promptTokens
        values[AppDb.COL_COMPLETION_TOKENS] = rec.completionTokens
        values[AppDb.COL_TTFT_MS] = rec.ttftMs
        values[AppDb.COL_PREFILL_TOK_PER_S] = rec.prefillTokPerSec
        values[AppDb.COL_DECODE_TOK_PER_S] = rec.decodeTokPerSec
        values[AppDb.COL_STATUS] = rec.status
        values[AppDb.COL_ERROR_TYPE] = rec.errorType
        values[AppDb.COL_EXP_RUN_ID] = rec.expRunId
        return values
    }

    /**
     * SQL 리터럴. `null` 은 `NULL` 로 쓴다. 값이 없다는 사실을 빈 문자열이나 0 으로 바꾸지 않는다.
     * (REAL 의 NaN/Infinity 도 SQLite 에서 NULL 로 저장되는 값이라 `NULL` 로 맞춘다.)
     */
    fun sqlLiteral(value: Any?): String = when (value) {
        null -> "NULL"
        is Long -> value.toString()
        is Int -> value.toString()
        is Double -> if (value.isNaN() || value.isInfinite()) "NULL" else value.toString()
        is String -> "'" + value.replace("'", "''") + "'"
        else -> throw IllegalArgumentException("unsupported SQL literal type: ${value::class.java.name}")
    }

    /** 1행 INSERT 문. 컬럼 순서는 [insertValues] 그대로. */
    fun insertSql(values: Map<String, Any?>): String =
        "INSERT INTO ${AppDb.TABLE_REQUEST_LOG} (" +
            values.keys.joinToString(", ") +
            ") VALUES (" +
            values.values.joinToString(", ") { sqlLiteral(it) } +
            ");"

    /** INSERT 컬럼 수(id 제외 19개). 맵 초기 용량. */
    private const val COLUMN_COUNT = 20
}
