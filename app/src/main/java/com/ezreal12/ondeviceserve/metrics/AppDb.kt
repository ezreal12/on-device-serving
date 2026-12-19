package com.ezreal12.ondeviceserve.metrics

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.io.IOException

/**
 * M5: SQLite(`state/app.db`) 의 `request_log` 테이블.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §6-1, §6-6 (D-16).
 *
 * - DB 파일: `filesDir/state/app.db` (앱 내부 저장소. 원문 프롬프트/응답을 담으므로 외부 저장소에 두지 않는다).
 * - 원문을 그대로 저장한다(D-16). 잘라내기·요약·마스킹 없음.
 * - 실패한 요청도 `status`(400/401/404/503 등)와 `error_type` 을 함께 남긴다. 예외를 삼켜 성공으로
 *   바꾸지 않는다.
 * - v2: INSERT 후 상한(`config.json` `storage.maxLogBytes`, 기본 200MB)을 넘으면 오래된 행부터
 *   지우고 [LogRotation.TABLE] 에 1행을 남긴다(§6-6). 상한·삭제 규칙은 [LogRotation].
 *
 * 컬럼 매핑 주의:
 * `MetricsSink.RequestRecord.id` 는 String(요청 식별자)인데 §6-1 의 `id` 는 INTEGER PK AUTOINCREMENT 다.
 * 두 계약을 모두 보존하기 위해 DB 의 `id` 는 자동 증가 행 번호로 두고, 계약의 문자열 id 는
 * `request_id` 컬럼에 저장한다. 조회 시 `request_id` 가 비어 있는 행(직접 INSERT 등)은 행 번호를
 * 문자열로 돌려준다.
 */
class AppDb(context: Context) : SQLiteOpenHelper(
    context.applicationContext,
    dbFile(context.applicationContext).absolutePath,
    null,
    DB_VERSION,
) {

    private val configFile: File = configFile(context.applicationContext)

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(CREATE_REQUEST_LOG)
        db.execSQL(CREATE_STARTED_AT_INDEX)
        db.execSQL(LogRotation.CREATE_TABLE_SQL)
        db.execSQL(CREATE_EXPERIMENT)
        db.execSQL(CREATE_EXPERIMENT_RUN)
        db.execSQL(CREATE_OUTAGE_WINDOW)
        db.execSQL(CREATE_LOAD_EVENT)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // v1 이 최초 스키마다. 이후 버전은 여기서 ALTER TABLE/새 테이블로만 추가한다(기존 행 보존).
        if (oldVersion < 1) {
            onCreate(db)
            return
        }
        if (oldVersion < 2) {
            // §6-6 로테이션 기록. 기존 `request_log` 행은 건드리지 않는다.
            db.execSQL(LogRotation.CREATE_TABLE_SQL)
        }
        if (oldVersion < 3) {
            // 실험 기록(experiment / experiment_run). 기존 행은 건드리지 않는다.
            db.execSQL(CREATE_EXPERIMENT)
            db.execSQL(CREATE_EXPERIMENT_RUN)
        }
        if (oldVersion < 4) {
            // R-e: 서버 중단 구간(outage_window) 과 로드/서버 수명 이벤트(load_event).
            // v3 까지는 중단 구간과 load_event 가 DB 에 없었다(파일·logcat 만).
            db.execSQL(CREATE_OUTAGE_WINDOW)
            db.execSQL(CREATE_LOAD_EVENT)
        }
    }

    /**
     * 1행 INSERT. 호출 스레드에서 즉시 커밋된 뒤 반환한다(버퍼링·지연 없음).
     * INSERT 직후 상한 초과분을 지운다(§6-6). 로테이션 실패는 저장된 행을 되돌리지 않고
     * logcat 에 원문을 남긴다.
     */
    fun insert(rec: RequestRecord): Long {
        val values = ContentValues()
        for ((column, value) in MetricRowCodec.insertValues(rec)) {
            when (value) {
                // 값이 없는 지표는 NULL 로 넣는다. 0 이나 직전 요청 값으로 채우지 않는다.
                null -> values.putNull(column)
                is Long -> values.put(column, value)
                is Int -> values.put(column, value)
                is Double -> values.put(column, value)
                is String -> values.put(column, value)
                else -> throw IllegalArgumentException("unsupported column value: $column=$value")
            }
        }
        val rowId = writableDatabase.insertOrThrow(TABLE_REQUEST_LOG, null, values)
        rotateAfterInsert()
        return rowId
    }

    private fun rotateAfterInsert() {
        val limit = LogRotation.maxLogBytes(configFile)
        if (limit <= 0) return
        try {
            val db = writableDatabase
            db.beginTransaction()
            try {
                val result = LogRotation.apply(db, limit)
                db.setTransactionSuccessful()
                if (result != null) {
                    Log.i(
                        TAG,
                        "log rotation: deleted=${result.deletedCount} bytes=${result.deletedBytes}" +
                            " before=${result.countBefore} after=${result.countAfter}" +
                            " oldestKeptAt=${result.oldestKeptAt} limit=$limit",
                    )
                }
            } finally {
                db.endTransaction()
            }
        } catch (t: Throwable) {
            // 로테이션 실패를 숨기지 않는다. 방금 INSERT 한 행은 그대로 둔다.
            Log.e(TAG, "log rotation failed: ${t::class.java.name}: ${t.message}", t)
        }
    }

    /** 최근 N건. `started_at DESC, id DESC` 순. */
    fun queryRecent(limit: Int, filter: MetricFilter = MetricFilter()): List<RequestRecord> {
        require(limit >= 0) { "limit must be >= 0: $limit" }
        if (limit == 0) return emptyList()
        val (selection, args) = buildSelection(filter)
        val rows = ArrayList<RequestRecord>(limit.coerceAtMost(256))
        readableDatabase.query(
            TABLE_REQUEST_LOG,
            null,
            selection,
            args,
            null,
            null,
            "$COL_STARTED_AT DESC, $COL_ID DESC",
            limit.toString(),
        ).use { cursor ->
            while (cursor.moveToNext()) {
                rows.add(readRow(cursor))
            }
        }
        return rows
    }

    /** 필터에 맞는 행 수. */
    fun count(filter: MetricFilter = MetricFilter()): Int {
        val (selection, args) = buildSelection(filter)
        val sql = if (selection == null) {
            "SELECT COUNT(*) FROM $TABLE_REQUEST_LOG"
        } else {
            "SELECT COUNT(*) FROM $TABLE_REQUEST_LOG WHERE $selection"
        }
        readableDatabase.rawQuery(sql, args).use { cursor ->
            return if (cursor.moveToFirst()) cursor.getInt(0) else 0
        }
    }

    /**
     * JSONL 1줄 1레코드로 `file` 에 **추가** 쓴다(기존 내용 유지).
     * 반환값은 이번 호출이 실제로 쓴 바이트 수다.
     */
    fun exportJsonl(file: File, filter: MetricFilter = MetricFilter()): Long {
        ensureParentDir(file)
        var written = 0L
        synchronized(EXPORT_LOCK) {
            FileOutputStream(file, true).use { out ->
                forEachRow(filter) { cursor ->
                    val line = buildString(256) {
                        append('{')
                        for ((index, column) in EXPORT_COLUMNS.withIndex()) {
                            if (index > 0) append(',')
                            append('"').append(column.name).append("\":")
                            append(cursor.jsonValue(column))
                        }
                        append('}')
                        append('\n')
                    }
                    val bytes = line.toByteArray(Charsets.UTF_8)
                    out.write(bytes)
                    written += bytes.size
                }
                out.flush()
            }
        }
        return written
    }

    /**
     * CSV 로 `file` 에 **추가** 쓴다. 파일이 비어 있으면 헤더 1줄을 먼저 쓴다.
     * 반환값은 이번 호출이 실제로 쓴 바이트 수다.
     */
    fun exportCsv(file: File, filter: MetricFilter = MetricFilter()): Long {
        ensureParentDir(file)
        var written = 0L
        synchronized(EXPORT_LOCK) {
            FileOutputStream(file, true).use { out ->
                if (file.length() == 0L) {
                    val header = EXPORT_COLUMNS.joinToString(",") { csvEscape(it.name) } + "\n"
                    val bytes = header.toByteArray(Charsets.UTF_8)
                    out.write(bytes)
                    written += bytes.size
                }
                forEachRow(filter) { cursor ->
                    val line = buildString(256) {
                        for ((index, column) in EXPORT_COLUMNS.withIndex()) {
                            if (index > 0) append(',')
                            append(cursor.csvValue(column))
                        }
                        append('\n')
                    }
                    val bytes = line.toByteArray(Charsets.UTF_8)
                    out.write(bytes)
                    written += bytes.size
                }
                out.flush()
            }
        }
        return written
    }

    private fun forEachRow(filter: MetricFilter, block: (Cursor) -> Unit) {
        val (selection, args) = buildSelection(filter)
        readableDatabase.query(
            TABLE_REQUEST_LOG,
            null,
            selection,
            args,
            null,
            null,
            "$COL_ID ASC",
        ).use { cursor ->
            while (cursor.moveToNext()) {
                block(cursor)
            }
        }
    }

    private fun readRow(cursor: Cursor): RequestRecord {
        val rowId = cursor.getLong(cursor.getColumnIndexOrThrow(COL_ID))
        return RequestRecord(
            id = cursor.getStringOrNull(COL_REQUEST_ID) ?: rowId.toString(),
            startedAt = cursor.getLong(cursor.getColumnIndexOrThrow(COL_STARTED_AT)),
            firstTokenAt = cursor.getLongOrNull(COL_FIRST_TOKEN_AT),
            endedAt = cursor.getLongOrNull(COL_ENDED_AT),
            clientIp = cursor.getStringOrNull(COL_CLIENT_IP).orEmpty(),
            userAgent = cursor.getStringOrNull(COL_USER_AGENT),
            modelId = cursor.getStringOrNull(COL_MODEL_ID).orEmpty(),
            backend = cursor.getStringOrNull(COL_BACKEND).orEmpty(),
            paramsJson = cursor.getStringOrNull(COL_PARAMS_JSON).orEmpty(),
            promptText = cursor.getStringOrNull(COL_PROMPT_TEXT).orEmpty(),
            responseText = cursor.getStringOrNull(COL_RESPONSE_TEXT),
            promptTokens = cursor.getIntOrNull(COL_PROMPT_TOKENS),
            completionTokens = cursor.getIntOrNull(COL_COMPLETION_TOKENS),
            ttftMs = cursor.getLongOrNull(COL_TTFT_MS),
            prefillTokPerSec = cursor.getDoubleOrNull(COL_PREFILL_TOK_PER_S),
            decodeTokPerSec = cursor.getDoubleOrNull(COL_DECODE_TOK_PER_S),
            status = cursor.getInt(cursor.getColumnIndexOrThrow(COL_STATUS)),
            errorType = cursor.getStringOrNull(COL_ERROR_TYPE),
            expRunId = cursor.getStringOrNull(COL_EXP_RUN_ID),
        )
    }

    /** 필터를 WHERE 절과 인자로 바꾼다. 조건이 없으면 (null, null). */
    private fun buildSelection(filter: MetricFilter): Pair<String?, Array<String>?> {
        val clauses = ArrayList<String>(5)
        val args = ArrayList<String>(5)
        filter.modelId?.let {
            clauses.add("$COL_MODEL_ID = ?")
            args.add(it)
        }
        filter.backend?.let {
            clauses.add("$COL_BACKEND = ?")
            args.add(it)
        }
        filter.status?.let {
            clauses.add("$COL_STATUS = ?")
            args.add(it.toString())
        }
        filter.fromEpochMs?.let {
            clauses.add("$COL_STARTED_AT >= ?")
            args.add(it.toString())
        }
        filter.toEpochMs?.let {
            clauses.add("$COL_STARTED_AT <= ?")
            args.add(it.toString())
        }
        val selection = if (clauses.isEmpty()) null else clauses.joinToString(" AND ")
        val selectionArgs = if (args.isEmpty()) null else args.toTypedArray()
        return selection to selectionArgs
    }

    private fun ensureParentDir(file: File) {
        val parent = file.parentFile ?: return
        if (parent.isDirectory) return
        if (!parent.mkdirs() && !parent.isDirectory) {
            throw IOException("export directory is not creatable: ${parent.absolutePath}")
        }
    }

    // ------------------------------------------------------------ 실험 (M6)

    /** experiment 1행. variant 는 훅 id, note 는 자유 기술(예: prompt#1). */
    fun insertExperiment(id: String, axis: String, variant: String, note: String?, startedAt: Long): Long {
        val values = ContentValues()
        values.put(COL_EXP_ID, id)
        values.put(COL_EXP_AXIS, axis)
        values.put(COL_EXP_VARIANT, variant)
        if (note == null) values.putNull(COL_EXP_NOTE) else values.put(COL_EXP_NOTE, note)
        values.put(COL_EXP_STARTED_AT, startedAt)
        return writableDatabase.insertOrThrow(TABLE_EXPERIMENT, null, values)
    }

    /** experiment.ended_at 을 채운다. 실험이 끝난 시각을 남기기 위한 것이다. */
    fun endExperiment(id: String, endedAt: Long): Int {
        val values = ContentValues()
        values.put(COL_EXP_ENDED_AT, endedAt)
        return writableDatabase.update(
            TABLE_EXPERIMENT,
            values,
            "$COL_EXP_ID = ?",
            arrayOf(id),
        )
    }

    /** experiment_run 1행. request_log.request_id 와 experiment.id 를 잇는다. */
    fun linkExperimentRun(expId: String, requestId: String): Long {
        val values = ContentValues()
        values.put(COL_RUN_EXP_ID, expId)
        values.put(COL_RUN_REQUEST_ID, requestId)
        return writableDatabase.insertOrThrow(TABLE_EXPERIMENT_RUN, null, values)
    }

    // ------------------------------------------------------------ 서버 중단 구간 (R-e)

    /**
     * outage_window 1행. `started_at` 은 서비스가 응답하지 못하기 시작한 시각,
     * `ended_at` 은 실제 서빙이 시작된 시각이다. 진행 중이면 NULL.
     */
    fun insertOutageWindow(startedAt: Long, cause: String?, failedRequests: Int = 0): Long {
        val values = ContentValues()
        values.put(COL_OW_STARTED_AT, startedAt)
        values.putNull(COL_OW_ENDED_AT)
        if (cause == null) values.putNull(COL_OW_CAUSE) else values.put(COL_OW_CAUSE, cause)
        values.put(COL_OW_FAILED_REQUESTS, failedRequests)
        return writableDatabase.insertOrThrow(TABLE_OUTAGE_WINDOW, null, values)
    }

    /** outage_window.ended_at 을 채운다. 영향 받은 행 수를 돌려준다. */
    fun endOutageWindow(rowId: Long, endedAt: Long): Int {
        if (rowId < 0L) return 0
        val values = ContentValues()
        values.put(COL_OW_ENDED_AT, endedAt)
        return writableDatabase.update(
            TABLE_OUTAGE_WINDOW,
            values,
            "$COL_OW_ID = ?",
            arrayOf(rowId.toString()),
        )
    }

    /** load_event 1행. 기존 `files/load_event.log` 1줄과 같은 사건을 DB 에도 남긴다. */
    fun insertLoadEvent(
        at: Long,
        action: String?,
        modelId: String?,
        backend: String?,
        result: String?,
        reason: String?,
        bytes: Long? = null,
    ): Long {
        val values = ContentValues()
        values.put(COL_LE_AT, at)
        if (action == null) values.putNull(COL_LE_ACTION) else values.put(COL_LE_ACTION, action)
        if (modelId == null) values.putNull(COL_LE_MODEL_ID) else values.put(COL_LE_MODEL_ID, modelId)
        if (backend == null) values.putNull(COL_LE_BACKEND) else values.put(COL_LE_BACKEND, backend)
        if (result == null) values.putNull(COL_LE_RESULT) else values.put(COL_LE_RESULT, result)
        if (reason == null) values.putNull(COL_LE_REASON) else values.put(COL_LE_REASON, reason)
        if (bytes == null) values.putNull(COL_LE_BYTES) else values.put(COL_LE_BYTES, bytes)
        return writableDatabase.insertOrThrow(TABLE_LOAD_EVENT, null, values)
    }

    /** variant 별 평균 ttft/decode. experiment_run 조인으로 연결된 행만 집계한다. */
    fun variantAverages(): List<VariantAverage> {
        val rows = ArrayList<VariantAverage>()
        readableDatabase.rawQuery(SQL_VARIANT_AVERAGES, null).use { cursor ->
            while (cursor.moveToNext()) {
                rows.add(
                    VariantAverage(
                        variant = cursor.getString(0).orEmpty(),
                        runs = cursor.getInt(1),
                        avgTtftMs = if (cursor.isNull(2)) null else cursor.getDouble(2),
                        avgDecodeTokPerSec = if (cursor.isNull(3)) null else cursor.getDouble(3),
                        avgCompletionTokens = if (cursor.isNull(4)) null else cursor.getDouble(4),
                    ),
                )
            }
        }
        return rows
    }

    /** [variantAverages] 1행. */
    data class VariantAverage(
        val variant: String,
        val runs: Int,
        val avgTtftMs: Double?,
        val avgDecodeTokPerSec: Double?,
        val avgCompletionTokens: Double?,
    )
    internal enum class ColumnKind { INTEGER, REAL, TEXT }

    internal data class ExportColumn(val name: String, val kind: ColumnKind)

    companion object {
        private const val TAG = "AppDb"

        const val DB_VERSION = 4
        const val TABLE_REQUEST_LOG = "request_log"
        const val TABLE_EXPERIMENT = "experiment"
        const val TABLE_EXPERIMENT_RUN = "experiment_run"
        const val TABLE_OUTAGE_WINDOW = "outage_window"
        const val TABLE_LOAD_EVENT = "load_event"

        const val COL_EXP_ID = "id"
        const val COL_EXP_AXIS = "axis"
        const val COL_EXP_VARIANT = "variant"
        const val COL_EXP_NOTE = "note"
        const val COL_EXP_STARTED_AT = "started_at"
        const val COL_EXP_ENDED_AT = "ended_at"
        const val COL_RUN_EXP_ID = "exp_id"
        const val COL_RUN_REQUEST_ID = "request_id"

        const val COL_OW_ID = "id"
        const val COL_OW_STARTED_AT = "started_at"
        const val COL_OW_ENDED_AT = "ended_at"
        const val COL_OW_CAUSE = "cause"
        const val COL_OW_FAILED_REQUESTS = "failed_requests"

        const val COL_LE_ID = "id"
        const val COL_LE_AT = "at"
        const val COL_LE_ACTION = "action"
        const val COL_LE_MODEL_ID = "model_id"
        const val COL_LE_BACKEND = "backend"
        const val COL_LE_RESULT = "result"
        const val COL_LE_REASON = "reason"
        const val COL_LE_BYTES = "bytes"

        const val COL_ID = "id"
        const val COL_REQUEST_ID = "request_id"
        const val COL_STARTED_AT = "started_at"
        const val COL_FIRST_TOKEN_AT = "first_token_at"
        const val COL_ENDED_AT = "ended_at"
        const val COL_CLIENT_IP = "client_ip"
        const val COL_USER_AGENT = "user_agent"
        const val COL_MODEL_ID = "model_id"
        const val COL_BACKEND = "backend"
        const val COL_PARAMS_JSON = "params_json"
        const val COL_PROMPT_TEXT = "prompt_text"
        const val COL_RESPONSE_TEXT = "response_text"
        const val COL_PROMPT_TOKENS = "prompt_tokens"
        const val COL_COMPLETION_TOKENS = "completion_tokens"
        const val COL_TTFT_MS = "ttft_ms"
        const val COL_PREFILL_TOK_PER_S = "prefill_tok_per_s"
        const val COL_DECODE_TOK_PER_S = "decode_tok_per_s"
        const val COL_STATUS = "status"
        const val COL_ERROR_TYPE = "error_type"
        const val COL_EXP_RUN_ID = "exp_run_id"

        /** `state/app.db`. 부모 디렉터리는 SQLiteOpenHelper 가 만든다. */
        fun dbFile(context: Context): File = File(File(context.filesDir, "state"), "app.db")

        /** `files/config.json`. 상한(`storage.maxLogBytes`)만 읽는다(스키마 소유자는 설정 모듈). */
        fun configFile(context: Context): File = File(context.filesDir, "config.json")

        private val EXPORT_LOCK = Any()

        /** 내보내기 컬럼 순서 = §6-1 순서 + 계약의 문자열 id(`request_id`). */
        private val EXPORT_COLUMNS = listOf(
            ExportColumn(COL_ID, ColumnKind.INTEGER),
            ExportColumn(COL_STARTED_AT, ColumnKind.INTEGER),
            ExportColumn(COL_FIRST_TOKEN_AT, ColumnKind.INTEGER),
            ExportColumn(COL_ENDED_AT, ColumnKind.INTEGER),
            ExportColumn(COL_CLIENT_IP, ColumnKind.TEXT),
            ExportColumn(COL_USER_AGENT, ColumnKind.TEXT),
            ExportColumn(COL_MODEL_ID, ColumnKind.TEXT),
            ExportColumn(COL_BACKEND, ColumnKind.TEXT),
            ExportColumn(COL_PARAMS_JSON, ColumnKind.TEXT),
            ExportColumn(COL_PROMPT_TEXT, ColumnKind.TEXT),
            ExportColumn(COL_RESPONSE_TEXT, ColumnKind.TEXT),
            ExportColumn(COL_PROMPT_TOKENS, ColumnKind.INTEGER),
            ExportColumn(COL_COMPLETION_TOKENS, ColumnKind.INTEGER),
            ExportColumn(COL_TTFT_MS, ColumnKind.INTEGER),
            ExportColumn(COL_PREFILL_TOK_PER_S, ColumnKind.REAL),
            ExportColumn(COL_DECODE_TOK_PER_S, ColumnKind.REAL),
            ExportColumn(COL_STATUS, ColumnKind.INTEGER),
            ExportColumn(COL_ERROR_TYPE, ColumnKind.TEXT),
            ExportColumn(COL_EXP_RUN_ID, ColumnKind.TEXT),
            ExportColumn(COL_REQUEST_ID, ColumnKind.TEXT),
        )

        /** M6 실험 1건. id 는 PK, note 는 자유 기술. */
        private const val CREATE_EXPERIMENT =
            "CREATE TABLE IF NOT EXISTS $TABLE_EXPERIMENT (" +
                "$COL_EXP_ID TEXT PRIMARY KEY, " +
                "$COL_EXP_AXIS TEXT NOT NULL, " +
                "$COL_EXP_VARIANT TEXT NOT NULL, " +
                "$COL_EXP_NOTE TEXT, " +
                "$COL_EXP_STARTED_AT INTEGER NOT NULL, " +
                "$COL_EXP_ENDED_AT INTEGER)"

        /** 실험 1건 ↔ request_log 1행 연결. */
        private const val CREATE_EXPERIMENT_RUN =
            "CREATE TABLE IF NOT EXISTS $TABLE_EXPERIMENT_RUN (" +
                "$COL_RUN_EXP_ID TEXT NOT NULL, " +
                "$COL_RUN_REQUEST_ID TEXT NOT NULL, " +
                "PRIMARY KEY ($COL_RUN_EXP_ID, $COL_RUN_REQUEST_ID))"

        /** R-e: 서버가 응답하지 못한 구간. 진행 중이면 ended_at NULL. */
        private const val CREATE_OUTAGE_WINDOW =
            "CREATE TABLE IF NOT EXISTS $TABLE_OUTAGE_WINDOW (" +
                "$COL_OW_ID INTEGER PRIMARY KEY AUTOINCREMENT, " +
                "$COL_OW_STARTED_AT INTEGER NOT NULL, " +
                "$COL_OW_ENDED_AT INTEGER, " +
                "$COL_OW_CAUSE TEXT, " +
                "$COL_OW_FAILED_REQUESTS INTEGER NOT NULL DEFAULT 0)"

        /** R-e: 모델 로드/서버 시작·정지 사건. 기존 load_event.log 1줄 = 1행. */
        private const val CREATE_LOAD_EVENT =
            "CREATE TABLE IF NOT EXISTS $TABLE_LOAD_EVENT (" +
                "$COL_LE_ID INTEGER PRIMARY KEY AUTOINCREMENT, " +
                "$COL_LE_AT INTEGER NOT NULL, " +
                "$COL_LE_ACTION TEXT, " +
                "$COL_LE_MODEL_ID TEXT, " +
                "$COL_LE_BACKEND TEXT, " +
                "$COL_LE_RESULT TEXT, " +
                "$COL_LE_REASON TEXT, " +
                "$COL_LE_BYTES INTEGER)"

        private const val SQL_VARIANT_AVERAGES =
            "SELECT e.$COL_EXP_VARIANT, COUNT(*), AVG(r.$COL_TTFT_MS), " +
                "AVG(r.$COL_DECODE_TOK_PER_S), AVG(r.$COL_COMPLETION_TOKENS) " +
                "FROM $TABLE_REQUEST_LOG r " +
                "JOIN $TABLE_EXPERIMENT_RUN er ON er.$COL_RUN_REQUEST_ID = r.$COL_REQUEST_ID " +
                "JOIN $TABLE_EXPERIMENT e ON e.$COL_EXP_ID = er.$COL_RUN_EXP_ID " +
                "WHERE r.$COL_EXP_RUN_ID IS NOT NULL " +
                "GROUP BY e.$COL_EXP_VARIANT ORDER BY e.$COL_EXP_VARIANT"

        private val CREATE_REQUEST_LOG = MetricRowCodec.CREATE_TABLE_SQL

        private const val CREATE_STARTED_AT_INDEX =
            "CREATE INDEX IF NOT EXISTS idx_request_log_started_at ON $TABLE_REQUEST_LOG ($COL_STARTED_AT)"
    }
}

private fun Cursor.getLongOrNull(column: String): Long? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getLong(index)
}

private fun Cursor.getIntOrNull(column: String): Int? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getInt(index)
}

private fun Cursor.getDoubleOrNull(column: String): Double? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getDouble(index)
}

private fun Cursor.getStringOrNull(column: String): String? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getString(index)
}

private fun Cursor.jsonValue(column: AppDb.ExportColumn): String {
    val index = getColumnIndexOrThrow(column.name)
    if (isNull(index)) return "null"
    return when (column.kind) {
        AppDb.ColumnKind.INTEGER -> getLong(index).toString()
        AppDb.ColumnKind.REAL -> {
            val value = getDouble(index)
            if (value.isNaN() || value.isInfinite()) "null" else value.toString()
        }
        AppDb.ColumnKind.TEXT -> quoteJson(getString(index))
    }
}

private fun Cursor.csvValue(column: AppDb.ExportColumn): String {
    val index = getColumnIndexOrThrow(column.name)
    if (isNull(index)) return ""
    val raw = when (column.kind) {
        AppDb.ColumnKind.INTEGER -> getLong(index).toString()
        AppDb.ColumnKind.REAL -> {
            val value = getDouble(index)
            if (value.isNaN() || value.isInfinite()) "" else value.toString()
        }
        AppDb.ColumnKind.TEXT -> getString(index)
    }
    return csvEscape(raw)
}

private fun quoteJson(value: String): String = buildString(value.length + 2) {
    append('"')
    for (ch in value) {
        when (ch) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            '\b' -> append("\\b")
            '\u000C' -> append("\\f")
            else -> if (ch < ' ') append("\\u%04x".format(ch.code)) else append(ch)
        }
    }
    append('"')
}

private fun csvEscape(value: String): String {
    val needsQuotes = value.any { it == ',' || it == '"' || it == '\n' || it == '\r' }
    return if (needsQuotes) "\"" + value.replace("\"", "\"\"") + "\"" else value
}
