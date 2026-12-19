package com.ezreal12.ondeviceserve.metrics

import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import java.io.File
import org.json.JSONObject

/**
 * M5 후속: `request_log` 상한 로테이션. 설계: docs/11-llm-serving-app/00-DESIGN.md §6-6.
 *
 * 규칙:
 * - 상한은 `files/config.json` 의 `storage.maxLogBytes`(바이트). 기본 200MB. 값이 없거나 0 이하이면 무제한.
 * - INSERT 후 `request_log` 의 총 바이트가 상한을 넘으면 **오래된 행(id 오름차순)부터** 지운다.
 *   삭제는 한 INSERT 당 1회, 삭제된 구간 전체를 `log_rotation` 1행으로 남긴다.
 * - 삭제된 행은 `request_log` 에 남기지 않는다(원문 로그에 구멍을 메우는 합성 행을 만들지 않는다).
 *
 * 총 바이트 계산식([ROW_BYTES_SQL])은 실제 저장된 값에서만 나온다.
 * TEXT 컬럼은 UTF-8 octet 길이(`LENGTH(CAST(x AS BLOB))`), 숫자 컬럼은 컬럼당 8바이트,
 * 행 오버헤드 16바이트로 센다. 추정 상수는 행 수에만 비례하므로 삭제 순서(오래된 행 우선)에
 * 영향을 주지 않는다.
 */
internal object LogRotation {

    const val TABLE = "log_rotation"
    const val COL_ID = "id"
    const val COL_DELETED_COUNT = "deleted_count"
    const val COL_DELETED_BYTES = "deleted_bytes"
    const val COL_AT = "at"
    const val COL_OLDEST_KEPT_AT = "oldest_kept_at"

    /** `storage.maxLogBytes` 가 없을 때의 기본 상한(200MB). 설계 §6-6. */
    const val DEFAULT_MAX_LOG_BYTES = 200L * 1024 * 1024

    val CREATE_TABLE_SQL: String = """
            CREATE TABLE IF NOT EXISTS $TABLE (
                $COL_ID INTEGER PRIMARY KEY AUTOINCREMENT,
                $COL_DELETED_COUNT INTEGER NOT NULL,
                $COL_DELETED_BYTES INTEGER NOT NULL,
                $COL_AT INTEGER NOT NULL,
                $COL_OLDEST_KEPT_AT INTEGER
            )
        """

    private val TEXT_COLUMNS = listOf(
        AppDb.COL_REQUEST_ID,
        AppDb.COL_CLIENT_IP,
        AppDb.COL_USER_AGENT,
        AppDb.COL_MODEL_ID,
        AppDb.COL_BACKEND,
        AppDb.COL_PARAMS_JSON,
        AppDb.COL_PROMPT_TEXT,
        AppDb.COL_RESPONSE_TEXT,
        AppDb.COL_ERROR_TYPE,
        AppDb.COL_EXP_RUN_ID,
    )

    /** id + 숫자 컬럼 9개. 각 8바이트로 센다. */
    private const val NUMERIC_COLUMNS = 10

    /** 행당 고정 오버헤드(가정 상수). */
    private const val ROW_OVERHEAD_BYTES = 16

    /** 1행이 차지하는 것으로 계산하는 바이트. 총합·삭제분 모두 이 식을 쓴다. */
    val ROW_BYTES_SQL: String =
        TEXT_COLUMNS.joinToString(separator = " + ", prefix = "(", postfix = ")") {
            "COALESCE(LENGTH(CAST($it AS BLOB)), 0)"
        } + " + ${NUMERIC_COLUMNS * 8 + ROW_OVERHEAD_BYTES}"

    /**
     * `config.json` 의 `storage.maxLogBytes`. 파일이 없거나 파싱할 수 없으면 [DEFAULT_MAX_LOG_BYTES].
     * 명시적으로 0 이하를 적으면 무제한(로테이션 없음)이다.
     */
    fun maxLogBytes(configFile: File): Long {
        if (!configFile.isFile) return DEFAULT_MAX_LOG_BYTES
        return try {
            val root = JSONObject(configFile.readText(Charsets.UTF_8))
            val storage = root.optJSONObject("storage") ?: return DEFAULT_MAX_LOG_BYTES
            val raw = storage.optLong("maxLogBytes", DEFAULT_MAX_LOG_BYTES)
            raw
        } catch (t: Throwable) {
            DEFAULT_MAX_LOG_BYTES
        }
    }

    /**
     * 상한을 넘은 만큼 오래된 행을 지우고 `log_rotation` 1행을 남긴다.
     * 지운 행이 없으면 null. 호출자가 트랜잭션을 소유한다.
     */
    fun apply(db: SQLiteDatabase, limitBytes: Long): Result? {
        if (limitBytes <= 0) return null
        val countBefore = count(db)
        var remainingBytes = totalBytes(db)
        if (remainingBytes <= limitBytes) return null

        var deletedCount = 0
        var deletedBytes = 0L
        var lastDeletedId = Long.MIN_VALUE
        db.rawQuery(
            "SELECT $COL_ID, ($ROW_BYTES_SQL) FROM ${AppDb.TABLE_REQUEST_LOG} ORDER BY $COL_ID ASC",
            null,
        ).use { cursor ->
            while (cursor.moveToNext() && remainingBytes > limitBytes) {
                lastDeletedId = cursor.getLong(0)
                val rowBytes = cursor.getLong(1)
                deletedCount += 1
                deletedBytes += rowBytes
                remainingBytes -= rowBytes
            }
        }
        if (deletedCount == 0) return null

        db.delete(AppDb.TABLE_REQUEST_LOG, "$COL_ID <= ?", arrayOf(lastDeletedId.toString()))

        val oldestKeptAt = oldestStartedAt(db)
        db.execSQL(
            "INSERT INTO $TABLE ($COL_DELETED_COUNT, $COL_DELETED_BYTES, $COL_AT, $COL_OLDEST_KEPT_AT)" +
                " VALUES (?, ?, ?, ?)",
            arrayOf<Any?>(deletedCount, deletedBytes, System.currentTimeMillis(), oldestKeptAt),
        )
        return Result(
            deletedCount = deletedCount,
            deletedBytes = deletedBytes,
            countBefore = countBefore,
            countAfter = count(db),
            oldestKeptAt = oldestKeptAt,
        )
    }

    private fun totalBytes(db: SQLiteDatabase): Long =
        db.rawQuery("SELECT COALESCE(SUM($ROW_BYTES_SQL), 0) FROM ${AppDb.TABLE_REQUEST_LOG}", null)
            .use { cursor -> if (cursor.moveToFirst()) cursor.getLong(0) else 0L }

    private fun count(db: SQLiteDatabase): Int =
        db.rawQuery("SELECT COUNT(*) FROM ${AppDb.TABLE_REQUEST_LOG}", null).use { cursor ->
            if (cursor.moveToFirst()) cursor.getInt(0) else 0
        }

    private fun oldestStartedAt(db: SQLiteDatabase): Long? =
        db.rawQuery("SELECT MIN(${AppDb.COL_STARTED_AT}) FROM ${AppDb.TABLE_REQUEST_LOG}", null)
            .use { cursor: Cursor ->
                if (cursor.moveToFirst() && !cursor.isNull(0)) cursor.getLong(0) else null
            }

    /** 한 번의 삭제 결과. 로그·검증에 그대로 쓴다. */
    data class Result(
        val deletedCount: Int,
        val deletedBytes: Long,
        val countBefore: Int,
        val countAfter: Int,
        val oldestKeptAt: Long?,
    )
}
