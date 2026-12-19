package com.ezreal12.ondeviceserve.telemetry

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import org.json.JSONObject

/**
 * F14: `resource_sample` 테이블 전용 SQLiteOpenHelper.
 *
 * - DB 파일: `filesDir/state/telemetry.db` (앱 내부 저장소, `state/app.db` 와 분리).
 * - 스키마: `resource_sample(id, sampled_at, battery_pct, current_ua, temp_c, thermal_status, rss_kb, proc_json)`.
 * - 접근 실패 항목은 NULL 로 넣는다. 0 이나 직전 값으로 채우지 않는다.
 * - 원문 JSON(`proc_json`)을 그대로 저장한다. 11항목의 성공/실패/폴백 근거가 그 안에 있다.
 */
class TelemetryStore(context: Context) : SQLiteOpenHelper(
    context.applicationContext,
    dbFile(context.applicationContext).absolutePath,
    null,
    DB_VERSION,
) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(CREATE_RESOURCE_SAMPLE)
        db.execSQL(CREATE_SAMPLED_AT_INDEX)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 1) onCreate(db)
        // v1 이 최초 스키마다. 이후 버전은 ALTER TABLE 로만 추가한다.
    }

    /** 스냅샷 1행 INSERT. 호출 스레드에서 즉시 커밋된 뒤 행 번호를 돌려준다. */
    fun insert(snapshot: ResourceSnapshot): Long {
        val values = ContentValues().apply {
            put(COL_SAMPLED_AT, snapshot.sampledAt)
            putOrNull(COL_BATTERY_PCT, snapshot.batteryPct)
            putOrNull(COL_CURRENT_UA, snapshot.currentUa)
            putOrNull(COL_TEMP_C, snapshot.tempC)
            putOrNull(COL_THERMAL_STATUS, snapshot.thermalStatus)
            putOrNull(COL_RSS_KB, snapshot.rssKb)
            putOrNull(COL_PROC_JSON, snapshot.procJson)
        }
        return writableDatabase.insertOrThrow(TABLE, null, values)
    }

    /** 최근 1행. 없으면 null. */
    fun latest(): ResourceSnapshot? = queryLatest()?.second

    /** 최근 1행의 (행 번호, 스냅샷). 없으면 null. */
    private fun queryLatest(): Pair<Long, ResourceSnapshot>? {
        readableDatabase.query(
            TABLE,
            null,
            null,
            null,
            null,
            null,
            "$COL_ID DESC",
            "1",
        ).use { cursor ->
            if (!cursor.moveToFirst()) return null
            val rowId = cursor.getLong(cursor.getColumnIndexOrThrow(COL_ID))
            return rowId to readRow(cursor)
        }
    }

    fun count(): Int {
        readableDatabase.rawQuery("SELECT COUNT(*) FROM $TABLE", null).use { cursor ->
            return if (cursor.moveToFirst()) cursor.getInt(0) else 0
        }
    }

    /**
     * 최근 1행의 `proc_json` 을 `file` 에 **덮어쓴다**(검증용 export).
     * `adb shell run-as com.ezreal12.ondeviceserve cat files/telemetry/last_snapshot.json` 로 읽는다.
     */
    fun exportLatestJson(file: File): Long {
        val (rowId, snapshot) = queryLatest()
            ?: throw IOException("no resource_sample row to export")
        val parent = file.parentFile
        if (parent != null && !parent.isDirectory && !parent.mkdirs() && !parent.isDirectory) {
            throw IOException("export directory is not creatable: ${parent.absolutePath}")
        }
        val parsedProc = snapshot.procJson?.let { text -> runCatching { JSONObject(text) }.getOrNull() }
        val root = JSONObject().apply {
            put("row", JSONObject().apply {
                put("id", rowId)
                put("sampled_at", snapshot.sampledAt)
                put("battery_pct", snapshot.batteryPct ?: JSONObject.NULL)
                put("current_ua", snapshot.currentUa ?: JSONObject.NULL)
                put("temp_c", snapshot.tempC ?: JSONObject.NULL)
                put("thermal_status", snapshot.thermalStatus ?: JSONObject.NULL)
                put("rss_kb", snapshot.rssKb ?: JSONObject.NULL)
                put("proc_json_length", snapshot.procJson?.length ?: 0)
            })
            put("proc", parsedProc ?: JSONObject.NULL)
            if (parsedProc == null) {
                put("proc_json_raw", snapshot.procJson ?: JSONObject.NULL)
            }
        }
        val bytes = root.toString().toByteArray(Charsets.UTF_8)
        FileOutputStream(file, false).use { out ->
            out.write(bytes)
            out.flush()
        }
        return bytes.size.toLong()
    }

    private fun readRow(cursor: Cursor): ResourceSnapshot = ResourceSnapshot(
        sampledAt = cursor.getLong(cursor.getColumnIndexOrThrow(COL_SAMPLED_AT)),
        batteryPct = cursor.getIntOrNull(COL_BATTERY_PCT),
        currentUa = cursor.getIntOrNull(COL_CURRENT_UA),
        tempC = cursor.getDoubleOrNull(COL_TEMP_C),
        thermalStatus = cursor.getStringOrNull(COL_THERMAL_STATUS),
        rssKb = cursor.getLongOrNull(COL_RSS_KB),
        procJson = cursor.getStringOrNull(COL_PROC_JSON),
    )

    companion object {
        private const val TAG = "LLM"

        const val DB_VERSION = 1
        const val TABLE = "resource_sample"

        const val COL_ID = "id"
        const val COL_SAMPLED_AT = "sampled_at"
        const val COL_BATTERY_PCT = "battery_pct"
        const val COL_CURRENT_UA = "current_ua"
        const val COL_TEMP_C = "temp_c"
        const val COL_THERMAL_STATUS = "thermal_status"
        const val COL_RSS_KB = "rss_kb"
        const val COL_PROC_JSON = "proc_json"

        /** `files/state/telemetry.db` */
        fun dbFile(context: Context): File =
            File(File(context.filesDir, "state"), "telemetry.db")

        /** `files/telemetry/last_snapshot.json` */
        fun exportFile(context: Context): File =
            File(File(context.filesDir, "telemetry"), "last_snapshot.json")

        private const val CREATE_RESOURCE_SAMPLE =
            "CREATE TABLE IF NOT EXISTS $TABLE (" +
                "$COL_ID INTEGER PRIMARY KEY AUTOINCREMENT, " +
                "$COL_SAMPLED_AT INTEGER NOT NULL, " +
                "$COL_BATTERY_PCT INTEGER, " +
                "$COL_CURRENT_UA INTEGER, " +
                "$COL_TEMP_C REAL, " +
                "$COL_THERMAL_STATUS TEXT, " +
                "$COL_RSS_KB INTEGER, " +
                "$COL_PROC_JSON TEXT)"

        private const val CREATE_SAMPLED_AT_INDEX =
            "CREATE INDEX IF NOT EXISTS idx_resource_sample_sampled_at ON $TABLE ($COL_SAMPLED_AT)"

        private fun ContentValues.putOrNull(column: String, value: Any?) {
            when (value) {
                null -> putNull(column)
                is Int -> put(column, value)
                is Long -> put(column, value)
                is Double -> put(column, value)
                is String -> put(column, value)
                else -> throw IllegalArgumentException("unsupported column value: $column=$value")
            }
        }
    }
}

private fun Cursor.getIntOrNull(column: String): Int? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getInt(index)
}

private fun Cursor.getLongOrNull(column: String): Long? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getLong(index)
}

private fun Cursor.getDoubleOrNull(column: String): Double? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getDouble(index)
}

private fun Cursor.getStringOrNull(column: String): String? {
    val index = getColumnIndexOrThrow(column)
    return if (isNull(index)) null else getString(index)
}
