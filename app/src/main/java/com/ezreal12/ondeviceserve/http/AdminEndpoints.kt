package com.ezreal12.ondeviceserve.http

import android.util.Log
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.metrics.AppDb
import com.ezreal12.ondeviceserve.metrics.MetricFilter
import com.ezreal12.ondeviceserve.metrics.MetricsSink
import com.ezreal12.ondeviceserve.metrics.RequestRecord
import com.ezreal12.ondeviceserve.service.ServingRuntime
import java.util.Locale
import kotlinx.coroutines.runBlocking
import org.json.JSONObject

/**
 * 앱 전용(루프백 전용) 관리 응답 본문 생성기. 설계 §5-2.
 *
 * - `GET /admin/state`  : 설정(apiKey 마스킹)·모델·백엔드·서버 상태·중단 구간 수.
 * - `GET /metrics/summary`: 최근 구간 집계(요청 수, 평균 ttft, 평균 decode, 오류 수).
 *
 * 데이터는 고정 JSON 이 아니라 실제 런타임/DB 에서 읽는다.
 * - 모델·백엔드·로드 여부: [engine] 의 [LlmEngine.capabilities] 와 [activeModelId]/[engineLoaded].
 * - 서버 상태: [ServingRuntime] 의 공용 상태(같은 프로세스).
 * - 요청 집계: [metrics].query() → `state/app.db` 의 `request_log` 최근 행.
 * - 중단 구간: `state/app.db` 의 `outage_window` ([AdminDbBridge] 로 얻은 [AppDb] 핸들).
 *
 * 경로 노출 차단(루프백 아님 → 404 "no such endpoint")은 [ApiServer] 가 소유한다.
 */
internal class AdminEndpoints(
    private val engine: LlmEngine,
    private val metrics: MetricsSink,
    private val auth: ApiKeyAuth,
    private val activeModelId: () -> String?,
    private val engineLoaded: () -> Boolean,
    private val port: Int,
) {

    private val db: AppDb? by lazy { AdminDbBridge.resolve(metrics) }

    // ------------------------------------------------------------------ /admin/state

    fun state(): JSONObject {
        val now = System.currentTimeMillis()
        val startedAt = ServingRuntime.lastServingStartedAt
        val requestTotal = try {
            db?.count()
        } catch (t: Throwable) {
            Log.e(TAG, "count() failed in /admin/state: ${t::class.java.name}: ${t.message}", t)
            null
        }
        val server = JSONObject()
            .put("running", ServingRuntime.running)
            .put("port", port)
            .put("started_at", if (startedAt > 0L) startedAt else JSONObject.NULL)
            .put("uptime_ms", if (startedAt > 0L) now - startedAt else JSONObject.NULL)
            .put("last_error", ServingRuntime.lastError ?: JSONObject.NULL)
            .put("requests_total", requestTotal ?: JSONObject.NULL)

        val caps = try {
            engine.capabilities()
        } catch (t: Throwable) {
            Log.e(TAG, "capabilities() failed in /admin/state: ${t::class.java.name}: ${t.message}", t)
            null
        }
        val model = try {
            activeModelId()
        } catch (t: Throwable) {
            Log.e(TAG, "activeModelId() failed in /admin/state: ${t::class.java.name}: ${t.message}", t)
            null
        }
        val loaded = try {
            engineLoaded()
        } catch (t: Throwable) {
            Log.e(TAG, "engineLoaded() failed in /admin/state: ${t::class.java.name}: ${t.message}", t)
            false
        }
        val modelBody = JSONObject()
            .put("id", model ?: JSONObject.NULL)
            .put("loaded", loaded)
            .put("backend", backendName(caps?.backendKind?.name ?: ServingRuntime.selectedBackend.name))
            .put("selected_backend", backendName(ServingRuntime.selectedBackend.name))
            .put("context_length", caps?.contextLength ?: JSONObject.NULL)
            .put("quantization", caps?.quantization ?: JSONObject.NULL)

        return JSONObject()
            .put("generated_at", now)
            .put("server", server)
            .put("model", modelBody)
            .put("config", configSnapshot())
            .put("outages", outageStats())
    }

    /** `files/config.json` 스냅샷. `apiKey`·`hfApiKey` 원문은 절대 내보내지 않고 마스킹한다. */
    private fun configSnapshot(): JSONObject {
        val body = JSONObject()
        val file = try {
            auth.configSnapshotFile()
        } catch (t: Throwable) {
            Log.e(TAG, "config path unavailable: ${t::class.java.name}: ${t.message}", t)
            null
        }
        body.put("path", file?.absolutePath ?: JSONObject.NULL)
        body.put("exists", file?.isFile == true)
        val root = if (file != null && file.isFile) {
            try {
                JSONObject(file.readText(Charsets.UTF_8))
            } catch (t: Throwable) {
                Log.e(TAG, "config.json parse failed: ${t::class.java.name}: ${t.message}", t)
                null
            }
        } else {
            null
        }
        if (root != null) {
            val masked = JSONObject(root.toString())
            for (field in SECRET_FIELDS) {
                if (masked.has(field) && !masked.isNull(field)) {
                    masked.put(field, maskKey(root.optString(field, "")))
                }
            }
            body.put("values", masked)
        }
        val key = try {
            auth.currentKey()
        } catch (t: Throwable) {
            null
        }
        body.put("api_key_configured", key != null)
        body.put("api_key_length", key?.length ?: 0)
        return body
    }

    /** `outage_window` 집계. DB 핸들을 못 얻거나 조회가 실패하면 available=false + 사유를 남긴다. */
    private fun outageStats(): JSONObject {
        val handle = db
            ?: return JSONObject().put("available", false).put("reason", "app.db is not reachable")
        val sql = "SELECT COUNT(*), " +
            "SUM(CASE WHEN ${AppDb.COL_OW_ENDED_AT} IS NULL THEN 1 ELSE 0 END), " +
            "MAX(${AppDb.COL_OW_STARTED_AT}), MAX(${AppDb.COL_OW_ENDED_AT}) " +
            "FROM ${AppDb.TABLE_OUTAGE_WINDOW}"
        return try {
            handle.readableDatabase.rawQuery(sql, null).use { cursor ->
                if (!cursor.moveToFirst()) {
                    JSONObject().put("available", true).put("windows", 0)
                } else {
                    JSONObject()
                        .put("available", true)
                        .put("windows", cursor.getInt(0))
                        .put("open", if (cursor.isNull(1)) 0 else cursor.getInt(1))
                        .put(
                            "last_started_at",
                            if (cursor.isNull(2)) JSONObject.NULL else cursor.getLong(2),
                        )
                        .put(
                            "last_ended_at",
                            if (cursor.isNull(3)) JSONObject.NULL else cursor.getLong(3),
                        )
                }
            }
        } catch (t: Throwable) {
            Log.e(TAG, "outage_window query failed: ${t::class.java.name}: ${t.message}", t)
            JSONObject()
                .put("available", false)
                .put("reason", "${t::class.java.simpleName}: ${t.message}")
        }
    }

    // ------------------------------------------------------------------ /metrics/summary

    fun metricsSummary(): JSONObject {
        val now = System.currentTimeMillis()
        val rows: List<RequestRecord>? = try {
            runBlocking { metrics.query(MetricFilter()) }
        } catch (t: Throwable) {
            Log.e(TAG, "metrics.query failed in /metrics/summary: ${t::class.java.name}: ${t.message}", t)
            null
        }
        if (rows == null) {
            return JSONObject()
                .put("generated_at", now)
                .put("available", false)
                .put("reason", "metrics query failed")
        }

        val errors = rows.count { it.status >= 400 }
        val byStatus = JSONObject()
        rows.groupingBy { it.status }.eachCount().toSortedMap().forEach { (status, count) ->
            byStatus.put(status.toString(), count)
        }
        val windowFrom = rows.minOfOrNull { it.startedAt }
        val windowTo = rows.maxOfOrNull { it.endedAt ?: it.startedAt }

        return JSONObject()
            .put("generated_at", now)
            .put("available", true)
            .put(
                "window",
                JSONObject()
                    .put("samples", rows.size)
                    .put("from", windowFrom ?: JSONObject.NULL)
                    .put("to", windowTo ?: JSONObject.NULL),
            )
            .put(
                "requests",
                JSONObject()
                    .put("total", rows.size)
                    .put("ok", rows.size - errors)
                    .put("errors", errors)
                    .put("by_status", byStatus),
            )
            .put(
                "latency",
                JSONObject()
                    .put("avg_ttft_ms", average(rows.mapNotNull { it.ttftMs?.toDouble() }))
                    .put(
                        "avg_decode_tok_per_s",
                        average(rows.mapNotNull { it.decodeTokPerSec }),
                    )
                    .put(
                        "avg_prefill_tok_per_s",
                        average(rows.mapNotNull { it.prefillTokPerSec }),
                    ),
            )
            .put(
                "tokens",
                JSONObject()
                    .put("prompt", rows.sumOf { it.promptTokens ?: 0 })
                    .put("completion", rows.sumOf { it.completionTokens ?: 0 }),
            )
    }

    /** 평균. 표본이 없으면 null(0 으로 채우지 않는다). 소수 2자리. */
    private fun average(values: List<Double>): Any {
        if (values.isEmpty()) return JSONObject.NULL
        val mean = values.sum() / values.size
        return Math.round(mean * 100.0) / 100.0
    }

    private fun maskKey(key: String): String {
        if (key.isEmpty()) return ""
        if (key.length <= 8) return "*".repeat(key.length)
        return key.take(2) + "…" + key.takeLast(2)
    }

    private fun backendName(raw: String): String = raw.lowercase(Locale.ROOT)

    private companion object {
        const val TAG = "AdminEndpoints"

        /** `config.json` 에서 응답에 평문으로 내보내면 안 되는 키 이름들. */
        val SECRET_FIELDS = listOf("apiKey", "hfApiKey")
    }
}

/**
 * [MetricsSink] 구현에서 `AppDb` 핸들을 얻는 임시 브리지.
 *
 * 현재 [metrics] 는 `service.ExportingMetricsSink` 이고 `appDb` 를 private 으로 들고 있다.
 * `service` · `metrics` 패키지는 이 task 의 쓰기 범위 밖이라 접근자를 추가할 수 없으므로
 * 같은 프로세스의 필드를 리플렉션으로 1회만 읽는다(결과는 캐시).
 * 접근자(`MetricsSink.appDbOrNull()`)가 생기면 이 객체는 삭제한다.
 */
internal object AdminDbBridge {
    private const val TAG = "AdminDbBridge"
    private const val FIELD = "appDb"

    @Volatile
    private var resolved = false

    @Volatile
    private var cached: AppDb? = null

    fun resolve(sink: MetricsSink): AppDb? {
        if (resolved) return cached
        synchronized(this) {
            if (resolved) return cached
            resolved = true
            cached = try {
                val field = sink.javaClass.getDeclaredField(FIELD)
                field.isAccessible = true
                field.get(sink) as? AppDb
            } catch (t: Throwable) {
                Log.w(
                    TAG,
                    "cannot read $FIELD from ${sink.javaClass.name}: ${t::class.java.name}: ${t.message}",
                )
                null
            }
            return cached
        }
    }
}
