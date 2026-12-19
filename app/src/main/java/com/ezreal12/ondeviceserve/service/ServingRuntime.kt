package com.ezreal12.ondeviceserve.service

import android.content.Context
import android.util.Log
import com.ezreal12.ondeviceserve.catalog.ModelStoreImpl
import com.ezreal12.ondeviceserve.engine.BackendKind
import com.ezreal12.ondeviceserve.engine.LlamaEngine
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.http.ApiServer
import com.ezreal12.ondeviceserve.metrics.AppDb
import com.ezreal12.ondeviceserve.metrics.MetricsSink
import java.io.File
import java.security.SecureRandom
import org.json.JSONObject

/**
 * Activity 와 Foreground Service 가 같은 프로세스에서 공유하는 런타임 상태.
 *
 * - 엔진 인스턴스는 하나만 만든다([engine]). Activity 가 모델을 로드하고, Service 가 같은 인스턴스로
 *   HTTP 서버를 띄운다. 두 곳에서 각자 엔진을 만들면 로드된 네이티브 핸들이 갈라진다.
 * - [activeModelId] 는 Activity 가 로드에 성공한 모델 id 를 기록한다. `/v1/chat/completions` 는 이 값을
 *   현재 활성 모델로 보고 요청의 `model` 과 비교한다.
 * - `files/config.json` 의 `apiKey` 는 최초 접근 시 생성해 파일에 저장한다. 키 회전은 파일을 직접
 *   수정하면 [com.ezreal12.ondeviceserve.http.ApiKeyAuth] 가 mtime/size 변화로 다시 읽는다.
 */
object ServingRuntime {

    const val PORT = 8080

    private const val CONFIG_FILE_NAME = "config.json"
    private const val KEY_BYTES = 24

    @Volatile
    private var engineInstance: LlmEngine? = null

    @Volatile
    var activeModelId: String? = null

    @Volatile
    var server: ApiServer? = null

    @Volatile
    var metrics: MetricsSink? = null

    @Volatile
    var running: Boolean = false

    /**
     * F6: 사용자가 고른 백엔드. 동시 선택은 없다(D-12).
     * 실제 로드 값은 엔진이 갖고, 이 값은 "요청한 선택"이다.
     *
     * S2: 기본값은 NPU(HEXAGON)다. 명시 선택이 없을 때 load 가 실패하면
     * [cpuFallbackUsed] 를 1회로 제한하며 CPU 로 재시도한다.
     */
    @Volatile
    var selectedBackend: BackendKind = BackendKind.HEXAGON

    /**
     * S2: 이 프로세스에서 백엔드를 명시 선택했는지(EXTRA_BACKEND 또는 UI 버튼).
     * true 면 기존 D-12/R-a 규칙대로 조용한 CPU 폴백을 하지 않는다.
     */
    @Volatile
    var backendExplicit: Boolean = false

    /** S2: CPU 폴백을 이미 1회 썼는지. 프로세스 수명 동안 1회만 허용한다. */
    @Volatile
    var cpuFallbackUsed: Boolean = false

    /** S2: 마지막 CPU 폴백 사유(없으면 null). 화면·로그에 그대로 쓴다. */
    @Volatile
    var backendFallbackReason: String? = null

    /**
     * S2-C2: 디버그 전용 강제 NPU 실패 주입 플래그.
     * MainActivity 가 디버그 빌드에서 `--ez forceNpuFail true` 를 읽었을 때만 true 가 된다.
     * true && !backendExplicit 이면 NPU 로드를 건너뛰고 CPU 폴백 경로를 1회 강제 통과한다.
     * 릴리스 빌드에서는 MainActivity 가 이 값을 세우지 않으므로 항상 false 다.
     */
    @Volatile
    var forceNpuFail: Boolean = false

    /** S2-C2 계측 기준점: 서버 시작 요청 시각(epoch ms). 0 이면 아직 시작 전. */
    @Volatile
    var c2ServerStartAt: Long = 0L

    /** S2-C2 계측: 폴백 로그(`FALLBACK:`)가 찍힌 시각(epoch ms). 0 이면 미발생. */
    @Volatile
    var c2FallbackLoggedAt: Long = 0L

    /** S2-C2 계측: 첫 HTTP 200 관측 시각(epoch ms). 0 이면 미관측. */
    @Volatile
    var c2First200At: Long = 0L

    /** 마지막 probe 결과. null 이면 아직 확인하지 않았다. */
    @Volatile
    var selectedBackendAvailable: Boolean? = null

    @Volatile
    var selectedBackendReason: String? = null

    @Volatile
    var lastError: String? = null

    @Volatile
    var lastStartAt: Long = 0L

    /** 프로세스 공용 엔진. 최초 호출 시 만든다. */
    fun engine(context: Context): LlmEngine {
        engineInstance?.let { return it }
        synchronized(this) {
            engineInstance?.let { return it }
            val appContext = context.applicationContext
            val modelsDir = ModelStoreImpl.modelsDir(appContext)
            val created = LlamaEngine(modelsDir, appContext)
            engineInstance = created
            return created
        }
    }

    fun engineOrNull(): LlmEngine? = engineInstance

    /** 엔진이 실제로 모델을 들고 있는지. LlamaEngine 은 미로드 시 contextLength 0 을 돌려준다. */
    fun isEngineLoaded(): Boolean {
        val engine = engineInstance ?: return false
        return try {
            engine.capabilities().contextLength > 0
        } catch (t: Throwable) {
            false
        }
    }

    fun configFile(context: Context): File = File(context.filesDir, CONFIG_FILE_NAME)

    /**
     * `files/config.json` 의 `apiKey` 를 돌려준다. 파일이 없거나 키가 비어 있으면 새 키를 만들어
     * 파일에 저장한 뒤 돌려준다. 기존 파일의 다른 최상위 필드는 보존한다.
     */
    fun ensureApiKey(context: Context): String {
        val file = configFile(context)
        val root = if (file.isFile) {
            try {
                JSONObject(file.readText(Charsets.UTF_8))
            } catch (t: Throwable) {
                JSONObject()
            }
        } else {
            JSONObject()
        }
        val existing = if (root.has("apiKey") && !root.isNull("apiKey")) {
            root.optString("apiKey", "").trim()
        } else {
            ""
        }
        if (existing.isNotEmpty()) {
            return existing
        }
        val generated = generateKey()
        root.put("apiKey", generated)
        file.parentFile?.mkdirs()
        file.writeText(root.toString(2), Charsets.UTF_8)
        return generated
    }

    private fun generateKey(): String {
        val bytes = ByteArray(KEY_BYTES)
        SecureRandom().nextBytes(bytes)
        val builder = StringBuilder(KEY_BYTES * 2)
        for (byte in bytes) {
            builder.append(String.format("%02x", byte.toInt() and 0xFF))
        }
        return builder.toString()
    }

    // ------------------------------------------------------------ S2-C2 계측

    /**
     * S2-C2 계측 상태를 새 서버 시작 기준으로 초기화한다.
     * forceNpuFail 이 꺼져 있으면 아무 것도 하지 않는다(기존 경로 보존).
     */
    fun resetFallbackInstrumentation(startedAt: Long) {
        if (!forceNpuFail) return
        c2ServerStartAt = startedAt
        c2FallbackLoggedAt = 0L
        c2First200At = 0L
    }

    /**
     * 폴백 로그 시각을 기록하고 `files/fallback.json` 을 갱신한다.
     * forceNpuFail 이 꺼져 있으면 무시한다(자연 폴백은 계측하지 않는다).
     */
    fun recordFallbackLogged(context: Context, at: Long = System.currentTimeMillis()) {
        if (!forceNpuFail) return
        c2FallbackLoggedAt = at
        writeFallbackJson(context)
    }

    /**
     * 첫 HTTP 200 시각을 기록하고 `files/fallback.json` 을 갱신한다.
     * forceNpuFail 이 꺼져 있으면 무시한다.
     */
    fun recordFirst200(context: Context, at: Long = System.currentTimeMillis()) {
        if (!forceNpuFail) return
        c2First200At = at
        writeFallbackJson(context)
    }

    /**
     * `t_fallback_log_s` 와 `t_first_200_s` 를 서버 시작 시각 기준 초 단위로 `files/fallback.json` 에 쓴다.
     * 값이 없으면 null 로 남긴다(null 을 PASS 로 쓰지 않는다).
     */
    private fun writeFallbackJson(context: Context) {
        try {
            val start = c2ServerStartAt
            val root = JSONObject()
            root.put("schema", "s2c2-force-npu-fail/1")
            root.put("force_npu_fail", forceNpuFail)
            root.put("server_start_at_epoch_ms", if (start > 0L) start else JSONObject.NULL)
            root.put(
                "t_fallback_log_s",
                if (start > 0L && c2FallbackLoggedAt > 0L) {
                    (c2FallbackLoggedAt - start) / 1000.0
                } else {
                    JSONObject.NULL
                },
            )
            root.put(
                "t_first_200_s",
                if (start > 0L && c2First200At > 0L) {
                    (c2First200At - start) / 1000.0
                } else {
                    JSONObject.NULL
                },
            )
            root.put("null_is_not_pass", true)
            root.put("written_at_epoch_ms", System.currentTimeMillis())
            val file = File(context.filesDir, FALLBACK_INSTRUMENTATION_FILE)
            file.writeText(root.toString(2), Charsets.UTF_8)
            Log.i(TAG, "fallback instrumentation written: ${file.absolutePath}")
        } catch (t: Throwable) {
            Log.e(TAG, "fallback instrumentation write failed: ${t::class.java.name}: ${t.message}", t)
        }
    }

    // ------------------------------------------------------------ 수명 이벤트 (R-e)

    private const val TAG = "ServingRuntime"

    /** outage_window / load_event 를 쓰는 DB. 최초 접근 시 연다. */
    @Volatile
    private var lifecycleDb: AppDb? = null

    /** 진행 중인 outage_window 행 id. 없으면 -1. */
    @Volatile
    private var outageRowId: Long = -1L

    /** 직전 서빙이 멈춘 시각. 0 이면 이 프로세스에서 정지 이력이 없다. */
    @Volatile
    private var lastStopAt: Long = 0L

    /** 직전에 실제로 서빙한 모델 id. 모델 교체 판별에 쓴다. */
    @Volatile
    private var lastServedModelId: String? = null

    /** 실제 서빙이 시작된 마지막 시각. 검증용으로 읽는다. */
    @Volatile
    var lastServingStartedAt: Long = 0L
        private set

    fun lifecycleDb(context: Context): AppDb {
        lifecycleDb?.let { return it }
        synchronized(this) {
            lifecycleDb?.let { return it }
            val created = AppDb(context.applicationContext)
            lifecycleDb = created
            return created
        }
    }

    fun closeLifecycleDb() {
        synchronized(this) {
            val db = lifecycleDb ?: return
            lifecycleDb = null
            try {
                db.close()
            } catch (t: Throwable) {
                Log.e(TAG, "lifecycle db close failed: ${t::class.java.name}: ${t.message}", t)
            }
        }
    }

    /**
     * 서버 시작 요청 시각에 outage_window 행을 연다.
     * - started_at: 직전 정지 시각(있으면) 또는 요청 시각.
     * - cause: 직전 서빙 모델과 이번 모델이 다르면 `model_swap`, 아니면 `server_start`.
     * - ended_at 은 [markServingStarted] 가 실제 서빙 시작 시각으로 채운다.
     */
    fun beginOutage(context: Context, requestedAt: Long, modelId: String?, backend: String): Long {
        if (running) return -1L
        val db = lifecycleDb(context)
        val startedAt = if (lastStopAt in 1L..requestedAt) lastStopAt else requestedAt
        val cause = if (lastServedModelId != null && lastServedModelId != modelId) "model_swap" else "server_start"
        val rowId = try {
            db.insertOutageWindow(startedAt, cause, 0)
        } catch (t: Throwable) {
            Log.e(TAG, "outage_window insert failed: ${t::class.java.name}: ${t.message}", t)
            -1L
        }
        outageRowId = rowId
        recordLoadEvent(context, requestedAt, "start_requested", modelId, backend, "pending", cause)
        return rowId
    }

    /** 실제 서빙이 시작됐다. outage_window.ended_at 을 지금 시각으로 닫고 load_event(ok) 를 남긴다. */
    fun markServingStarted(context: Context, modelId: String?, backend: String, startedAt: Long = System.currentTimeMillis()) {
        val db = lifecycleDb(context)
        if (outageRowId >= 0L) {
            try {
                db.endOutageWindow(outageRowId, startedAt)
            } catch (t: Throwable) {
                Log.e(TAG, "outage_window update failed: ${t::class.java.name}: ${t.message}", t)
            }
        }
        outageRowId = -1L
        lastServingStartedAt = startedAt
        lastServedModelId = modelId
        recordLoadEvent(context, startedAt, "server_start", modelId, backend, "ok", null)
    }

    /** 서버 시작이 실패했다. outage 는 닫지 않고(계속 중단 상태) load_event(fail) 만 남긴다. */
    fun markServingFailed(context: Context, modelId: String?, backend: String, reason: String) {
        recordLoadEvent(context, System.currentTimeMillis(), "server_start", modelId, backend, "fail", reason)
    }

    /** 서버가 멈췄다. load_event(stop) 를 남기고 다음 outage 의 시작점을 기록한다. */
    fun markServingStopped(context: Context, modelId: String?, backend: String, stoppedAt: Long = System.currentTimeMillis()) {
        lastStopAt = stoppedAt
        recordLoadEvent(context, stoppedAt, "server_stop", modelId, backend, "ok", null)
    }

    /**
     * load_event 1건을 DB 에 넣고 같은 줄을 `files/load_event.log` 에도 append 한다.
     * DB 가 실패해도 파일 기록은 시도한다(기존 동작 보존). 어느 쪽 실패도 logcat 에만 남긴다.
     */
    private fun recordLoadEvent(
        context: Context,
        at: Long,
        action: String,
        modelId: String?,
        backend: String?,
        result: String,
        reason: String?,
        bytes: Long? = null,
    ) {
        try {
            lifecycleDb(context).insertLoadEvent(at, action, modelId, backend, result, reason, bytes)
        } catch (t: Throwable) {
            Log.e(TAG, "load_event insert failed: ${t::class.java.name}: ${t.message}", t)
        }
        val line = buildString(160) {
            append("load_event action=").append(action)
            append(" result=").append(result)
            (backend?.takeIf { it.isNotBlank() })?.let { append(" backend=").append(it) }
            (modelId?.takeIf { it.isNotBlank() })?.let { append(" model=").append(it) }
            (reason?.takeIf { it.isNotBlank() })?.let { append(" reason=").append(it) }
            (bytes?.let { " bytes=$it" })?.let { append(it) }
        }
        try {
            File(context.filesDir, LOAD_EVENT_FILE).appendText(line + "\n", Charsets.UTF_8)
        } catch (t: Throwable) {
            Log.e(TAG, "failed to append files/$LOAD_EVENT_FILE: ${t::class.java.name}: ${t.message}", t)
        }
        if (result == "fail") Log.e(TAG, line) else Log.i(TAG, line)
    }

    /** MainActivity 의 같은 이름 상수와 동일한 파일이다. */
    const val LOAD_EVENT_FILE = "load_event.log"

    /** S2-C2 계측 산출물 파일명(`files/fallback.json`). */
    const val FALLBACK_INSTRUMENTATION_FILE = "fallback.json"
}
