package com.ezreal12.ondeviceserve

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.util.Log
import android.util.TypedValue
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.ezreal12.ondeviceserve.engine.BackendKind
import com.ezreal12.ondeviceserve.catalog.ModelStoreImpl
import com.ezreal12.ondeviceserve.engine.ChatMessage
import com.ezreal12.ondeviceserve.engine.ChatRequest
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.engine.LoadResult
import com.ezreal12.ondeviceserve.engine.ModelRef
import com.ezreal12.ondeviceserve.engine.TokenEvent
import com.ezreal12.ondeviceserve.engine.backends.BackendRegistry
import com.ezreal12.ondeviceserve.experiment.ExperimentRunner
import com.ezreal12.ondeviceserve.service.ServingRuntime
import com.ezreal12.ondeviceserve.service.ServingService
import com.ezreal12.ondeviceserve.telemetry.ProcTelemetry
import com.ezreal12.ondeviceserve.telemetry.ResourceSnapshot
import com.ezreal12.ondeviceserve.telemetry.TelemetryStore
import com.ezreal12.ondeviceserve.ui.CatalogActivity
import com.ezreal12.ondeviceserve.ui.SettingsActivity
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject

/**
 * 추론 UI 런처 + 서버 제어 화면.
 *
 * 화면은 세로 배치 하나다: 서버 상태/API 키/시작·정지 버튼, 모델 경로, 프롬프트, "추론 실행" 버튼,
 * 출력, 지표. "추론 실행" 은 [LlmEngine] 을 만들어 CPU 백엔드로 로드하고 [LlmEngine.generate] 의
 * Flow 를 수집해 토큰을 도착 즉시 [outputView] 에 append 한다(가짜 응답·고정 텍스트 없음).
 *
 * "서버 시작" 은 엔진을 로드한 뒤(이미 로드됐으면 생략) [ServingService] 를 띄운다. 서버는 앱 내부에서
 * 실제 소켓(0.0.0.0:8080)을 열고, API 키는 `files/config.json` 의 `apiKey` 를 쓴다(최초 생성 후 저장).
 * "서버 정지" 는 서비스를 멈춰 소켓을 닫는다.
 *
 * 자동 실행:
 * - `adb shell am start -n com.ezreal12.ondeviceserve/.MainActivity --ez autorun true
 *   --es model /sdcard/Android/data/com.ezreal12.ondeviceserve/files/models/x.gguf`
 *   처럼 extra `autorun`(boolean) 이 true 면 onCreate 에서 추론을 바로 시작한다.
 * - extra `startServer`(boolean) 이 true 면 엔진 로드 후 서버를 시작한다(검증 자동화용).
 * - extra `model`(String) 이 있으면 그 절대 경로를 모델 경로 입력칸에 그대로 쓴다.
 *
 * 결과는 logcat tag "LLM" 과 `files/infer.txt` 에도 남긴다(`adb shell run-as
 * com.ezreal12.ondeviceserve cat files/infer.txt`).
 */
class MainActivity : Activity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    /** 프로세스 공용 엔진([ServingRuntime]). 서비스도 같은 인스턴스를 쓴다. */
    private val engine: LlmEngine by lazy { ServingRuntime.engine(this) }

    private lateinit var serverStatusView: TextView
    private lateinit var backendStatusView: TextView
    private lateinit var cpuBackendButton: Button
    private lateinit var gpuBackendButton: Button
    private lateinit var npuBackendButton: Button

    /** 세 백엔드 probe 결과를 화면에 그대로 보여주기 위한 캐시. */
    private val backendProbeText = mutableMapOf<BackendKind, String>()
    private lateinit var apiKeyView: TextView
    private lateinit var startServerButton: Button
    private lateinit var stopServerButton: Button
    private lateinit var manageModelsButton: Button
    private lateinit var hfKeyInput: EditText
    private lateinit var hfKeySaveButton: Button
    private lateinit var hfKeyStatusView: TextView
    private lateinit var modelPathInput: EditText
    private lateinit var promptInput: EditText
    private lateinit var runButton: Button
    private lateinit var outputView: TextView
    private lateinit var metricsView: TextView
    private lateinit var telemetryButton: Button
    private lateinit var telemetryView: TextView
    private lateinit var experimentButton: Button
    private lateinit var experimentView: TextView

    private var runJob: Job? = null
    private var serverJob: Job? = null

    private var telemetryJob: Job? = null
    private var experimentJob: Job? = null
    private val telemetryStore: TelemetryStore by lazy { TelemetryStore(this) }

    private val statusHandler = Handler(Looper.getMainLooper())
    private val statusTick = object : Runnable {
        override fun run() {
            refreshServerStatus()
            statusHandler.postDelayed(this, STATUS_REFRESH_MS)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildRoot())

        val extraModel = intent?.getStringExtra(EXTRA_MODEL)
        if (!extraModel.isNullOrBlank()) {
            modelPathInput.setText(extraModel)
        }

        // 자동화/검증용: --es backend CPU|OPENCL|HEXAGON. UI 버튼과 같은 선택값을 쓴다.
        val extraBackend = intent?.getStringExtra(EXTRA_BACKEND)
        if (!extraBackend.isNullOrBlank()) {
            val parsed = runCatching {
                BackendKind.valueOf(extraBackend.trim().uppercase())
            }.getOrNull()
            if (parsed != null) {
                ServingRuntime.selectedBackend = parsed
                // S2: 수동 선택은 폴백을 끈다(기존 D-12/R-a 규칙 유지).
                ServingRuntime.backendExplicit = true
                Log.i(TAG, "backend extra applied: ${parsed.name} (explicit selection; no CPU fallback)")
                appendLoadEvent(
                    "load_event action=backend_select result=ok backend=${parsed.name} " +
                        "reason=explicit_extra_selection",
                )
            } else {
                Log.e(TAG, "backend extra is not a BackendKind: '$extraBackend'")
            }
        } else {
            // S2: 기본은 NPU(HEXAGON). 명시 선택이 없으면 load 실패 시 CPU 로 1회 재시도한다.
            ServingRuntime.selectedBackend = BackendKind.HEXAGON
            ServingRuntime.backendExplicit = false
            Log.i(
                TAG,
                "default backend selected: HEXAGON (NPU first, CPU fallback allowed once; " +
                    "no EXTRA_BACKEND)",
            )
            appendLoadEvent(
                "load_event action=backend_select result=ok backend=HEXAGON " +
                    "reason=default_npu_first_cpu_fallback_once",
            )
        }

        // S2-C2: 디버그 빌드 전용 주입. `--ez forceNpuFail true` 이면 NPU 로드 실패를 합성한다.
        // 릴리스(FLAG_DEBUGGABLE 아님)에서는 extra 가 있어도 무시한다.
        val extraForceNpuFail = intent?.getBooleanExtra(EXTRA_FORCE_NPU_FAIL, false) ?: false
        if (isDebuggableBuild() && extraForceNpuFail) {
            ServingRuntime.forceNpuFail = true
            Log.i(TAG, "forceNpuFail=true (debug build): NPU load skipped, CPU fallback forced once")
            appendLoadEvent("load_event action=force_npu_fail result=ok reason=debug_extra")
        } else {
            if (extraForceNpuFail) {
                Log.w(TAG, "forceNpuFail extra ignored: not a debuggable build")
            }
            ServingRuntime.forceNpuFail = false
        }

        // S2: 기본 모델은 외부 1B(NPU용). 없으면 추측하지 않고 에러를 남긴다.
        val defaultModel = File(defaultModelPath())
        if (defaultModel.isFile) {
            Log.i(TAG, "default model present: ${defaultModel.absolutePath} (${defaultModel.length()} bytes)")
        } else {
            Log.e(TAG, "default model missing: ${defaultModel.absolutePath}")
        }

        runButton.setOnClickListener { startInference() }
        startServerButton.setOnClickListener { startServing() }
        startServerButton.setOnClickListener { startServing() }
        stopServerButton.setOnClickListener { stopServing() }
        manageModelsButton.setOnClickListener {
            startActivity(Intent(this, CatalogActivity::class.java))
        }
        hfKeySaveButton.setOnClickListener { saveHfKey() }
        renderHfKeyStatus()
        telemetryButton.setOnClickListener { captureTelemetry("manual") }
        experimentButton.setOnClickListener { startExperiment() }
        probeAllBackends()

        maybeRequestNotificationPermission()

        val autorun = intent?.getBooleanExtra(EXTRA_AUTORUN, false) ?: false
        if (autorun) {
            Log.i(
                TAG,
                "autorun=true: starting inference automatically " +
                    "(model=${modelPathInput.text}, prompt=${promptInput.text.toString().take(60)})",
            )
            startInference()
        }

        if (intent?.getBooleanExtra(EXTRA_STOP_SERVER, false) == true) {
            stopServing()
        } else if (intent?.getBooleanExtra(EXTRA_START_SERVER, false) == true) {
            startServing()
        }

        refreshServerStatus()
    }

    override fun onResume() {
        super.onResume()
        refreshServerStatus()
        statusHandler.removeCallbacks(statusTick)
        statusHandler.postDelayed(statusTick, STATUS_REFRESH_MS)
    }

    override fun onPause() {
        statusHandler.removeCallbacks(statusTick)
        super.onPause()
    }

    override fun onDestroy() {
        // 네이티브 생성 루프에는 중단 API 가 없으므로(LlamaEngine KDoc 참조) 여기서 unload() 를
        // 호출하지 않는다. 진행 중인 생성이 핸들을 쓰는 동안 해제하면 크래시 위험이 있다.
        statusHandler.removeCallbacks(statusTick)
        scope.cancel()
        super.onDestroy()
    }

    // ---------------------------------------------------------------- 화면 구성

    private fun buildRoot(): ScrollView {
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
        }

        column.addView(sectionLabel("서버"))
        serverStatusView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(serverStatusView, matchWidth())

        column.addView(sectionLabel("API 키 (Authorization: Bearer)", topMargin = 8))
        apiKeyView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ServingRuntime.ensureApiKey(this@MainActivity)
        }
        column.addView(apiKeyView, matchWidth())

        val serverButtons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        startServerButton = Button(this).apply { text = "서버 시작" }
        stopServerButton = Button(this).apply { text = "서버 정지" }
        serverButtons.addView(
            startServerButton,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )
        serverButtons.addView(
            stopServerButton,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )
        column.addView(serverButtons, matchWidth(topMargin = 8))

        column.addView(sectionLabel("백엔드 (하나만 선택, D-12)", topMargin = 16))
        backendStatusView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(backendStatusView, matchWidth())

        val backendButtons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        cpuBackendButton = Button(this).apply {
            text = "CPU"
            setOnClickListener { selectBackend(BackendKind.CPU) }
        }
        gpuBackendButton = Button(this).apply {
            text = "GPU (OpenCL)"
            setOnClickListener { selectBackend(BackendKind.OPENCL) }
        }
        npuBackendButton = Button(this).apply {
            text = "NPU (Hexagon)"
            setOnClickListener { selectBackend(BackendKind.HEXAGON) }
        }
        backendButtons.addView(
            cpuBackendButton,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )
        backendButtons.addView(
            gpuBackendButton,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )
        backendButtons.addView(
            npuBackendButton,
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f),
        )
        column.addView(backendButtons, matchWidth(topMargin = 4))
        manageModelsButton = Button(this).apply { text = "모델 관리" }
        column.addView(manageModelsButton, matchWidth(topMargin = 8))

        column.addView(sectionLabel("Hugging Face API 키 (files/config.json 의 hfApiKey)", topMargin = 16))
        hfKeyStatusView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(hfKeyStatusView, matchWidth())

        hfKeyInput = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            setSingleLine(true)
            hint = "hf_..."
        }
        column.addView(hfKeyInput, matchWidth())

        hfKeySaveButton = Button(this).apply { text = "HF 키 저장" }
        column.addView(hfKeySaveButton, matchWidth(topMargin = 8))

        column.addView(sectionLabel("모델 경로 (.gguf 절대 경로)", topMargin = 16))
        modelPathInput = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT
            setSingleLine(true)
            setText(defaultModelPath())
        }
        column.addView(modelPathInput, matchWidth())

        column.addView(sectionLabel("프롬프트"))
        promptInput = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            setText(DEFAULT_PROMPT)
            setMinLines(2)
            setGravity(android.view.Gravity.TOP or android.view.Gravity.START)
        }
        column.addView(promptInput, matchWidth())

        runButton = Button(this).apply {
            text = "추론 실행"
        }
        column.addView(runButton, matchWidth(topMargin = 12))

        column.addView(sectionLabel("출력", topMargin = 16))
        outputView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            text = ""
        }
        column.addView(outputView, matchWidth())

        column.addView(sectionLabel("지표", topMargin = 16))
        metricsView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(metricsView, matchWidth())

        telemetryButton = Button(this).apply { text = "텔레메트리 캐프처" }
        column.addView(telemetryButton, matchWidth(topMargin = 12))

        column.addView(sectionLabel("텔레메트리 (F14 resource_sample)", topMargin = 8))
        telemetryView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            text = "캐프처 전"
        }
        column.addView(telemetryView, matchWidth())
        column.addView(sectionLabel("실험 (M6: 3프롬프트 × 2 variant)", topMargin = 16))
        experimentButton = Button(this).apply { text = "실험 실행" }
        column.addView(experimentButton, matchWidth(topMargin = 4))
        experimentView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            text = "실험 전"
        }
        column.addView(experimentView, matchWidth())

        return ScrollView(this).apply { addView(column) }
    }

    private fun sectionLabel(text: String, topMargin: Int = 0): TextView =
        TextView(this).apply {
            this.text = text
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setPadding(0, dp(topMargin), 0, dp(4))
        }

    private fun matchWidth(topMargin: Int = 0): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { this.topMargin = dp(topMargin) }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    // ---------------------------------------------------------------- 서버 제어

    private fun maybeRequestNotificationPermission() {
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_POST_NOTIFICATIONS)
        }
    }

    /**
     * S2: 백엔드 probe + 엔진 로드. 기본 백엔드(HEXAGON)가 실패하면 명시 선택이 아닌 경우에만
     * CPU 로 **1회** 재시도하고, 선택 이유·폴백 사실을 logcat(tag LLM)과 `load_event`에 남긴다.
     * 명시 선택(EXTRA_BACKEND/UI 버튼)은 기존 D-12/R-a 규칙대로 폴백하지 않는다.
     */
    private data class BackendLoadOutcome(
        val kind: BackendKind,
        val load: LoadResult,
        val fellBack: Boolean,
    )

    private suspend fun loadWithCpuFallback(modelRef: ModelRef): BackendLoadOutcome {
        val requested = ServingRuntime.selectedBackend
        val explicit = ServingRuntime.backendExplicit
        Log.i(
            TAG,
            "backend selection: requested=${requested.name} explicit=$explicit " +
                "reason=" + if (explicit) "explicit_selection" else "default_npu_first",
        )
        val selectionReason = if (explicit) {
            "selection_reason=explicit_selection"
        } else {
            "selection_reason=default_npu_first_cpu_fallback_once"
        }
        appendLoadEvent(BackendRegistry.loadEvent(requested, "ok", selectionReason))

        // S2-C2: 디버그 강제 주입. NPU(HEXAGON) 로드를 건너뛰고 CPU 폴백 경로로 1회 진입한다.
        // explicit=true 또는 비디버그면 주입하지 않는다(기존 기본/명시 동작 보존).
        if (isDebuggableBuild() && ServingRuntime.forceNpuFail && !explicit &&
            requested == BackendKind.HEXAGON
        ) {
            Log.w(TAG, "forceNpuFail: skipping ${requested.name} load; entering CPU fallback once (injected)")
            appendLoadEvent(
                "load_event action=npu_load_skip result=ok backend=${requested.name} reason=force_npu_fail_debug",
            )
            return retryCpuAfterFailure(requested, modelRef, "load_failed: injected (forceNpuFail debug)")
        }

        val probe = BackendRegistry.probe(requested, nativeLibraryDir())
        ServingRuntime.selectedBackendAvailable = probe.available
        ServingRuntime.selectedBackendReason = probe.reason
        renderBackendStatus()
        if (!probe.available) {
            return retryCpuAfterFailure(requested, modelRef, "probe_failed: ${probe.reason}")
        }

        val loadedKind = runCatching { engine.capabilities().backendKind }.getOrNull()
        if (!ServingRuntime.isEngineLoaded() || loadedKind != requested) {
            if (ServingRuntime.isEngineLoaded()) engine.unload()
            val load = engine.load(modelRef, requested)
            if (load.ok) {
                appendLoadEvent(BackendRegistry.loadEvent(requested, "ok", null))
                Log.i(TAG, "load ok: backend=${requested.name} explicit=$explicit")
                return BackendLoadOutcome(requested, load, false)
            }
            val reason = load.reason.orEmpty().ifEmpty { "load() returned ok=false without a reason" }
            return retryCpuAfterFailure(requested, modelRef, "load_failed: $reason")
        }
        Log.i(TAG, "engine already loaded on ${requested.name}; skipping reload")
        return BackendLoadOutcome(requested, LoadResult(ok = true), false)
    }

    /**
     * S2: 실패한 백엔드에서 CPU 로 정확히 1회 재시도한다. 명시 선택이면 기존 규칙(D-12)대로
     * 재시도하지 않고 실패를 그대로 돌려준다. 폴백 사유는 logcat 과 `load_event` 양쪽에 남긴다.
     */
    private suspend fun retryCpuAfterFailure(
        failedKind: BackendKind,
        modelRef: ModelRef,
        reason: String,
    ): BackendLoadOutcome {
        val detail = "backend ${failedKind.name} failed: $reason"
        ServingRuntime.lastError = detail
        appendLoadEvent(
            BackendRegistry.loadEvent(failedKind, "fail", "$reason explicit=${ServingRuntime.backendExplicit}"),
        )
        Log.e(TAG, detail)
        if (ServingRuntime.backendExplicit) {
            Log.w(TAG, "CPU fallback skipped: explicit backend selection (D-12/R-a)")
            return BackendLoadOutcome(failedKind, LoadResult(ok = false, reason = reason), false)
        }
        if (failedKind == BackendKind.CPU) {
            Log.e(TAG, "CPU is the selected backend and it failed; no further fallback")
            return BackendLoadOutcome(failedKind, LoadResult(ok = false, reason = reason), false)
        }
        if (ServingRuntime.cpuFallbackUsed) {
            Log.e(TAG, "CPU fallback already used once in this process; giving up")
            return BackendLoadOutcome(
                failedKind,
                LoadResult(ok = false, reason = "$reason (CPU fallback already used once)"),
                false,
            )
        }
        ServingRuntime.cpuFallbackUsed = true
        val fallbackReason = "fallback_to_cpu after ${failedKind.name} failure: $reason"
        ServingRuntime.backendFallbackReason = fallbackReason
        Log.w(TAG, "FALLBACK: $fallbackReason")
        appendLoadEvent("load_event action=fallback_to_cpu from=${failedKind.name} to=CPU reason=$reason")
        ServingRuntime.recordFallbackLogged(this)
        if (ServingRuntime.isEngineLoaded()) engine.unload()
        ServingRuntime.selectedBackend = BackendKind.CPU
        val cpuProbe = BackendRegistry.probe(BackendKind.CPU, nativeLibraryDir())
        ServingRuntime.selectedBackendAvailable = cpuProbe.available
        ServingRuntime.selectedBackendReason = "CPU fallback after ${failedKind.name}: $reason"
        renderBackendStatus()
        if (!cpuProbe.available) {
            val msg = "CPU fallback probe failed: ${cpuProbe.reason}"
            ServingRuntime.lastError = msg
            appendLoadEvent(BackendRegistry.loadEvent(BackendKind.CPU, "fail", msg))
            Log.e(TAG, msg)
            return BackendLoadOutcome(BackendKind.CPU, LoadResult(ok = false, reason = msg), true)
        }
        val cpuLoad = engine.load(modelRef, BackendKind.CPU)
        if (cpuLoad.ok) {
            ServingRuntime.lastError = null
            appendLoadEvent(
                BackendRegistry.loadEvent(BackendKind.CPU, "ok", "cpu_fallback from=${failedKind.name} reason=$reason"),
            )
            Log.i(TAG, "CPU fallback load ok: model=${modelRef.id} from=${failedKind.name}")
        } else {
            val msg = cpuLoad.reason.orEmpty().ifEmpty { "CPU fallback load() returned ok=false without a reason" }
            ServingRuntime.lastError = msg
            appendLoadEvent(BackendRegistry.loadEvent(BackendKind.CPU, "fail", msg))
            Log.e(TAG, "CPU fallback load failed: $msg")
        }
        return BackendLoadOutcome(BackendKind.CPU, cpuLoad, true)
    }

    /**
     * @return null 이면 모델 파일이 있다. 아니면 실패 사유(그대로 화면·로그·load_event 에 쓴다).
     */
    private fun validateModelPath(modelPath: String): String? {
        if (modelPath.isEmpty()) return "model path is empty"
        val file = File(modelPath)
        if (!file.isFile) return "model file not found: ${file.absolutePath}"
        return null
    }

    /**
     * S2: 선택된 백엔드(기본 HEXAGON)로 로드하고, 실패 시 CPU 로 1회 폴백한 뒤 서버를 시작한다.
     * 폴백 사실은 logcat(tag LLM)과 `load_event`(files/load_event.log)에 남긴다.
     */
    private fun startServing() {
        if (serverJob?.isActive == true) {
            Log.i(TAG, "server start already in progress; request ignored")
            return
        }
        val modelPath = modelPathInput.text.toString().trim()
        val modelError = validateModelPath(modelPath)
        if (modelError != null) {
            ServingRuntime.lastError = modelError
            appendLoadEvent("load_event action=server_start result=fail model=$modelPath reason=$modelError")
            Log.e(TAG, "server start aborted: $modelError")
            serverStatusView.text = "서버 시작 실패: $modelError"
            return
        }
        val modelRef = ModelRef(
            id = modelPath,
            displayName = File(modelPath).name,
            quantization = "",
        )
        serverStatusView.text = "서버 준비 중... (backend probe + engine load)"
        // S2-C2 계측 0점: 서버 시작 요청 시각(로드 시간 포함). forceNpuFail 일 때만 유효하다.
        if (ServingRuntime.forceNpuFail) {
            ServingRuntime.resetFallbackInstrumentation(System.currentTimeMillis())
        }
        serverJob = scope.launch {
            val outcome = try {
                loadWithCpuFallback(modelRef)
            } catch (t: Throwable) {
                Log.e(TAG, "server start failed: ${t::class.java.name}: ${t.message}", t)
                ServingRuntime.lastError = "load exception: ${t::class.java.name}: ${t.message}"
                refreshServerStatus()
                return@launch
            }
            if (!outcome.load.ok) {
                val reason = outcome.load.reason.orEmpty().ifEmpty { "load() returned ok=false without a reason" }
                ServingRuntime.lastError = "engine load failed: $reason"
                refreshServerStatus()
                return@launch
            }
            ServingRuntime.activeModelId = modelRef.id
            ServingService.start(this@MainActivity)
            Log.i(
                TAG,
                "server start requested: model=$modelPath backend=${outcome.kind.name} " +
                    "requested=${ServingRuntime.selectedBackend.name} fellBack=${outcome.fellBack} " +
                    "port=${ServingRuntime.PORT}",
            )
            if (ServingRuntime.forceNpuFail) {
                awaitFirst200AndRecord()
            }
            refreshServerStatus()
        }
    }

    private fun stopServing() {
        ServingService.stop(this)
        Log.i(TAG, "server stop requested")
        refreshServerStatus()
    }

    private fun refreshServerStatus() {
        if (!::serverStatusView.isInitialized) return
        val running = ServingRuntime.running
        val loaded = ServingRuntime.isEngineLoaded()
        val error = ServingRuntime.lastError
        serverStatusView.text = buildString {
            append("서버: ").append(if (running) "실행 중" else "정지")
            append("   port=").append(ServingRuntime.PORT)
            append("\n엔진: ").append(if (loaded) "로드됨" else "미로드")
            append("   model=").append(ServingRuntime.activeModelId ?: "-")
            append("\n백엔드: ").append(BackendRegistry.label(ServingRuntime.selectedBackend))
            when (ServingRuntime.selectedBackendAvailable) {
                true -> append(" (가능)")
                false -> append(" (불가)")
                null -> append(" (확인 중)")
            }
            if (!error.isNullOrEmpty()) {
                append("\n마지막 오류: ").append(error)
            }
        }
        renderBackendStatus()
    }

    // ---------------------------------------------------------------- 백엔드 선택 (F6)

    /** 로드된 APK 의 nativeLibraryDir. `libggml-opencl.so` 패키징 여부를 본다. */
    private fun nativeLibraryDir(): File? =
        applicationInfo?.nativeLibraryDir?.let { File(it) }

    /**
     * 백엔드 하나를 고른다. 서버가 도는 중에는 바꾸지 않는다(선택값과 실제 로드값을 엇갈리게 두지 않는다).
     */
    private fun selectBackend(kind: BackendKind) {
        if (ServingRuntime.running) {
            val reason = "서버 실행 중에는 백엔드를 바꿀 수 없습니다. 먼저 서버를 정지하세요."
            ServingRuntime.lastError = reason
            Log.w(TAG, "backend change rejected: $reason (requested=${kind.name})")
            refreshServerStatus()
            return
        }
        if (ServingRuntime.selectedBackend == kind) {
            // 같은 값을 다시 눌러도 명시 선택이다(S2: 폴백 비활성).
            ServingRuntime.backendExplicit = true
            appendLoadEvent(
                "load_event action=backend_select result=ok backend=${kind.name} reason=explicit_ui_selection",
            )
            probeSelectedBackend()
            return
        }
        ServingRuntime.selectedBackend = kind
        ServingRuntime.backendExplicit = true
        ServingRuntime.selectedBackendAvailable = null
        ServingRuntime.selectedBackendReason = null
        Log.i(TAG, "backend selected by user: ${kind.name} (explicit; CPU fallback disabled)")
        appendLoadEvent("load_event action=backend_select result=ok backend=${kind.name} reason=explicit_ui_selection")
        renderBackendStatus()
        probeSelectedBackend()
    }

    private fun probeSelectedBackend() {
        val kind = ServingRuntime.selectedBackend
        scope.launch {
            val probe = BackendRegistry.probe(kind, nativeLibraryDir())
            ServingRuntime.selectedBackendAvailable = probe.available
            ServingRuntime.selectedBackendReason = probe.reason
            renderBackendStatus()
            if (probe.available) {
                Log.i(TAG, "backend probe ok: ${kind.name}")
            } else {
                Log.w(TAG, "backend probe failed: ${kind.name}: ${probe.reason}")
            }
        }
    }

    /** 세 백엔드를 모두 probe 해서 선택 UI 에 가능/불가를 그대로 반영한다. */
    private fun probeAllBackends() {
        scope.launch {
            for (backend in BackendRegistry.all(nativeLibraryDir())) {
                val probe = backend.probe()
                backendProbeText[backend.kind] = if (probe.available) "가능" else "불가"
                if (backend.kind == ServingRuntime.selectedBackend) {
                    ServingRuntime.selectedBackendAvailable = probe.available
                    ServingRuntime.selectedBackendReason = probe.reason
                }
                Log.i(TAG, "backend probe ${backend.kind.name}: available=${probe.available} reason=${probe.reason}")
            }
            renderBackendStatus()
        }
    }

    private fun renderBackendStatus() {
        if (!::backendStatusView.isInitialized) return
        val kind = ServingRuntime.selectedBackend
        val loaded = if (ServingRuntime.isEngineLoaded()) {
            runCatching { engine.capabilities().backendKind }.getOrNull()
        } else {
            null
        }
        backendStatusView.text = buildString {
            append("현재 백엔드: ").append(BackendRegistry.label(kind))
            when (ServingRuntime.selectedBackendAvailable) {
                true -> append("  (가능)")
                false -> append("  (불가)")
                null -> append("  (확인 중)")
            }
            append("\n엔진 로드 백엔드: ")
            append(loaded?.let { BackendRegistry.label(it) } ?: "-")
            val reason = ServingRuntime.selectedBackendReason
            if (!reason.isNullOrEmpty()) {
                append("\n사유: ").append(reason)
            }
            if (backendProbeText.isNotEmpty()) {
                append("\n전체 probe: ")
                append(
                    BackendKind.values().joinToString("  ") { k ->
                        "${BackendRegistry.label(k)}=${backendProbeText[k] ?: "-"}"
                    },
                )
            }
        }
    }

    /** `files/load_event.log` 에 1줄 append. 실패는 logcat 에만 남긴다(응답을 깨뜨리지 않는다). */
    private fun appendLoadEvent(line: String) {
        try {
            File(filesDir, LOAD_EVENT_FILE).appendText(line + "\n", Charsets.UTF_8)
        } catch (t: Throwable) {
            Log.e(TAG, "failed to append files/$LOAD_EVENT_FILE: ${t::class.java.name}: ${t.message}")
        }
    }

    // ---------------------------------------------------------------- 추론 흐름

    private fun startInference() {
        if (runJob?.isActive == true) {
            Log.i(TAG, "inference already running; run request ignored")
            return
        }

        val modelPath = modelPathInput.text.toString().trim()
        val prompt = promptInput.text.toString().trim().ifEmpty { DEFAULT_PROMPT }
        val modelRef = ModelRef(
            id = modelPath,
            displayName = File(modelPath).name,
            quantization = "",
        )

        val modelError = validateModelPath(modelPath)
        if (modelError != null) {
            ServingRuntime.lastError = modelError
            outputView.text = "로드 실패: $modelError"
            metricsView.text = "load=FAILED  model=$modelPath"
            appendLoadEvent("load_event action=load result=fail model=$modelPath reason=$modelError")
            Log.e(TAG, "load aborted: $modelError")
            return
        }

        outputView.text = ""
        metricsView.text = ""
        runButton.isEnabled = false

        runJob = scope.launch {
            val startedAt = System.currentTimeMillis()
            Log.i(TAG, "start: model=$modelPath promptChars=${prompt.length}")

            val outcome = loadWithCpuFallback(modelRef)
            val kind = outcome.kind
            if (!outcome.load.ok) {
                val reason = outcome.load.reason.orEmpty().ifEmpty { "load() returned ok=false without a reason" }
                Log.e(TAG, "load failed: $reason")
                outputView.text = "로드 실패: $reason"
                metricsView.text = "load=FAILED  backend=${kind.name} model=$modelPath"
                writeInferFile("LOAD_FAILED\nmodel=$modelPath\nbackend=${kind.name}\nreason=$reason\n")
                runButton.isEnabled = true
                return@launch
            }
            ServingRuntime.activeModelId = modelRef.id
            refreshServerStatus()
            Log.i(TAG, "load ok: model=$modelPath backend=${kind.name} fellBack=${outcome.fellBack}")

            val request = ChatRequest(
                model = modelRef.id,
                messages = listOf(ChatMessage(role = "user", content = prompt)),
            )

            val collected = StringBuilder()
            var firstTokenAt = 0L

            engine.generate(request).collect { event ->
                when (event) {
                    is TokenEvent.Token -> {
                        if (firstTokenAt == 0L) {
                            firstTokenAt = System.currentTimeMillis()
                            Log.i(TAG, "first token after ${firstTokenAt - startedAt} ms")
                        }
                        collected.append(event.text)
                        outputView.append(event.text)
                    }

                    is TokenEvent.Done -> {
                        val finishedAt = System.currentTimeMillis()
                        val totalMs = finishedAt - startedAt
                        val engineMetrics = engine.metrics()
                        val ttftMs = engineMetrics.ttftMs
                        val tokPerSec = engineMetrics.decodeTokPerSec
                        val decodeMs = if (firstTokenAt == 0L) 0L else finishedAt - firstTokenAt

                        Log.i(
                            TAG,
                            "done: completionTokens=${event.completionTokens} totalMs=$totalMs " +
                                "decodeMs=$decodeMs ttftMs=$ttftMs decodeTokPerSec=$tokPerSec",
                        )
                        // scripts/verify/infer-smoke.ps1 이 찾는 완료 마커. 형식을 바꾸지 않는다.
                        Log.i(
                            TAG,
                            "LLM_DONE tokens=${event.completionTokens}" +
                                " ttft_ms=${ttftMs ?: -1}" +
                                " tok_per_s=${tokPerSec ?: -1}",
                        )
                        metricsView.text = buildString {
                            append("completionTokens=").append(event.completionTokens)
                            append("  totalMs=").append(totalMs)
                            append("\nttftMs=").append(ttftMs ?: "측정 불가")
                            append("  decodeMs=").append(decodeMs)
                            append("\ndecodeTokPerSec=").append(
                                tokPerSec?.let { String.format(java.util.Locale.ROOT, "%.2f", it) }
                                    ?: "측정 불가",
                            )
                        }
                        writeInferFile(
                            collected.toString() + "\n\n[METRICS]" +
                                " completionTokens=${event.completionTokens}" +
                                " totalMs=$totalMs decodeMs=$decodeMs" +
                                " ttftMs=${ttftMs ?: -1} decodeTokPerSec=${tokPerSec ?: -1}\n",
                        )
                        captureTelemetry("request_done")
                    }

                    is TokenEvent.Failed -> {
                        Log.e(TAG, "generate failed: ${event.errorType}: ${event.message}")
                        outputView.append("\n[실패 ${event.errorType}] ${event.message}\n")
                        metricsView.text = "generate=FAILED  errorType=${event.errorType}"
                        writeInferFile(
                            collected.toString() +
                                "\n[FAILED ${event.errorType}] ${event.message}\n",
                        )
                    }
                }
            }

            runButton.isEnabled = true
        }
    }

    private suspend fun writeInferFile(text: String) = withContext(Dispatchers.IO) {
        try {
            val file = File(filesDir, "infer.txt")
            file.writeText(text)
            Log.i(TAG, "wrote ${file.absolutePath} (${file.length()} bytes)")
        } catch (t: Throwable) {
            Log.e(TAG, "failed to write files/infer.txt: ${t::class.java.name}: ${t.message}")
        }
    }

    // ---------------------------------------------------------------- 텔레메트리 (F14)

    /**
     * resource_sample 1행을 실제로 수집해 SQLite 에 넣고, 검증용 JSON 을 `files/telemetry/last_snapshot.json` 으로 내보낸다.
     * 실패는 숨기지 않고 UI 와 logcat 에 예외 원문을 남긴다.
     */
    private fun captureTelemetry(reason: String) {
        if (telemetryJob?.isActive == true) {
            Log.i(TAG, "telemetry capture already running; request ignored (reason=$reason)")
            return
        }
        telemetryJob = scope.launch {
            telemetryButton.isEnabled = false
            try {
                val snapshot = withContext(Dispatchers.IO) {
                    val collected = ProcTelemetry(this@MainActivity).snapshot()
                    val rowId = telemetryStore.insert(collected)
                    val exportFile = TelemetryStore.exportFile(this@MainActivity)
                    val bytes = telemetryStore.exportLatestJson(exportFile)
                    Log.i(
                        TAG,
                        "TELEMETRY_DONE reason=$reason row=$rowId db=" +
                            "${TelemetryStore.dbFile(this@MainActivity).absolutePath}" +
                            " export=${exportFile.absolutePath} bytes=$bytes",
                    )
                    Triple(collected, rowId, bytes)
                }
                telemetryView.text = describeSnapshot(reason, snapshot.first, snapshot.second, snapshot.third)
            } catch (t: Throwable) {
                Log.e(TAG, "telemetry capture failed: ${t::class.java.name}: ${t.message}", t)
                telemetryView.text = "텔레메트리 실패: ${t::class.java.name}: ${t.message}"
            } finally {
                telemetryButton.isEnabled = true
            }
        }
    }

    /** proc_json 을 풀어 항목별 성공/실패/폴백을 표시한다. 고정 문자열을 쓰지 않는다. */
    private fun describeSnapshot(
        reason: String,
        snapshot: ResourceSnapshot,
        rowId: Long,
        exportBytes: Long,
    ): String = buildString {
        append("사유=").append(reason)
        append("  row=").append(rowId)
        append("  export=").append(exportBytes).append("B")
        append("\nsampledAt=").append(snapshot.sampledAt)
        append("  batteryPct=").append(snapshot.batteryPct ?: "null")
        append("  tempC=").append(snapshot.tempC ?: "null")
        append("  thermal=").append(snapshot.thermalStatus ?: "null")
        append("  rssKb=").append(snapshot.rssKb ?: "null")
        val proc = snapshot.procJson?.let { runCatching { JSONObject(it) }.getOrNull() }
        val summary = proc?.optJSONObject("summary")
        if (summary != null) {
            append("\n항목 ").append(summary.optInt("items", -1))
            append("  OK=").append(summary.optInt("ok", -1))
            append("  FALLBACK=").append(summary.optInt("fallback", -1))
            append("  FAIL=").append(summary.optInt("fail", -1))
        }
        val items = proc?.optJSONArray("items")
        if (items != null) {
            for (i in 0 until items.length()) {
                val item = items.optJSONObject(i) ?: continue
                val status = item.optString("status")
                if (status == "OK") continue
                append("\n#").append(item.optInt("index"))
                append(" ").append(item.optString("name"))
                append(" ").append(status)
                val fb = item.optString("fallback_source", "")
                if (fb.isNotEmpty()) append(" → ").append(fb)
            }
        }
    }

    // ---------------------------------------------------------------- HF API 키

    /**
     * HF 키를 `files/config.json` 의 `hfApiKey` 에 저장한다.
     * 다른 최상위 필드(apiKey, storage 등)는 보존한다. 키 값은 로그에 남기지 않는다.
     */
    private fun saveHfKey() {
        val key = hfKeyInput.text.toString().trim()
        if (key.isEmpty()) {
            hfKeyStatusView.text = "HF 키 저장 실패: 키가 비어 있습니다."
            return
        }
        val ok = try {
            val file = hfConfigFile()
            val root = if (file.isFile) {
                try {
                    JSONObject(file.readText(Charsets.UTF_8))
                } catch (t: Throwable) {
                    JSONObject()
                }
            } else {
                JSONObject()
            }
            root.put("hfApiKey", key)
            file.parentFile?.mkdirs()
            file.writeText(root.toString(2), Charsets.UTF_8)
            true
        } catch (t: Throwable) {
            // 키 값은 로그에도 화면에도 넣지 않는다(예외 타입만 남긴다).
            Log.e(TAG, "HF_SETTINGS_SAVE_FAILED ${t::class.java.name}")
            hfKeyStatusView.text = "HF 키 저장 실패: ${t::class.java.name}"
            false
        }
        if (ok) {
            Log.i(TAG, "HF_SETTINGS_SAVED present=true")
            hfKeyInput.setText("")
            renderHfKeyStatus()
        }
    }

    /** 저장된 키가 있으면 앞 4자와 길이만 표시한다(전체 키는 화면에도 로그에도 남기지 않는다). */
    private fun renderHfKeyStatus() {
        val key = try {
            readHfKey()
        } catch (t: Throwable) {
            Log.e(TAG, "HF_SETTINGS_READ_FAILED ${t::class.java.name}")
            ""
        }
        hfKeyStatusView.text = if (key.isEmpty()) {
            "HF 키 상태: 저장된 키 없음"
        } else {
            "HF 키 상태: 저장됨  prefix=${key.take(4)}…  len=${key.length}"
        }
    }

    /** `files/config.json` 의 `hfApiKey` 를 읽는다. 파일/필드가 없으면 빈 문자열. */
    private fun readHfKey(): String {
        val file = hfConfigFile()
        if (!file.isFile) return ""
        return try {
            val root = JSONObject(file.readText(Charsets.UTF_8))
            if (root.has("hfApiKey") && !root.isNull("hfApiKey")) {
                root.optString("hfApiKey", "").trim()
            } else {
                ""
            }
        } catch (t: Throwable) {
            ""
        }
    }

    // ---------------------------------------------------------------- 실험 (M6)

    /**
     * 선택된 백엔드로 모델을 로드한 뒤 [ExperimentRunner] 를 돌린다.
     * 로드/백엔드 probe 실패는 숨기지 않고 [experimentView] 에 그대로 쓴다.
     */
    private fun startExperiment() {
        if (experimentJob?.isActive == true) {
            Log.i(TAG, "experiment already running; request ignored")
            return
        }
        val modelPath = modelPathInput.text.toString().trim()
        if (modelPath.isEmpty()) {
            experimentView.text = "실험 불가: 모델 경로가 비어 있습니다."
            return
        }
        experimentView.text = "실험 준비 중..."
        experimentButton.isEnabled = false
        experimentJob = scope.launch {
            try {
                val modelError = validateModelPath(modelPath)
                if (modelError != null) {
                    experimentView.text = "실험 불가: $modelError"
                    Log.e(TAG, "experiment aborted: $modelError")
                    return@launch
                }
                val modelRef = ModelRef(
                    id = modelPath,
                    displayName = File(modelPath).name,
                    quantization = "",
                )
                val outcome = loadWithCpuFallback(modelRef)
                val kind = outcome.kind
                if (!outcome.load.ok) {
                    val reason = outcome.load.reason.orEmpty().ifEmpty { "사유 없음" }
                    experimentView.text = "실험 불가: load 실패: $reason"
                    return@launch
                }
                ServingRuntime.activeModelId = modelRef.id
                refreshServerStatus()
                val runner = ExperimentRunner(
                    context = this@MainActivity,
                    engine = engine,
                    modelId = modelPath,
                    backendLabel = kind.name,
                )
                experimentView.text = "실험 진행 중..."
                val summary = runner.runAll { line ->
                    experimentView.text = line
                }
                experimentView.text = summary
                Log.i(TAG, "EXP_DONE\n" + summary)
            } catch (t: Throwable) {
                experimentView.text = "실험 실패: ${t::class.java.name}: ${t.message}"
                Log.e(TAG, "experiment failed: ${t::class.java.name}: ${t.message}", t)
            } finally {
                experimentButton.isEnabled = true
            }
        }
    }
    private fun hfConfigFile(): File = File(filesDir, "config.json")

    // ---------------------------------------------------------------- 경로

    /**
     * S2: 기본 모델은 NPU 측정용 외부 1B 파일이다.
     * `/sdcard/Android/data/com.ezreal12.ondeviceserve/files/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf`
     * getExternalFilesDir(null) 이 그 경로를 가리키며, null 이면 리터럴 경로로 대체한다.
     */
    private fun defaultModelPath(): String {
        val base = getExternalFilesDir(null)
        val dir = if (base != null) File(base, "models") else File(DEFAULT_MODEL_EXTERNAL_DIR)
        return File(dir, DEFAULT_MODEL_FILE).absolutePath
    }

    // ---------------------------------------------------------------- S2-C2 계측 / 디버그 주입

    /** 디버그 빌드 여부. BuildConfig 가 생성되지 않는 AGP 8 설정이라 FLAG_DEBUGGABLE 로 판정한다. */
    private fun isDebuggableBuild(): Boolean =
        (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0

    /**
     * S2-C2: forceNpuFail 계측용. 로컬 서버 `/health` 가 첫 200 을 돌려줄 때까지 폴링해
     * `t_first_200_s` 를 `files/fallback.json` 에 남긴다. 디버그 주입이 꺼져 있으면 아무 것도 하지 않는다.
     */
    private suspend fun awaitFirst200AndRecord() {
        if (!ServingRuntime.forceNpuFail) return
        val deadline = System.currentTimeMillis() + FIRST_200_TIMEOUT_MS
        withContext(Dispatchers.IO) {
            while (System.currentTimeMillis() < deadline) {
                val code = runCatching { probeHealthStatus() }.getOrNull()
                if (code == 200) {
                    ServingRuntime.recordFirst200(this@MainActivity)
                    Log.i(TAG, "first HTTP 200 observed; t_first_200_s recorded")
                    return@withContext
                }
                Thread.sleep(FIRST_200_POLL_INTERVAL_MS)
            }
            Log.e(TAG, "first HTTP 200 not observed within ${FIRST_200_TIMEOUT_MS} ms; t_first_200_s stays null")
        }
    }

    /** 로컬 서버 `/health` 에 GET 을 보내 HTTP 상태 코드를 돌려준다(계측 전용). */
    private fun probeHealthStatus(): Int {
        val conn = java.net.URL("http://127.0.0.1:${ServingRuntime.PORT}/health")
            .openConnection() as java.net.HttpURLConnection
        return try {
            conn.connectTimeout = 1000
            conn.readTimeout = 1000
            conn.requestMethod = "GET"
            conn.responseCode
        } finally {
            conn.disconnect()
        }
    }
    private companion object {
        const val TAG = "LLM"

        const val EXTRA_AUTORUN = "autorun"
        const val EXTRA_MODEL = "model"
        const val EXTRA_START_SERVER = "startServer"
        const val EXTRA_STOP_SERVER = "stopServer"
        const val EXTRA_BACKEND = "backend"
        const val EXTRA_FORCE_NPU_FAIL = "forceNpuFail"

        const val LOAD_EVENT_FILE = "load_event.log"

        const val REQ_POST_NOTIFICATIONS = 2001
        const val STATUS_REFRESH_MS = 1000L
        /** S2-C2: 첫 200 관측 상한(사전동결 180s)과 폴링 간격. */
        const val FIRST_200_TIMEOUT_MS = 180_000L
        const val FIRST_200_POLL_INTERVAL_MS = 500L

        const val DEFAULT_MODEL_FILE = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        /** S2: NPU 측정용 외부 1B 모델 디렉터리(기기 실제 경로와 동일한 리터럴). */
        const val DEFAULT_MODEL_EXTERNAL_DIR = "/sdcard/Android/data/com.ezreal12.ondeviceserve/files/models"
        /** S2: 외부 1B 절대 경로(문서 기준). defaultModelPath() 가 같은 경로를 만든다. */
        const val DEFAULT_MODEL_ABS_PATH = "/sdcard/Android/data/com.ezreal12.ondeviceserve/files/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
        const val DEFAULT_PROMPT = "안녕하세요. 한 문장으로 자기소개 해주세요."
    }
}
