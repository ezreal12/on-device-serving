package com.ezreal12.ondeviceserve.engine

import android.content.Context
import android.os.PerformanceHintManager
import android.os.Process
import android.system.Os
import android.util.Log
import com.ezreal12.ondeviceserve.telemetry.ProcTelemetry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong
import org.json.JSONArray
import org.json.JSONObject

/** 열 스로틀 1회 판정 결과. 하향 전후 값을 함께 보관한다. */
data class ThermalThrottleDecision(
    val request: ChatRequest,
    val thermalLevel: Int,
    val beforeMaxTokens: Int,
    val afterMaxTokens: Int,
) {
    val applied: Boolean get() = beforeMaxTokens != afterMaxTokens
}

/**
 * M1 구현: llama.cpp 를 [LlamaNative] JNI 로 감싼 [LlmEngine].
 *
 * 근거와 한계(숨기지 않는다):
 * 1. 백엔드는 호출자가 하나만 고른다(D-12). [load] 는 `backendKind` 를 `n_gpu_layers` 로 번역해
 *    브리지에 넘긴다: CPU=0, OPENCL=99, HEXAGON=99. 이 빌드는 OpenCL 백엔드를 포함하므로 OpenCL 을
 *    고르면 실제 GPU offload 가 일어나고, CPU 를 고르면 offload 하지 않는다. HEXAGON 은 장치 이름
 *    [HEXAGON_DEVICE_NAME]("HTP0")을 함께 넘겨 ggml 장치 레지스트리에서 그 장치만 쓰게 한다
 *    (`llama_model_params.devices`, llama.h:333). 장치가 등록되어 있지 않으면 브리지가 `0` 과
 *    등록 장치 목록을 담은 사유를 돌려주고 [load] 는 실패한다. 조용한 백엔드 대체는 없다.
 * 2. 샘플링: temperature<=0 이면 브리지가 greedy 로 생성하고, 그 밖에는 브리지가
 *    top_p→temp→dist 체인을 구성한다(llm_bridge.cpp). 그래서 temperature/topP 를
 *    실제로 반영하며, 예전의 `unsupported_sampling` 거부는 없다.
 * 3. [TokenEvent.Done] 의 `promptTokens` 는 브리지의 `nativeLastPromptTokens()` 가 돌려주는
 *    실제 프롬프트 토큰 수다. `completionTokens` 는 `onToken` 호출 횟수(= 내보낸 조각 수)이며,
 *    브리지가 UTF-8 연속 바이트를 한 조각으로 합치므로 실제 토큰 수의 하한이다.
 * 4. 브리지에는 생성 중단 API 가 없다. 수집자가 Flow 를 취소해도 네이티브 루프는 끝까지 돈다.
 *    핸들 해제/재로드와의 경합은 [nativeMutex] 로 막는다(생성이 끝날 때까지 unload 가 기다린다).
 *
 * 프롬프트: 브리지가 `llama_model_chat_template` + `llama_chat_apply_template` 로 모델 내장
 * 채팅 템플릿을 적용한다([applyChatTemplate]). 템플릿 적용이 실패하면 평문으로 대체하지 않고
 * `chat_template_failed` 실패를 낸다(모델 고유 형식과 다른 프롬프트로 생성하면 결과가 2토큰에서
 * 끝나는 문제를 숨기게 된다). 브리지는 `parse_special=true` 로 토큰화하므로 메시지 본문에 특수
 * 토큰 문자열이 들어오면 그대로 특수 토큰이 된다.
 *
 * @param modelDir 모델 파일 디렉터리. 앱에서는 `getExternalFilesDir(null)/models`
 *   (`evidence/model/model.json` 의 `device_dir` 과 같은 경로).
 * @param nCtx 로드 시 요청할 컨텍스트 길이. 브리지가 모델 학습 컨텍스트로 clamp 하면 그 값을
 *   되돌려주지 않으므로 [capabilities] 는 요청값을 보고한다.
 * @param nThreads 생성 스레드 수. 기본 [LlamaNative.DEFAULT_N_THREADS](4). 0 이하이면 브리지 기본값(4).
 * @param defaultMaxTokens 요청의 `maxTokens` 가 null/0 일 때 쓸 값.
 */
class LlamaEngine(
    private val modelDir: File,
    private val appContext: Context? = null,
    private val nCtx: Int = DEFAULT_CONTEXT_LENGTH,
    private val nThreads: Int = LlamaNative.DEFAULT_N_THREADS,
    private val defaultMaxTokens: Int = DEFAULT_MAX_TOKENS,
) : LlmEngine {

    init {
        // E-4: hand filesDir to the bridge before any backend probe/creation so
        // GGML_OPENCL_KERNEL_CACHE_DIR is app-private. load() repeats this in case
        // the engine was built without a context.
        try {
            appContext?.filesDir?.absolutePath?.let { LlamaNative.nativeSetFilesDir(it) }
        } catch (t: Throwable) {
            Log.w(TAG, "nativeSetFilesDir failed: ${t::class.java.name}: ${t.message}")
        }
    }

    /** 네이티브 호출(load/generate/unload)을 1건씩 직렬화한다. 브리지의 handle 은 재진입 불가다. */
    private val nativeMutex = Mutex()

    @Volatile
    private var handle: Long = 0L

    @Volatile
    private var loadedModel: ModelRef? = null

    @Volatile
    private var loadedBackend: BackendKind = BackendKind.CPU

    @Volatile
    private var lastMetrics: EngineMetrics = EngineMetrics()

    /** 열 스로틀 판정 기록: 하향 전 값, 하향 후 값, 판정 당시 thermal_status. */
    @Volatile
    private var lastThrottleBefore: Int = DEFAULT_MAX_TOKENS

    @Volatile
    private var lastThrottleAfter: Int = DEFAULT_MAX_TOKENS

    @Volatile
    private var lastThermalLevel: Int = -1

    /**
     * ADPF(Android Dynamic Performance Framework) 힌트 매니저. 컨텍스트가 없으면 null 이고
     * 그때는 힌트 없이 동작한다(기능 로직은 그대로).
     */
    private val hintManager: PerformanceHintManager? by lazy {
        appContext?.getSystemService(PerformanceHintManager::class.java)
    }

    /** 생성 중인 ADPF 세션. unload/정지 시 닫기 위해 엔진에도 건다. */
    @Volatile
    private var activeHint: TokenHintSession? = null

    override suspend fun load(model: ModelRef, backend: BackendKind): LoadResult =
        withContext(Dispatchers.IO) {
            // Exclusive backend choice: CPU offloads nothing; OPENCL and HEXAGON offload every
            // layer. HEXAGON also pins the ggml device so OpenCL cannot be picked instead.
            val nGpuLayers = when (backend) {
                BackendKind.CPU -> 0
                BackendKind.OPENCL -> 99
                BackendKind.HEXAGON -> hexagonGpuLayers()
            }
            val offloadDevice =
                if (backend == BackendKind.HEXAGON) HEXAGON_DEVICE_NAME else null
            // oom14b: one line per load with the effective HEXAGON partial-offload value.
            Log.i(TAG, "load: backend=$backend n_gpu_layers=$nGpuLayers")
            val result = nativeMutex.withLock {
                // E-4: re-assert filesDir right before the load that triggers
                // ensure_backend() in the bridge.
                try {
                    appContext?.filesDir?.absolutePath?.let { LlamaNative.nativeSetFilesDir(it) }
                } catch (_: Throwable) {
                    // The native library may be absent in a JVM-only test; load() reports it.
                }
                val file = resolveModelFile(model)
                if (!file.isFile) {
                    return@withLock LoadResult(
                        ok = false,
                        reason = "model file not found: ${file.absolutePath}",
                    )
                }
                if (handle != 0L) {
                    LlamaNative.nativeUnload(handle)
                    handle = 0L
                    loadedModel = null
                }
                val loaded = try {
                    if (offloadDevice == null) {
                        LlamaNative.nativeLoadModel(file.absolutePath, nCtx, nThreads, nGpuLayers)
                    } else {
                        LlamaNative.nativeLoadModelOnDevice(
                            file.absolutePath, nCtx, nThreads, nGpuLayers, offloadDevice,
                        )
                    }
                } catch (e: UnsatisfiedLinkError) {
                    return@withLock LoadResult(
                        ok = false,
                        reason = if (offloadDevice == null) {
                            "libondevice_llm could not be loaded: ${e.message}"
                        } else {
                            "libondevice_llm has no nativeLoadModelOnDevice export, so the " +
                                "installed .so predates Hexagon device selection " +
                                "(device=$offloadDevice); rebuild required: ${e.message}"
                        },
                    )
                }
                if (loaded == 0L) {
                    val error = lastErrorText()
                    return@withLock LoadResult(
                        ok = false,
                        reason = if (error.isEmpty()) {
                            "nativeLoadModel returned handle 0 without an error text"
                        } else {
                            error
                        },
                    )
                }
                handle = loaded
                loadedModel = model
                loadedBackend = backend
                lastMetrics = EngineMetrics()
                LoadResult(ok = true)
            }
            // state 복원은 워밍업 전에 한다: 저장된 seq 0 을 되살려 두면 워밍업과 첫 요청이
            // 그 KV 를 그대로 이어 쓴다. 파일이 없거나 비활성(ONDEVICE_LLM_STATE=0)이면 그냥 넘어간다.
            if (result.ok) {
                nativeMutex.withLock {
                    restoreStateLocked()
                    warmUpLocked()
                }
            }
            result
        }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        nativeMutex.withLock {
            activeHint?.close()
            activeHint = null
            val current = handle
            if (current != 0L) {
                saveStateLocked(current)
                LlamaNative.nativeUnload(current)
            }
            handle = 0L
            loadedModel = null
            lastMetrics = EngineMetrics()
        }
    }

    override fun generate(req: ChatRequest): Flow<TokenEvent> = callbackFlow {
        val activeHandle = handle
        if (activeHandle == 0L) {
            trySend(TokenEvent.Failed("engine_not_loaded", "load() has not succeeded; native handle is 0"))
            close()
            return@callbackFlow
        }

        val model = loadedModel
        if (model != null && req.model != model.id) {
            trySend(
                TokenEvent.Failed(
                    "model_mismatch",
                    "requested model ${req.model}, loaded model ${model.id}",
                ),
            )
            close()
            return@callbackFlow
        }

        if (req.messages.isEmpty()) {
            trySend(TokenEvent.Failed("invalid_request", "ChatRequest.messages is empty"))
            close()
            return@callbackFlow
        }

        // A3: temperature<=0 은 greedy. 그 밖의 값은 브리지가 샘플러 체인으로 처리한다.
        val temperature = (req.temperature ?: 0.0).let { if (it > 0.0) it else 0.0 }
        val topP = (req.topP ?: 1.0).coerceIn(0.0, 1.0)

        val prompt = applyChatTemplate(req.messages)
        if (prompt == null) {
            trySend(
                TokenEvent.Failed(
                    "chat_template_failed",
                    "the model's chat template could not be applied; " +
                        "nativeLastError='${lastErrorText()}'",
                ),
            )
            close()
            return@callbackFlow
        }
        val throttle = applyThermalThrottle(req)
        val maxTokens = throttle.request.maxTokens?.takeIf { it > 0 } ?: defaultMaxTokens

        val firstTokenNanos = AtomicLong(0L)
        var pieces = 0
        var prefillStartNanos = 0L
        // 네이티브 락을 쥔 채로 읽어 다른 요청이 덮어쓰기 전 값을 보관한다.
        var promptTokens = 0
        // §3: 브리지가 실제로 디코드한 완료 토큰 수(조각 수가 아니다).
        var completionTokens = 0
        // 브리지가 남긴 종료 이유 코드(0/1/2)와 프리픽스 캐시 재사용 토큰 수.
        var finishReason: String = FINISH_STOP
        var cacheHitTokens = 0
        // ADPF 힌트 세션. 네이티브 생성 스레드(= 지금 스레드)의 tid 로 만든다.
        var hint: TokenHintSession? = null

        // 조각 유실은 곧 응답 훼손이므로, 버퍼가 찼을 때는 네이티브 스레드를 잠깐 세워서라도 전달한다.
        val deliver: (TokenEvent) -> Unit = { event ->
            val result = trySend(event)
            if (result.isFailure) {
                runCatching { runBlocking { this@callbackFlow.send(event) } }
            }
        }

        val callback = TokenCallback { text ->
            // TTFT 는 첫 onToken 이 도착한 순간으로 잰다(prefill 시작 직전을 기점으로).
            firstTokenNanos.compareAndSet(0L, System.nanoTime())
            pieces += 1
            // ADPF: 방금 만든 토큰 1개의 실제 작업 시간을 보고한다(목표 38 ms/token).
            hint?.report()
            deliver(TokenEvent.Token(text))
        }

        val job = launch(Dispatchers.IO) {
            try {
                nativeMutex.withLock {
                    prefillStartNanos = System.nanoTime()
                    // 요청의 stop 목록을 네이티브 stop 채널(ONDEVICE_LLM_STOP_SEQ)로 넘긴다.
                    applyStopSequences(req.stop)
                    hint = openHintSession()
                    try {
                        LlamaNative.nativeGenerateStream(
                            activeHandle,
                            prompt,
                            maxTokens,
                            temperature.toFloat(),
                            topP.toFloat(),
                            callback,
                        )
                    } finally {
                        hint?.close()
                        hint = null
                        activeHint = null
                    }
                    promptTokens = lastPromptTokens()
                    completionTokens = lastCompletionTokens()
                    finishReason = finishReasonName(lastFinishReasonCode())
                    cacheHitTokens = lastCacheHitTokens()
                }
            } catch (t: Throwable) {
                if (t is CancellationException) throw t
                deliver(TokenEvent.Failed("native_call_failed", "${t::class.java.name}: ${t.message}"))
                close()
                return@launch
            }

            val endedNanos = System.nanoTime()
            val error = lastErrorText()
            val first = firstTokenNanos.get()
            val ttftMs = if (first == 0L) null else (first - prefillStartNanos) / 1_000_000L
            val decodeNanos = if (first == 0L) 0L else endedNanos - first
            val decodeTokPerSec = if (decodeNanos > 0L && pieces > 0) {
                pieces * 1_000_000_000.0 / decodeNanos
            } else {
                null
            }
            // prefillTokPerSec 는 prefill 구간 시간을 따로 재지 않아 null 이고, peakRssKb 는
            // M7 Telemetry 소관이다. null 은 "측정 불가"라는 뜻이다.
            lastMetrics = EngineMetrics(
                ttftMs = ttftMs,
                prefillTokPerSec = null,
                decodeTokPerSec = decodeTokPerSec,
                peakRssKb = null,
            )

            if (error.isEmpty()) {
                deliver(
                    TokenEvent.Done(
                        promptTokens = promptTokens,
                        completionTokens = completionTokens,
                        finishReason = finishReason,
                        cacheHitTokens = cacheHitTokens,
                    ),
                )
            } else {
                deliver(TokenEvent.Failed("native_error", error))
            }
            close()
        }

        awaitClose { job.cancel() }
    }

    /**
     * 스로틀 시험 훅. `debug.ondevice_llm.force_thermal` 이 0~6 이면 그 값을 유효 thermal 로 쓰고,
     * -1(기본)이면 무시한다. 실제 임계([ProcTelemetry.THERMAL_THROTTLE_THRESHOLD]=3)는 바꾸지 않는다.
     * 값은 `android.os.SystemProperties.getInt` reflection 으로 읽고, reflection 이 막히면
     * `System.getProperty` 로 대체한다. 둘 다 실패하면 -1(훅 꺼짐)이다.
     */
    private fun forcedThermalLevel(): Int {
        val raw = try {
            val cls = Class.forName("android.os.SystemProperties")
            val getInt = cls.getDeclaredMethod(
                "getInt",
                String::class.java,
                Int::class.javaPrimitiveType,
            )
            getInt.invoke(null, PROP_FORCE_THERMAL, -1) as? Int ?: -1
        } catch (t: Throwable) {
            try {
                System.getProperty(PROP_FORCE_THERMAL)?.trim()?.toIntOrNull() ?: -1
            } catch (t2: Throwable) {
                -1
            }
        }
        return if (raw in 0..6) raw else -1
    }

    /**
     * thermal_status 임계에 따라 요청의 max_tokens 를 조정한다.
     * - thermal >= [ProcTelemetry.THERMAL_THROTTLE_THRESHOLD]: 유효 max_tokens 를 256 이하로 낮춘다.
     * - thermal <= [ProcTelemetry.THERMAL_RESTORE_THRESHOLD]: 하향을 풀어 요청값(기본 512)으로 복원한다.
     * 하향이 실제로 일어난 경우에만 전후 값을 보관한다.
     */
    fun applyThermalThrottle(req: ChatRequest): ThermalThrottleDecision {
        val measured = appContext?.let { ProcTelemetry.currentThermalLevel(it) } ?: -1
        val forced = forcedThermalLevel()
        val level = if (forced >= 0) {
            Log.i(TAG, "force_thermal hook: forced=$forced measured=$measured")
            forced
        } else {
            measured
        }
        val requested = req.maxTokens?.takeIf { it > 0 } ?: defaultMaxTokens
        val after = if (ProcTelemetry.shouldThrottle(level) && requested > THERMAL_THROTTLED_MAX_TOKENS) {
            THERMAL_THROTTLED_MAX_TOKENS
        } else {
            requested
        }
        lastThermalLevel = level
        if (after != requested) {
            lastThrottleBefore = requested
            lastThrottleAfter = after
        } else if (ProcTelemetry.shouldRestore(level) && lastThrottleAfter < defaultMaxTokens) {
            // 복원: 하향 직전 요청값으로 되돌린다(요청값이 기본값이 아니면 그 값을 기록한다).
            lastThrottleBefore = lastThrottleAfter
            lastThrottleAfter = requested
        }
        val next = if (after != requested) req.copy(maxTokens = after) else req
        return ThermalThrottleDecision(next, level, requested, after)
    }

    /** 마지막 열 스로틀 판정의 (하향 전, 하향 후, thermal). 기록이 없으면 (512, 512, -1). */
    fun lastThermalThrottle(): Triple<Int, Int, Int> =
        Triple(lastThrottleBefore, lastThrottleAfter, lastThermalLevel)

    override fun metrics(): EngineMetrics = lastMetrics

    override fun capabilities(): Capabilities {
        val model = loadedModel
        return Capabilities(
            contextLength = if (model == null) 0 else nCtx,
            quantization = model?.quantization ?: "",
            backendKind = loadedBackend,
        )
    }

    /**
     * [ModelRef.id] 를 절대경로로도, [modelDir] 기준 파일명으로도 해석한다.
     * 어느 후보도 없으면 첫 후보를 돌려주어 오류 메시지에 실제로 시도한 경로가 남게 한다.
     */
    private fun resolveModelFile(model: ModelRef): File {
        val direct = File(model.id)
        val candidates = ArrayList<File>(5)
        if (direct.isAbsolute) {
            candidates += direct
        }
        candidates += File(modelDir, model.id)
        candidates += File(modelDir, model.displayName)
        candidates += File(modelDir, "${model.id}.gguf")
        candidates += File(modelDir, "${model.displayName}.gguf")
        return candidates.firstOrNull { it.isFile } ?: candidates[0]
    }

    /**
     * 모델 내장 채팅 템플릿으로 프롬프트를 만든다. 핸들이 없거나 적용이 실패하면 null.
     * 역할은 소문자로 정규화해 넘긴다(템플릿 감지가 소문자 역할 이름을 쓴다).
     */
    override fun applyChatTemplate(messages: List<ChatMessage>): String? {
        val activeHandle = handle
        if (activeHandle == 0L) {
            return null
        }
        if (messages.isEmpty()) {
            return null
        }
        val array = JSONArray()
        for (message in messages) {
            array.put(
                JSONObject()
                    .put("role", message.role.trim().lowercase(Locale.ROOT))
                    .put("content", message.content),
            )
        }
        return try {
            LlamaNative.nativeApplyChatTemplate(activeHandle, array.toString())
        } catch (t: Throwable) {
            Log.e(TAG, "nativeApplyChatTemplate failed: ${t::class.java.name}: ${t.message}", t)
            null
        }
    }

    /**
     * A4: 로드 직후 [WARMUP_MAX_TOKENS] 토큰 생성으로 모델/백엔드를 데운다. 서버 기동 전에 1회만 돌며,
     * 실패해도 로드를 실패로 만들지 않고 로그만 남긴다.
     */
    private fun warmUpLocked() {
        val activeHandle = handle
        if (activeHandle == 0L) {
            return
        }
        Log.i(TAG, "warmup start")
        var detail = ""
        try {
            val prompt = try {
                LlamaNative.nativeApplyChatTemplate(activeHandle, WARMUP_MESSAGES_JSON)
            } catch (t: Throwable) {
                null
            } ?: WARMUP_PROMPT
            var pieces = 0
            LlamaNative.nativeGenerateStream(
                activeHandle,
                prompt,
                WARMUP_MAX_TOKENS,
                WARMUP_TEMPERATURE,
                WARMUP_TOP_P,
                TokenCallback { pieces += 1 },
            )
            val error = lastErrorText()
            detail = if (error.isEmpty()) {
                "prompt_tokens=${lastPromptTokens()} completion_tokens=${lastCompletionTokens()} pieces=$pieces"
            } else {
                "error=$error"
            }
        } catch (t: Throwable) {
            detail = "error=${t::class.java.name}: ${t.message}"
        }
        Log.i(TAG, "warmup done $detail")
    }

    /** 브리지가 마지막 생성에서 센 프롬프트 토큰 수. 실패/미지원이면 0. */
    private fun lastPromptTokens(): Int = try {
        LlamaNative.nativeLastPromptTokens()
    } catch (t: Throwable) {
        0
    }

    /** 브리지가 마지막 생성에서 실제로 디코드한 완료 토큰 수. 실패/미지원이면 0. */
    private fun lastCompletionTokens(): Int = try {
        LlamaNative.nativeLastCompletionTokens()
    } catch (t: Throwable) {
        0
    }

    private fun lastErrorText(): String = try {
        LlamaNative.nativeLastError().orEmpty()
    } catch (t: Throwable) {
        "nativeLastError() failed: ${t::class.java.name}: ${t.message}"
    }

    /** 브리지 종료 이유 코드(0/1/2)를 API 문자열로 옮긴다. -1 은 생성 오류라 Done 으로 오지 않는다. */
    private fun finishReasonName(code: Int): String = when (code) {
        1 -> FINISH_LENGTH
        2 -> FINISH_STOP_SEQUENCE
        else -> FINISH_STOP
    }

    private fun lastFinishReasonCode(): Int = try {
        LlamaNative.nativeLastFinishReason()
    } catch (t: Throwable) {
        -1
    }

    private fun lastCacheHitTokens(): Int = try {
        LlamaNative.nativeLastCacheHitTokens()
    } catch (t: Throwable) {
        0
    }

    /**
     * state 파일 경로: `<filesDir 또는 modelDir>/state/seq0.bin`.
     *
     * 앱 컨텍스트가 있으면 앱 전용 `filesDir` 를 쓰고, 없으면(테스트 등) [modelDir] 을 쓴다.
     */
    private fun stateFilePath(): File =
        File(appContext?.filesDir ?: modelDir, STATE_RELATIVE_PATH)

    /**
     * `ONDEVICE_LLM_STATE`(기본 1) 플래그. `0`/`false`/`off`/`no` 이면 save·restore 를 건너뛴다.
     *
     * 브리지의 다른 튜닝 키와 같은 순서로 읽는다: 환경변수 > 시스템 프로퍼티(`debug.ondevice_llm.state`).
     * 둘 다 없으면 켜진 것으로 본다.
     */
    private fun isStateEnabled(): Boolean {
        val raw = try {
            Os.getenv(ENV_STATE) ?: System.getProperty(PROP_STATE)
        } catch (t: Throwable) {
            null
        } ?: return true
        val value = raw.trim().lowercase(Locale.ROOT)
        return !(value == "0" || value == "false" || value == "off" || value == "no")
    }

    /**
     * [load] 성공 직후, 워밍업 전에 seq 0 상태를 복원한다. 파일이 없거나 비활성이면 아무 것도 하지 않는다.
     * 실패는 로드 실패로 만들지 않고 로그만 남긴다(모델은 방금 로드되어 정상 동작한다).
     */
    private fun restoreStateLocked() {
        if (!isStateEnabled()) {
            Log.i(TAG, "state restore skipped: ONDEVICE_LLM_STATE=0")
            return
        }
        val path = stateFilePath()
        if (!path.isFile) {
            Log.i(TAG, "state restore skipped: no file path=$path")
            return
        }
        val restored = try {
            LlamaNative.nativeStateLoad(handle, path.absolutePath)
        } catch (t: Throwable) {
            Log.w(TAG, "state restore failed: ${t::class.java.name}: ${t.message}", t)
            return
        }
        if (restored > 0) {
            Log.i(TAG, "state restore tokens=$restored path=$path")
        } else {
            Log.w(TAG, "state restore tokens=0 path=$path")
        }
    }

    /**
     * [unload] 에서 핸들을 해제하기 전에 seq 0 상태를 저장한다.
     * 부모 디렉터리가 없으면 만들고, 실패는 해제를 막지 않고 로그만 남긴다.
     */
    private fun saveStateLocked(activeHandle: Long) {
        if (!isStateEnabled()) {
            Log.i(TAG, "state save skipped: ONDEVICE_LLM_STATE=0")
            return
        }
        val path = stateFilePath()
        val ok = try {
            path.parentFile?.mkdirs()
            LlamaNative.nativeStateSave(activeHandle, path.absolutePath)
        } catch (t: Throwable) {
            Log.w(TAG, "state save failed: ${t::class.java.name}: ${t.message}", t)
            false
        }
        if (ok) {
            Log.i(TAG, "state save ok=$ok path=$path")
        } else {
            Log.w(TAG, "state save ok=$ok path=$path")
        }
    }

    /**
     * 요청의 stop 목록을 네이티브 stop 키로 넘긴다.
     *
     * 브리지는 `ONDEVICE_LLM_STOP_SEQ`(환경변수 > 시스템 프로퍼티)를 쉼표로 나눠 stop 문자열로 쓴다
     * (`llm_bridge.cpp` `read_gen_tuning`). 요청마다 값이 달라지므로 프로세스 환경변수를 요청 단위로
     * 맞춘다: 목록이 있으면 설정, 없으면 지운다. 지우면 `adb shell setprop` 로 둔
     * `debug.ondevice_llm.stop_seq` 가 그대로 쓰인다(환경변수는 그 프로퍼티보다 우선이므로
     * 이전 요청의 값이 다음 요청으로 새지 않게 반드시 지운다).
     *
     * 한계(숨기지 않는다): stop 문자열 자체에 쉼표가 있으면 네이티브 파서가 둘로 나눈다.
     */
    private fun applyStopSequences(stop: List<String>?) {
        val joined = stop.orEmpty().map { it.trim() }.filter { it.isNotEmpty() }.joinToString(",")
        try {
            if (joined.isEmpty()) {
                Os.unsetenv(ENV_STOP_SEQ)
            } else {
                Os.setenv(ENV_STOP_SEQ, joined, true)
            }
            Log.i(TAG, "stop sequences: '$joined'")
        } catch (t: Throwable) {
            Log.e(TAG, "applyStopSequences failed: ${t::class.java.name}: ${t.message}", t)
        }
    }

    /** ADPF 힌트 세션을 만들고 엔진 필드에도 걸어 unload 에서 닫을 수 있게 한다. */
    private fun openHintSession(): TokenHintSession? {
        val created = TokenHintSession.create(hintManager)
        activeHint = created
        return created
    }

    /**
     * oom14b: HEXAGON partial offload. Resolution order env > system property >
     * default [HEXAGON_FULL_OFFLOAD_LAYERS] (99 = the pre-wave-2 behavior).
     * Negative values fall back to 99; values above 99 clamp to 99. CPU stays 0
     * and OPENCL stays 99, so only the HEXAGON branch is affected.
     */
    private fun hexagonGpuLayers(): Int {
        val raw = try {
            Os.getenv(ENV_HEX_GPU_LAYERS)?.takeIf { it.isNotBlank() }
        } catch (t: Throwable) {
            null
        } ?: systemPropertyString(PROP_HEX_GPU_LAYERS)
        val parsed = raw?.trim()?.toIntOrNull() ?: return HEXAGON_FULL_OFFLOAD_LAYERS
        if (parsed < 0) {
            return HEXAGON_FULL_OFFLOAD_LAYERS
        }
        return parsed.coerceAtMost(HEXAGON_FULL_OFFLOAD_LAYERS)
    }

    /** Reads an Android system property via reflection; null when unavailable. */
    private fun systemPropertyString(key: String): String? = try {
        val cls = Class.forName("android.os.SystemProperties")
        val get = cls.getDeclaredMethod("get", String::class.java)
        (get.invoke(null, key) as? String)?.takeIf { it.isNotBlank() }
    } catch (t: Throwable) {
        null
    }

    private companion object {
        const val TAG = "LlamaEngine"

        /** 브리지 기본값과 같다: `n_ctx <= 0` 이면 `min(n_ctx_train, 2048)`. */
        const val DEFAULT_CONTEXT_LENGTH = 2048

        /** oom14b: HEXAGON partial offload knob (default 99 = existing full offload). */
        private const val ENV_HEX_GPU_LAYERS = "ONDEVICE_LLM_HEX_GPU_LAYERS"
        private const val PROP_HEX_GPU_LAYERS = "debug.ondevice_llm.hex_gpu_layers"
        private const val HEXAGON_FULL_OFFLOAD_LAYERS = 99

        /** 요청 `max_tokens` 가 없을 때의 기본 완료 토큰 수(한 곳에서만 정한다). */
        const val DEFAULT_MAX_TOKENS = 512

        /** 열 스로틀 시 상한 max_tokens. */
        const val THERMAL_THROTTLED_MAX_TOKENS = 256

        /** 로드 직후 워밍업 생성 토큰 수(한 곳에서만 정한다). */
        private const val WARMUP_MAX_TOKENS = 5

        // 브리지 종료 이유(-1=오류, 0=stop, 1=length, 2=stop_sequence)를 옮긴 문자열.
        private const val FINISH_STOP = "stop"
        private const val FINISH_LENGTH = "length"
        private const val FINISH_STOP_SEQUENCE = "stop_sequence"

        /** 브리지가 stop 문자열 목록을 읽는 환경변수 이름(`llm_bridge.cpp`). */
        private const val ENV_STOP_SEQ = "ONDEVICE_LLM_STOP_SEQ"

        /** state save/restore on/off 플래그(기본 1=켜짐). 0 이면 양쪽을 건너뛴다. */
        private const val ENV_STATE = "ONDEVICE_LLM_STATE"
        private const val PROP_STATE = "debug.ondevice_llm.state"

        /** 스로틀 시험 훅: 0~6 이면 그 값을 thermal 로 강제, -1(기본)=무시. 실제 임계는 그대로 3. */
        private const val PROP_FORCE_THERMAL = "debug.ondevice_llm.force_thermal"

        /** state 파일 상대 경로: `<filesDir>/state/seq0.bin`. */
        private const val STATE_RELATIVE_PATH = "state/seq0.bin"

        /** A4 워밍업 프롬프트. 모델 내장 템플릿 적용이 실패하면 이 평문을 쓴다. */
        private const val WARMUP_PROMPT = "hello"
        private const val WARMUP_MESSAGES_JSON = "[{\"role\":\"user\",\"content\":\"hi\"}]"
        private const val WARMUP_TEMPERATURE = 0.0f
        private const val WARMUP_TOP_P = 1.0f
    }
}

/**
 * ADPF(Android Dynamic Performance Framework) 힌트 세션 1개.
 *
 * 네이티브 생성은 호출 스레드에서 블로킹으로 돌기 때문에, 세션은 `nativeGenerateStream` 을
 * 호출하기 직전에 그 스레드의 tid([Process.myTid])로 만든다. 토큰이 하나 나올 때마다 직전 토큰
 * 이후의 실제 작업 시간을 [reportActualWorkDuration] 으로 보고해 OS 가 CPU 주파수를 조정하게 한다.
 * 목표치는 [TARGET_NS_PER_TOKEN](38 ms/token)이다. 힌트를 쓸 수 없는 기기/환경에서는 [create] 가
 * null 을 돌려주고 엔진은 힌트 없이 그대로 동작한다(생성 결과는 바뀌지 않는다).
 */
private class TokenHintSession(
    private val session: PerformanceHintManager.Session,
) {
    private var lastReportNs: Long = System.nanoTime()

    /** 직전 보고 이후 경과 시간을 실제 작업 시간으로 보고한다. */
    fun report() {
        val now = System.nanoTime()
        val delta = now - lastReportNs
        lastReportNs = now
        if (delta > 0L) {
            try {
                session.reportActualWorkDuration(delta)
            } catch (t: Throwable) {
                Log.w(TAG, "ADPF report failed: ${t::class.java.name}: ${t.message}")
            }
        }
    }

    /** 세션을 닫는다. 두 번 불러도 안전하게 예외는 삼킨다. */
    fun close() {
        try {
            session.close()
        } catch (t: Throwable) {
            Log.w(TAG, "ADPF close failed: ${t::class.java.name}: ${t.message}")
        }
    }

    companion object {
        private const val TAG = "LlamaEngine"

        /** 목표 작업 시간: 38 ms/token. */
        const val TARGET_NS_PER_TOKEN = 38_000_000L

        /** 매니저가 없거나 세션 생성이 거부되면 null(힌트 없이 동작). */
        fun create(manager: PerformanceHintManager?): TokenHintSession? {
            if (manager == null) {
                return null
            }
            return try {
                val tid = Process.myTid()
                val session = manager.createHintSession(intArrayOf(tid), TARGET_NS_PER_TOKEN)
                    ?: return null
                TokenHintSession(session)
            } catch (t: Throwable) {
                Log.w(TAG, "ADPF hint session unavailable: ${t::class.java.name}: ${t.message}")
                null
            }
        }
    }
}
