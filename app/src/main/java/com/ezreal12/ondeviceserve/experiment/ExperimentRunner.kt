package com.ezreal12.ondeviceserve.experiment

import android.content.Context
import android.util.Log
import com.ezreal12.ondeviceserve.engine.ChatMessage
import com.ezreal12.ondeviceserve.engine.ChatRequest
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.engine.TokenEvent
import com.ezreal12.ondeviceserve.experiment.hooks.NoOpHook
import com.ezreal12.ondeviceserve.experiment.hooks.StopAtNewlineHook
import com.ezreal12.ondeviceserve.metrics.AppDb
import com.ezreal12.ondeviceserve.metrics.RequestRecord
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.withContext

/**
 * M6: 고정 프롬프트 3개 × variant 2개를 순차 실행하고 결과를 DB 에 남긴다.
 *
 * 각 실행은
 * 1. `experiment` 1행(id, axis, variant, note, started_at)을 만들고
 * 2. 생성이 끝나면 `request_log` 1행(exp_run_id = experiment.id)을 넣고
 * 3. `experiment_run(exp_id, request_id)` 로 두 행을 잇고
 * 4. `experiment.ended_at` 을 채운다.
 *
 * ttft/decode tok/s 는 [LlmEngine.metrics] 를 쓰지 않고 이 러너가 직접 잰다. 중단된 실행에서는
 * 엔진 지표가 갱신되지 않기 때문이다(엔진 루프는 끝까지 돌지만 수집자는 먼저 빠져나온다).
 *
 * 반환값은 화면에 그대로 붙일 수 있는 여러 줄 문자열이다.
 */
class ExperimentRunner(
    private val context: Context,
    private val engine: LlmEngine,
    private val modelId: String,
    private val backendLabel: String,
) {

    /** 수집자가 스스로 수집을 끝낼 때 던지는 신호. 밖으로 새지 않는다. */
    private class StopGeneration : RuntimeException()

    data class RunResult(
        val promptIndex: Int,
        val variantId: String,
        val requestId: String,
        val expId: String,
        val completionTokens: Int,
        val ttftMs: Long?,
        val decodeTokPerSec: Double?,
        val textLength: Int,
        val errorType: String?,
    )

    suspend fun runAll(progress: (String) -> Unit = {}): String = withContext(Dispatchers.IO) {
        val hooks = listOf(NoOpHook(), StopAtNewlineHook())
        val results = ArrayList<RunResult>(PROMPTS.size * hooks.size)
        var done = 0
        val total = PROMPTS.size * hooks.size

        for (hook in hooks) {
            for ((index, prompt) in PROMPTS.withIndex()) {
                val result = runOnce(prompt, index, hook)
                results.add(result)
                done += 1
                progress("실험 $done/$total  variant=${result.variantId} prompt#${index + 1}")
                Log.i(
                    TAG,
                    "EXP_RUN variant=${result.variantId} prompt=${index + 1}" +
                        " tokens=${result.completionTokens} ttftMs=${result.ttftMs}" +
                        " decodeTokPerSec=${result.decodeTokPerSec} chars=${result.textLength}" +
                        " error=${result.errorType ?: "-"} requestId=${result.requestId}",
                )
                if (result.errorType != null) {
                    // 실패를 성공으로 바꾸지 않는다. 남은 실행도 계속하되 사유를 그대로 보고한다.
                    Log.e(TAG, "EXP_RUN failed: prompt#${index + 1} ${result.errorType}")
                }
            }
        }

        val averages = AppDb(context).variantAverages()
        buildSummary(results, averages)
    }

    private suspend fun runOnce(prompt: String, index: Int, hook: ExperimentHook): RunResult {
        val db = AppDb(context)
        val startedAt = System.currentTimeMillis()
        val requestId = "exp-req-$startedAt-${hook.id}-$index"
        val expId = "exp-${hook.id}-$index-$startedAt"
        db.insertExperiment(expId, AXIS, hook.id, "prompt#${index + 1}", startedAt)

        val ctx = GenContext(requestId = requestId, modelId = modelId)
        val sb = StringBuilder()
        var firstTokenAt = 0L
        var pieces = 0
        var endedAt = 0L
        var errorType: String? = null

        hook.beforePrefill(ctx)
        try {
            engine.generate(
                ChatRequest(
                    model = modelId,
                    messages = listOf(ChatMessage(role = "user", content = prompt)),
                    maxTokens = MAX_TOKENS,
                ),
            ).collect { event ->
                when (event) {
                    is TokenEvent.Token -> {
                        if (firstTokenAt == 0L) {
                            firstTokenAt = System.currentTimeMillis()
                            hook.afterPrefill(ctx)
                        }
                        pieces += 1
                        sb.append(event.text)
                        if (hook.onTokenChunk(ctx, event.text)) {
                            throw StopGeneration()
                        }
                    }

                    is TokenEvent.Done -> {
                        endedAt = System.currentTimeMillis()
                    }

                    is TokenEvent.Failed -> {
                        errorType = "${event.errorType}: ${event.message}"
                        endedAt = System.currentTimeMillis()
                    }
                }
            }
        } catch (e: StopGeneration) {
            // 훅이 정한 중단 지점. 여기까지 받은 조각만 기록한다.
            endedAt = System.currentTimeMillis()
        } finally {
            hook.afterDecode(ctx)
        }
        if (endedAt == 0L) endedAt = System.currentTimeMillis()

        val ttftMs = if (firstTokenAt == 0L) null else firstTokenAt - startedAt
        val decodeMs = if (firstTokenAt == 0L) 0L else endedAt - firstTokenAt
        val decodeTokPerSec = if (decodeMs > 0L && pieces > 0) {
            pieces * 1_000.0 / decodeMs
        } else {
            null
        }

        db.insert(
            RequestRecord(
                id = requestId,
                startedAt = startedAt,
                firstTokenAt = firstTokenAt.takeIf { it > 0L },
                endedAt = endedAt,
                clientIp = "in-app",
                userAgent = "ExperimentRunner",
                modelId = modelId,
                backend = backendLabel,
                paramsJson = "{\"maxTokens\":$MAX_TOKENS,\"variant\":\"${hook.id}\",\"promptIndex\":$index}",
                promptText = prompt,
                responseText = sb.toString(),
                promptTokens = null,
                completionTokens = pieces,
                ttftMs = ttftMs,
                prefillTokPerSec = null,
                decodeTokPerSec = decodeTokPerSec,
                status = if (errorType == null) 200 else 500,
                errorType = errorType,
                expRunId = expId,
            ),
        )
        db.linkExperimentRun(expId, requestId)
        db.endExperiment(expId, endedAt)

        return RunResult(
            promptIndex = index,
            variantId = hook.id,
            requestId = requestId,
            expId = expId,
            completionTokens = pieces,
            ttftMs = ttftMs,
            decodeTokPerSec = decodeTokPerSec,
            textLength = sb.length,
            errorType = errorType,
        )
    }

    private fun buildSummary(
        results: List<RunResult>,
        averages: List<AppDb.VariantAverage>,
    ): String = buildString {
        val failures = results.count { it.errorType != null }
        append("실험 ").append(results.size).append("회 (실패 ").append(failures).append(")")
        append("\nDB: ").append(AppDb.dbFile(context).absolutePath)

        if (averages.isEmpty()) {
            append("\nDB 집계: 연결된 행 없음")
        } else {
            for (row in averages) {
                append("\n").append(row.variant)
                append("  n=").append(row.runs)
                append("  avgTTFT=").append(fmt(row.avgTtftMs, "ms", 1))
                append("  avgDecode=").append(fmt(row.avgDecodeTokPerSec, "tok/s", 2))
                append("  avgTokens=").append(fmt(row.avgCompletionTokens, "", 1))
            }
        }

        // 훅 차이가 실제로 생겼는지: variant 별 평균 completionTokens 를 나란히 보여준다.
        val noop = averages.firstOrNull { it.variant == "noop" }
        val stop = averages.firstOrNull { it.variant == "stop_at_newline" }
        if (noop?.avgCompletionTokens != null && stop?.avgCompletionTokens != null) {
            append("\n훅 차이(평균 completionTokens): noop=")
            append(fmt(noop.avgCompletionTokens, "", 1))
            append("  stop_at_newline=")
            append(fmt(stop.avgCompletionTokens, "", 1))
        }
        for (result in results) {
            if (result.errorType != null) {
                append("\n실패 prompt#").append(result.promptIndex + 1)
                append("  ").append(result.variantId)
                append("  ").append(result.errorType)
            }
        }
    }

    private fun fmt(value: Double?, unit: String, decimals: Int): String {
        if (value == null || value.isNaN()) return "측정 불가"
        val formatted = String.format(Locale.ROOT, "%.${decimals}f", value)
        return if (unit.isEmpty()) formatted else "$formatted$unit"
    }

    private companion object {
        const val TAG = "LLM"
        const val AXIS = "prompt_x_hook"
        const val MAX_TOKENS = 128

        /** 고정 프롬프트 3개. 첫 번째는 개행이 일찍 나오도록 목록 형태를 요청한다. */
        val PROMPTS = listOf(
            "다음 세 도시를 한 줄에 하나씩 쓰세요: 서울, 도쿄, 베이징.",
            "1부터 5까지 숫자를 한 줄에 하나씩 쓰세요.",
            "자기소개를 두 문장으로 해주세요.",
        )
    }
}
