package com.ezreal12.ondeviceserve.http

import android.util.Log
import com.ezreal12.ondeviceserve.engine.ChatMessage
import com.ezreal12.ondeviceserve.engine.ChatRequest
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.engine.TokenEvent
import com.ezreal12.ondeviceserve.metrics.MetricsSink
import com.ezreal12.ondeviceserve.metrics.RequestRecord
import fi.iki.elonen.NanoHTTPD
import java.io.IOException
import java.io.OutputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.Locale
import java.util.UUID
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject

/**
 * `/v1/chat/completions` 처리기.
 *
 * 원칙:
 * - 응답 본문은 전부 [LlmEngine.generate] 가 내보낸 토큰이거나, 그 실패 이벤트를 HTTP 오류로 옮긴 것이다.
 *   고정 문자열 응답/가짜 토큰은 없다.
 * - `temperature`/`top_p` 는 파싱해 `ChatRequest` 로 그대로 전달한다. 값이 0/1 이면 엔진이 greedy,
 *   아니면 샘플러 체인을 쓴다. 엔진이 거부하면 그 실패 이벤트를 400 으로 돌려준다(은폐 없음).
 * - 스트리밍은 HTTP 헤더를 먼저 보내야 하므로, 헤더 전송 뒤에 발생한 엔진 실패는
 *   SSE `data: {"error":...}` 로 알리고 `data: [DONE]` 으로 닫는다(HTTP 상태를 바꿀 수는 없다).
 * - 요청 1건마다 [MetricsSink.record] 를 호출한다. 기록 실패가 응답을 깨뜨리지는 않되, logcat 에 남긴다.
 */
class ChatHandler(
    private val engine: LlmEngine,
    private val metrics: MetricsSink,
    private val activeModelId: () -> String?,
    private val engineLoaded: () -> Boolean,
) {

    /**
     * 파싱·검증·엔진 호출·기록을 모두 수행하고 NanoHTTPD 응답을 돌려준다.
     * Bearer 인증은 [ApiServer] 가 먼저 끝낸 상태여야 한다.
     */
    fun handle(body: String, clientIp: String, userAgent: String?): NanoHTTPD.Response {
        val startedAt = System.currentTimeMillis()
        val outcome = ChatRequestParser.parse(body)
        if (outcome is ParseOutcome.Invalid) {
            val error = outcome.error
            record(
                startedAt = startedAt,
                clientIp = clientIp,
                userAgent = userAgent,
                modelId = null,
                status = error.status.requestStatus,
                errorType = error.code,
                paramsJson = rawParamsJson(body),
                promptText = "",
                responseText = null,
                promptTokens = null,
                completionTokens = null,
                firstTokenAt = null,
            )
            return jsonError(error)
        }

        val request = (outcome as ParseOutcome.Ok).request
        val activeModel = safeActiveModel()
        if (activeModel.isNullOrEmpty() || activeModel != request.model) {
            val error = ApiError(
                status = NanoHTTPD.Response.Status.NOT_FOUND,
                type = "invalid_request_error",
                code = "model_not_found",
                param = "model",
                message = if (activeModel.isNullOrEmpty()) {
                    "no model is active; requested model '${request.model}'"
                } else {
                    "requested model '${request.model}' but the active model is '$activeModel'"
                },
            )
            record(
                startedAt = startedAt,
                clientIp = clientIp,
                userAgent = userAgent,
                modelId = request.model,
                status = error.status.requestStatus,
                errorType = error.code,
                paramsJson = paramsJsonOf(request),
                promptText = promptTextOf(request),
                responseText = null,
                promptTokens = null,
                completionTokens = null,
                firstTokenAt = null,
            )
            return jsonError(error)
        }

        if (!safeEngineLoaded()) {
            val error = ApiError(
                status = NanoHTTPD.Response.Status.SERVICE_UNAVAILABLE,
                type = "service_unavailable_error",
                code = "engine_not_ready",
                param = null,
                message = "the active model '${request.model}' is not loaded; load it from the app before sending requests",
            )
            record(
                startedAt = startedAt,
                clientIp = clientIp,
                userAgent = userAgent,
                modelId = request.model,
                status = error.status.requestStatus,
                errorType = error.code,
                paramsJson = paramsJsonOf(request),
                promptText = promptTextOf(request),
                responseText = null,
                promptTokens = null,
                completionTokens = null,
                firstTokenAt = null,
            )
            return jsonError(error)
        }

        return if (request.stream) {
            streamResponse(request, clientIp, userAgent, startedAt)
        } else {
            singleResponse(request, clientIp, userAgent, startedAt)
        }
    }

    /**
     * 인증 실패처럼 본문 파싱 전에 끝난 `/v1/chat/completions` 요청도 `request_log` 에 남긴다.
     * 설계(U8 §1-6)는 400·404 를 요청 로그에 남기라고 하며, 401 도 같은 경로로 남긴다.
     */
    fun recordRejected(
        clientIp: String,
        userAgent: String?,
        modelId: String?,
        statusCode: Int,
        errorType: String,
        paramsJson: String,
        promptText: String,
        startedAt: Long,
    ) {
        record(
            startedAt = startedAt,
            clientIp = clientIp,
            userAgent = userAgent,
            modelId = modelId,
            status = statusCode,
            errorType = errorType,
            paramsJson = paramsJson,
            promptText = promptText,
            responseText = null,
            promptTokens = null,
            completionTokens = null,
            firstTokenAt = null,
        )
    }

    // ------------------------------------------------------------------ non-stream

    private fun singleResponse(
        request: ParsedChat,
        clientIp: String,
        userAgent: String?,
        startedAt: Long,
    ): NanoHTTPD.Response {
        val completionId = newCompletionId()
        val created = System.currentTimeMillis() / 1000L
        val collected = StringBuilder()
        var firstTokenAt: Long? = null
        var doneEvent: TokenEvent.Done? = null
        var failedEvent: TokenEvent.Failed? = null

        runBlocking {
            engine.generate(request.toEngineRequest()).collect { event ->
                when (event) {
                    is TokenEvent.Token -> {
                        if (firstTokenAt == null) {
                            firstTokenAt = System.currentTimeMillis()
                        }
                        collected.append(event.text)
                    }

                    is TokenEvent.Done -> doneEvent = event

                    is TokenEvent.Failed -> failedEvent = event
                }
            }
        }

        val failure = failedEvent
        if (failure != null) {
            val error = mapEngineFailure(failure)
            record(
                startedAt = startedAt,
                clientIp = clientIp,
                userAgent = userAgent,
                modelId = request.model,
                status = error.status.requestStatus,
                errorType = error.code,
                paramsJson = paramsJsonOf(request),
                promptText = promptTextOf(request),
                responseText = collected.toString().takeIf { it.isNotEmpty() },
                promptTokens = null,
                completionTokens = null,
                firstTokenAt = firstTokenAt,
            )
            return jsonError(error)
        }

        val done = doneEvent
        if (done == null) {
            val error = ApiError(
                status = NanoHTTPD.Response.Status.INTERNAL_ERROR,
                type = "server_error",
                code = "generation_failed",
                param = null,
                message = "the engine flow ended without a Done or Failed event; the response is incomplete",
            )
            record(
                startedAt = startedAt,
                clientIp = clientIp,
                userAgent = userAgent,
                modelId = request.model,
                status = error.status.requestStatus,
                errorType = error.code,
                paramsJson = paramsJsonOf(request),
                promptText = promptTextOf(request),
                responseText = collected.toString().takeIf { it.isNotEmpty() },
                promptTokens = null,
                completionTokens = null,
                firstTokenAt = firstTokenAt,
            )
            return jsonError(error)
        }

        // §3: total_tokens is prompt + completion, both measured (no estimate).
        val totalTokens = done.promptTokens + done.completionTokens
        val responseBody = JSONObject()
            .put("id", completionId)
            .put("object", "chat.completion")
            .put("created", created)
            .put("model", request.model)
            .put(
                "choices",
                JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put(
                            "message",
                            JSONObject()
                                .put("role", "assistant")
                                .put("content", collected.toString()),
                        )
                        .put("finish_reason", done.finishReason),
                ),
            )
            .put(
                "usage",
                JSONObject()
                    .put("prompt_tokens", done.promptTokens)
                    .put("completion_tokens", done.completionTokens)
                    .put("total_tokens", totalTokens)
                    .put(
                        "prompt_tokens_details",
                        JSONObject().put("cached_tokens", done.cacheHitTokens),
                    ),
            )

        record(
            startedAt = startedAt,
            clientIp = clientIp,
            userAgent = userAgent,
            modelId = request.model,
            status = NanoHTTPD.Response.Status.OK.requestStatus,
            errorType = null,
            paramsJson = paramsJsonOf(request),
            promptText = promptTextOf(request),
            responseText = collected.toString(),
            promptTokens = done.promptTokens,
            completionTokens = done.completionTokens,
            firstTokenAt = firstTokenAt,
            includeEngineMetrics = true,
        )

        return NanoHTTPD.newFixedLengthResponse(
            NanoHTTPD.Response.Status.OK,
            JSON_MIME,
            responseBody.toString(),
        )
    }

    // ------------------------------------------------------------------ streaming

    /**
     * `stream: true`.
     *
     * NanoHTTPD 는 응답 헤더를 먼저 보낸 뒤 body InputStream 을 소켓으로 복사한다. 그래서 body 는
     * [PipedOutputStream] 으로 흘려보내고, 생산 스레드는 엔진 Flow 를 수집하며 SSE 조각을 쓴다.
     * 클라이언트가 끊으면 NanoHTTPD 가 읽기 쪽을 닫고, 생산 스레드의 write 가 IOException 으로 깨어난다.
     */
    private fun streamResponse(
        request: ParsedChat,
        clientIp: String,
        userAgent: String?,
        startedAt: Long,
    ): NanoHTTPD.Response {
        val completionId = newCompletionId()
        val created = System.currentTimeMillis() / 1000L
        val pipeIn = PipedInputStream(SSE_PIPE_BUFFER)
        val pipeOut = PipedOutputStream(pipeIn)
        val producer = Thread(
            {
                produceSse(request, completionId, created, pipeOut, clientIp, userAgent, startedAt)
            },
            "api-sse-${completionId.takeLast(8)}",
        )
        producer.isDaemon = true
        producer.start()

        return NanoHTTPD.newChunkedResponse(
            NanoHTTPD.Response.Status.OK,
            SSE_MIME,
            pipeIn,
        ).apply {
            addHeader("Cache-Control", "no-cache")
            addHeader("X-Accel-Buffering", "no")
        }
    }

    private fun produceSse(
        request: ParsedChat,
        completionId: String,
        created: Long,
        out: OutputStream,
        clientIp: String,
        userAgent: String?,
        startedAt: Long,
    ) {
        val collected = StringBuilder()
        var firstTokenAt: Long? = null
        var promptTokens: Int? = null
        var completionTokens: Int? = null
        var finishSent = false
        var streamError: ApiError? = null
        var errorType: String? = null

        try {
            writeSse(out, roleChunk(completionId, created, request.model))
            runBlocking {
                engine.generate(request.toEngineRequest()).collect { event ->
                    when (event) {
                        is TokenEvent.Token -> {
                            if (firstTokenAt == null) {
                                firstTokenAt = System.currentTimeMillis()
                            }
                            collected.append(event.text)
                            writeSse(
                                out,
                                contentChunk(completionId, created, request.model, event.text),
                            )
                        }

                        is TokenEvent.Done -> {
                            promptTokens = event.promptTokens
                            completionTokens = event.completionTokens
                            writeSse(
                                out,
                                finishChunk(
                                    completionId,
                                    created,
                                    request.model,
                                    event.finishReason,
                                ),
                            )
                            if (request.includeUsage) {
                                writeSse(
                                    out,
                                    usageChunk(
                                        completionId,
                                        created,
                                        request.model,
                                        event.promptTokens,
                                        event.completionTokens,
                                        event.cacheHitTokens,
                                    ),
                                )
                            }
                            finishSent = true
                        }

                        is TokenEvent.Failed -> {
                            val error = mapEngineFailure(event)
                            streamError = error
                            errorType = error.code
                            writeSse(out, errorChunk(error))
                        }
                    }
                }
            }
            if (streamError == null && !finishSent) {
                streamError = ApiError(
                    status = NanoHTTPD.Response.Status.INTERNAL_ERROR,
                    type = "server_error",
                    code = "generation_failed",
                    param = null,
                    message = "the engine flow ended without a Done event; the stream is incomplete",
                )
                errorType = "generation_failed"
                writeSse(out, errorChunk(streamError))
            }
            writeSse(out, DONE_EVENT)
        } catch (t: Throwable) {
            if (t is IOException) {
                errorType = "client_disconnected"
            } else {
                errorType = "stream_failed"
                Log.e(TAG, "SSE producer failed: ${t::class.java.name}: ${t.message}", t)
            }
        } finally {
            try {
                out.flush()
            } catch (_: IOException) {
                // 클라이언트가 이미 끊겼다. 아래 record 는 그래도 남긴다.
            }
            try {
                out.close()
            } catch (_: IOException) {
                // 무시: 닫기 실패는 응답 내용을 바꾸지 않는다.
            }
            record(
                startedAt = startedAt,
                clientIp = clientIp,
                userAgent = userAgent,
                modelId = request.model,
                // 스트림은 헤더(200)를 먼저 보냈으므로 HTTP 상태는 200 이다. 중간 실패는 errorType 으로 남긴다.
                status = NanoHTTPD.Response.Status.OK.requestStatus,
                errorType = errorType,
                paramsJson = paramsJsonOf(request),
                promptText = promptTextOf(request),
                responseText = collected.toString(),
                promptTokens = promptTokens,
                completionTokens = completionTokens,
                firstTokenAt = firstTokenAt,
                includeEngineMetrics = finishSent,
            )
        }
    }

    private fun roleChunk(id: String, created: Long, model: String): String =
        sse(
            chunkJson(
                id = id,
                created = created,
                model = model,
                choices = JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put("delta", JSONObject().put("role", "assistant"))
                        .put("finish_reason", JSONObject.NULL),
                ),
            ),
        )

    private fun contentChunk(id: String, created: Long, model: String, text: String): String =
        sse(
            chunkJson(
                id = id,
                created = created,
                model = model,
                choices = JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put("delta", JSONObject().put("content", text))
                        .put("finish_reason", JSONObject.NULL),
                ),
            ),
        )

    private fun finishChunk(
        id: String,
        created: Long,
        model: String,
        finishReason: String,
    ): String =
        sse(
            chunkJson(
                id = id,
                created = created,
                model = model,
                choices = JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put("delta", JSONObject())
                        .put("finish_reason", finishReason),
                ),
            ),
        )

    private fun usageChunk(
        id: String,
        created: Long,
        model: String,
        promptTokens: Int,
        completionTokens: Int,
        cacheHitTokens: Int,
    ): String = chunkJson(
        id = id,
        created = created,
        model = model,
        choices = JSONArray(),
    ).let { chunk ->
        // chunkJson 이 만든 한 줄 JSON 을 JSONObject 로 다시 읽어 usage 필드를 추가한다.
        val root = JSONObject(chunk)
        root.put(
            "usage",
            JSONObject()
                .put("prompt_tokens", promptTokens)
                .put("completion_tokens", completionTokens)
                .put("total_tokens", promptTokens + completionTokens)
                .put(
                    "prompt_tokens_details",
                    JSONObject().put("cached_tokens", cacheHitTokens),
                ),
        )
        sse(root.toString())
    }

    private fun chunkJson(
        id: String,
        created: Long,
        model: String,
        choices: JSONArray,
    ): String = JSONObject()
        .put("id", id)
        .put("object", "chat.completion.chunk")
        .put("created", created)
        .put("model", model)
        .put("choices", choices)
        .toString()

    private fun errorChunk(error: ApiError): String = sse(errorJson(error))

    private fun writeSse(out: OutputStream, data: String) {
        out.write(data.toByteArray(Charsets.UTF_8))
        out.flush()
    }

    // ------------------------------------------------------------------ metrics

    private fun record(
        startedAt: Long,
        clientIp: String,
        userAgent: String?,
        modelId: String?,
        status: Int,
        errorType: String?,
        paramsJson: String,
        promptText: String,
        responseText: String?,
        promptTokens: Int?,
        completionTokens: Int?,
        firstTokenAt: Long?,
        includeEngineMetrics: Boolean = false,
    ) {
        val capabilities = try {
            engine.capabilities()
        } catch (t: Throwable) {
            Log.e(TAG, "capabilities() failed while recording: ${t::class.java.name}: ${t.message}", t)
            null
        }
        // 실패 응답(400/401/404/503)은 이전 성공 요청의 지표를 복사하지 않는다.
        // includeEngineMetrics=true 는 이번 요청의 생성이 끝나 Done 을 받은 경우에만 준다.
        val engineMetrics = if (includeEngineMetrics) {
            try {
                engine.metrics()
            } catch (t: Throwable) {
                Log.e(TAG, "metrics() failed while recording: ${t::class.java.name}: ${t.message}", t)
                null
            }
        } else {
            null
        }
        val rec = RequestRecord(
            id = "req-${UUID.randomUUID()}",
            startedAt = startedAt,
            firstTokenAt = firstTokenAt,
            endedAt = System.currentTimeMillis(),
            clientIp = clientIp,
            userAgent = userAgent,
            modelId = modelId ?: "unknown",
            backend = capabilities?.backendKind?.name ?: "UNKNOWN",
            paramsJson = paramsJson,
            promptText = promptText,
            responseText = responseText,
            promptTokens = promptTokens,
            completionTokens = completionTokens,
            ttftMs = engineMetrics?.ttftMs,
            prefillTokPerSec = engineMetrics?.prefillTokPerSec,
            decodeTokPerSec = engineMetrics?.decodeTokPerSec,
            status = status,
            errorType = errorType,
            expRunId = null,
        )
        try {
            runBlocking { metrics.record(rec) }
        } catch (t: Throwable) {
            // 기록 실패를 숨기지 않는다. 다만 이미 만든 HTTP 응답을 실패로 바꾸지는 않는다.
            Log.e(TAG, "MetricsSink.record failed: ${t::class.java.name}: ${t.message}", t)
        }
    }

    private fun safeActiveModel(): String? = try {
        activeModelId()
    } catch (t: Throwable) {
        Log.e(TAG, "activeModelId() failed: ${t::class.java.name}: ${t.message}", t)
        null
    }

    private fun safeEngineLoaded(): Boolean = try {
        engineLoaded()
    } catch (t: Throwable) {
        Log.e(TAG, "engineLoaded() failed: ${t::class.java.name}: ${t.message}", t)
        false
    }

    private fun mapEngineFailure(failure: TokenEvent.Failed): ApiError = when (failure.errorType) {
        "engine_not_loaded" -> ApiError(
            status = NanoHTTPD.Response.Status.SERVICE_UNAVAILABLE,
            type = "service_unavailable_error",
            code = "engine_not_ready",
            param = null,
            message = failure.message,
        )

        "model_mismatch" -> ApiError(
            status = NanoHTTPD.Response.Status.NOT_FOUND,
            type = "invalid_request_error",
            code = "model_not_found",
            param = "model",
            message = failure.message,
        )

        "invalid_request" -> ApiError(
            status = NanoHTTPD.Response.Status.BAD_REQUEST,
            type = "invalid_request_error",
            code = "invalid_value",
            param = null,
            message = failure.message,
        )

        "unsupported_sampling" -> ApiError(
            status = NanoHTTPD.Response.Status.BAD_REQUEST,
            type = "invalid_request_error",
            code = "unsupported_parameter",
            param = if (failure.message.contains("temperature")) "temperature" else "top_p",
            message = failure.message,
        )

        else -> ApiError(
            status = NanoHTTPD.Response.Status.INTERNAL_ERROR,
            type = "server_error",
            code = "generation_failed",
            param = null,
            message = "${failure.errorType}: ${failure.message}",
        )
    }

    private fun paramsJsonOf(request: ParsedChat): String = JSONObject()
        .put("temperature", request.temperature ?: JSONObject.NULL)
        .put("top_p", request.topP ?: JSONObject.NULL)
        .put("max_tokens", request.maxTokens ?: JSONObject.NULL)
        .put("stop", request.stop?.let { JSONArray(it) } ?: JSONObject.NULL)
        .put("stream", request.stream)
        .put("user", request.user ?: JSONObject.NULL)
        .toString()

    private fun promptTextOf(request: ParsedChat): String {
        // 기록용 프롬프트도 엔진이 실제로 쓰는 템플릿 결과를 남긴다.
        // 템플릿을 적용할 수 없으면(핸들 없음/미지원) 평문 전사로 되돌리고 로그를 남긴다.
        val templated = try {
            engine.applyChatTemplate(request.messages)
        } catch (t: Throwable) {
            Log.e(TAG, "applyChatTemplate failed while recording: ${t::class.java.name}: ${t.message}", t)
            null
        }
        if (templated != null) {
            return templated
        }
        return request.messages.joinToString("\n") { "${it.role}: ${it.content}" }
    }

    private fun rawParamsJson(body: String): String = JSONObject()
        .put("raw", body.take(MAX_RAW_BODY_CHARS))
        .toString()

    private fun newCompletionId(): String =
        "chatcmpl-${UUID.randomUUID().toString().replace("-", "")}"

    private companion object {
        const val TAG = "ApiServer"
        const val JSON_MIME = "application/json; charset=utf-8"
        const val SSE_MIME = "text/event-stream; charset=utf-8"
        const val SSE_PIPE_BUFFER = 64 * 1024
        const val MAX_RAW_BODY_CHARS = 4096
        const val DONE_EVENT = "data: [DONE]\n\n"
    }
}

// ---------------------------------------------------------------------- shared types

/** HTTP 오류 1건. 응답 본문은 OpenAI 오류 4필드(message/type/code/param)로 만든다. */
internal data class ApiError(
    val status: NanoHTTPD.Response.IStatus,
    val type: String,
    val code: String,
    val param: String?,
    val message: String,
)

/** NanoHTTPD 2.3.1 의 Status enum 에는 422 상수가 없어 직접 구현한다. */
private val STATUS_UNPROCESSABLE_ENTITY: NanoHTTPD.Response.IStatus = object : NanoHTTPD.Response.IStatus {
    override fun getRequestStatus(): Int = 422

    override fun getDescription(): String = "422 Unprocessable Entity"
}

/** 파싱 결과. */
internal sealed class ParseOutcome {
    data class Ok(val request: ParsedChat) : ParseOutcome()
    data class Invalid(val error: ApiError) : ParseOutcome()
}

/** 검증을 통과한 chat 요청. */
internal data class ParsedChat(
    val model: String,
    val messages: List<ChatMessage>,
    val temperature: Double?,
    val topP: Double?,
    val maxTokens: Int?,
    val stream: Boolean,
    val includeUsage: Boolean,
    /** `stop` 문자열/배열을 정규화한 목록. 없으면 null. */
    val stop: List<String>?,
    val user: String?,
) {
    /**
     * 엔진에는 항상 스트리밍으로 요청한다. HTTP 계층이 `stream=false` 면 이 Flow 를 끝까지 모아
     * 한 JSON 으로 만들고, `stream=true` 면 조각을 SSE 로 흘려보낸다.
     */
    fun toEngineRequest(): ChatRequest = ChatRequest(
        model = model,
        messages = messages,
        temperature = temperature,
        topP = topP,
        maxTokens = maxTokens,
        stream = true,
        stop = stop,
    )
}

/** JSON 요청 파서. 지원하지 않는 파라미터를 조용히 무시하지 않고 400 으로 거절한다(U8 §1-1). */
internal object ChatRequestParser {

    private val ALLOWED_ROLES = setOf("system", "user", "assistant")

    private val ALLOWED_TOP_LEVEL_KEYS = setOf(
        "model",
        "messages",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "stop",
        "n",
        "user",
    )

    private const val MAX_MESSAGES = 512

    private class Invalid(val error: ApiError) : Exception()

    fun parse(body: String): ParseOutcome {
        if (body.isBlank()) {
            return ParseOutcome.Invalid(
                invalidValue(null, "request body is empty; expected a JSON object"),
            )
        }
        val root = try {
            JSONObject(body)
        } catch (e: JSONException) {
            return ParseOutcome.Invalid(
                invalidValue(null, "request body is not valid JSON: ${e.message}"),
            )
        }
        return try {
            ParseOutcome.Ok(parseRoot(root))
        } catch (e: Invalid) {
            ParseOutcome.Invalid(e.error)
        }
    }

    private fun parseRoot(root: JSONObject): ParsedChat {
        for (key in root.keys()) {
            if (key !in ALLOWED_TOP_LEVEL_KEYS) {
                throw Invalid(
                    unsupported(
                        key,
                        "parameter '$key' is not supported by this server; supported parameters are " +
                            ALLOWED_TOP_LEVEL_KEYS.sorted().joinToString(", "),
                    ),
                )
            }
        }

        val modelValue = root.opt("model")
        if (modelValue !is String || modelValue.isBlank()) {
            throw Invalid(invalidValue("model", "'model' is required and must be a non-empty string"))
        }

        val messagesValue = root.opt("messages")
        if (messagesValue !is JSONArray) {
            throw Invalid(invalidValue("messages", "'messages' is required and must be an array"))
        }
        if (messagesValue.length() == 0) {
            throw Invalid(invalidValue("messages", "'messages' must contain at least one message"))
        }
        if (messagesValue.length() > MAX_MESSAGES) {
            throw Invalid(
                invalidValue("messages", "'messages' has ${messagesValue.length()} items; max is $MAX_MESSAGES"),
            )
        }
        val messages = ArrayList<ChatMessage>(messagesValue.length())
        for (index in 0 until messagesValue.length()) {
            messages += parseMessage(messagesValue.opt(index), index)
        }

        val stream = readOptionalBoolean(root, "stream", default = false)
        val includeUsage = parseStreamOptions(root, stream)
        val n = parseN(root)
        if (n != 1) {
            throw Invalid(unsupported("n", "'n'=$n is not supported; this server produces exactly one choice"))
        }

        val temperature = readOptionalDouble(root, "temperature", 0.0, 2.0)
        val topP = readOptionalDouble(root, "top_p", 0.0, 1.0)

        val maxCompletionTokens = readOptionalPositiveInt(root, "max_completion_tokens")
        val legacyMaxTokens = readOptionalPositiveInt(root, "max_tokens")
        val maxTokens = maxCompletionTokens ?: legacyMaxTokens

        val user = readOptionalString(root, "user")

        val stop = parseStop(root)

        return ParsedChat(
            model = modelValue,
            messages = messages,
            temperature = temperature,
            topP = topP,
            maxTokens = maxTokens,
            stream = stream,
            includeUsage = includeUsage,
            stop = stop,
            user = user,
        )
    }

    private fun parseMessage(value: Any?, index: Int): ChatMessage {
        if (value !is JSONObject) {
            throw Invalid(invalidValue("messages[$index]", "each message must be a JSON object"))
        }
        val roleValue = value.opt("role")
        if (roleValue !is String) {
            throw Invalid(invalidValue("messages[$index].role", "'role' must be a string"))
        }
        val role = roleValue.trim().lowercase(Locale.ROOT)
        if (role !in ALLOWED_ROLES) {
            throw Invalid(
                unsupported(
                    "messages[$index].role",
                    "role '$roleValue' is not supported; supported roles are ${ALLOWED_ROLES.joinToString(", ")}",
                ),
            )
        }
        val contentValue = value.opt("content")
        if (contentValue is JSONArray) {
            throw Invalid(
                unsupported(
                    "messages[$index].content",
                    "content-part arrays (image_url/input_audio) are not supported; send a plain text string",
                ),
            )
        }
        if (contentValue !is String) {
            throw Invalid(invalidValue("messages[$index].content", "'content' must be a text string"))
        }
        return ChatMessage(role = role, content = contentValue)
    }

    private fun parseStreamOptions(root: JSONObject, stream: Boolean): Boolean {
        val value = root.opt("stream_options")
        if (value == null || value == JSONObject.NULL) {
            return false
        }
        if (value !is JSONObject) {
            throw Invalid(invalidValue("stream_options", "'stream_options' must be an object"))
        }
        if (!stream) {
            throw Invalid(invalidValue("stream_options", "'stream_options' is only valid when 'stream' is true"))
        }
        var includeUsage = false
        for (key in value.keys()) {
            if (key != "include_usage") {
                throw Invalid(unsupported("stream_options.$key", "unsupported stream_options field '$key'"))
            }
            includeUsage = readOptionalBoolean(value, "include_usage", default = false)
        }
        return includeUsage
    }

    /**
     * OpenAI `stop`: 문자열 1개 또는 문자열 배열. 빈 문자열은 무시하고, 전부 비면 null(제한 없음).
     * 반환값은 [ParsedChat.stop] → [ChatRequest.stop] → 엔진의 네이티브 stop 키로 전달된다.
     */
    private fun parseStop(root: JSONObject): List<String>? {
        val value = root.opt("stop")
        if (value == null || value == JSONObject.NULL) {
            return null
        }
        if (value is String) {
            return normalizeStops(listOf(value))
        }
        if (value is JSONArray) {
            val items = ArrayList<String>(value.length())
            for (index in 0 until value.length()) {
                val item = value.opt(index)
                if (item !is String) {
                    throw Invalid(invalidValue("stop[$index]", "'stop' array items must be strings"))
                }
                items += item
            }
            return normalizeStops(items)
        }
        throw Invalid(invalidValue("stop", "'stop' must be a string or an array of strings"))
    }

    private fun normalizeStops(items: List<String>): List<String>? {
        val stops = items.map { it.trim() }.filter { it.isNotEmpty() }
        return stops.takeIf { it.isNotEmpty() }
    }

    private fun parseN(root: JSONObject): Int {
        val value = root.opt("n")
        if (value == null || value == JSONObject.NULL) {
            return 1
        }
        if (value !is Number) {
            throw Invalid(invalidValue("n", "'n' must be an integer"))
        }
        val asDouble = value.toDouble()
        if (asDouble != Math.floor(asDouble) || asDouble > Int.MAX_VALUE.toDouble()) {
            throw Invalid(invalidValue("n", "'n' must be an integer"))
        }
        return asDouble.toInt()
    }

    private fun readOptionalBoolean(source: JSONObject, key: String, default: Boolean): Boolean {
        val value = source.opt(key)
        if (value == null || value == JSONObject.NULL) {
            return default
        }
        if (value !is Boolean) {
            throw Invalid(invalidValue(key, "'$key' must be a boolean"))
        }
        return value
    }

    private fun readOptionalDouble(
        source: JSONObject,
        key: String,
        min: Double,
        max: Double,
    ): Double? {
        val value = source.opt(key)
        if (value == null || value == JSONObject.NULL) {
            return null
        }
        if (value !is Number) {
            throw Invalid(invalidValue(key, "'$key' must be a number"))
        }
        val number = value.toDouble()
        if (number.isNaN() || number.isInfinite() || number < min || number > max) {
            throw Invalid(invalidValue(key, "'$key' must be between $min and $max"))
        }
        return number
    }

    private fun readOptionalPositiveInt(source: JSONObject, key: String): Int? {
        val value = source.opt(key)
        if (value == null || value == JSONObject.NULL) {
            return null
        }
        if (value !is Number) {
            throw Invalid(invalidValue(key, "'$key' must be an integer"))
        }
        val number = value.toDouble()
        if (number != Math.floor(number) || number < 1.0 || number > Int.MAX_VALUE.toDouble()) {
            throw Invalid(invalidValue(key, "'$key' must be an integer >= 1"))
        }
        return number.toInt()
    }

    private fun readOptionalString(source: JSONObject, key: String): String? {
        val value = source.opt(key)
        if (value == null || value == JSONObject.NULL) {
            return null
        }
        if (value !is String) {
            throw Invalid(invalidValue(key, "'$key' must be a string"))
        }
        return value
    }

    private fun invalidValue(param: String?, message: String): ApiError = ApiError(
        status = NanoHTTPD.Response.Status.BAD_REQUEST,
        type = "invalid_request_error",
        code = "invalid_value",
        param = param,
        message = message,
    )

    private fun unsupported(param: String?, message: String): ApiError = ApiError(
        status = STATUS_UNPROCESSABLE_ENTITY,
        type = "invalid_request_error",
        code = "unsupported_parameter",
        param = param,
        message = message,
    )
}

// ---------------------------------------------------------------------- JSON helpers

internal fun errorJson(error: ApiError): String = JSONObject()
    .put(
        "error",
        JSONObject()
            .put("message", error.message)
            .put("type", error.type)
            .put("code", error.code)
            .put("param", error.param ?: JSONObject.NULL),
    )
    .toString()

internal fun jsonError(error: ApiError): NanoHTTPD.Response = jsonError(
    error.status,
    error.type,
    error.code,
    error.param,
    error.message,
)

internal fun jsonError(
    status: NanoHTTPD.Response.IStatus,
    type: String,
    code: String,
    param: String?,
    message: String,
): NanoHTTPD.Response = NanoHTTPD.newFixedLengthResponse(
    status,
    "application/json; charset=utf-8",
    errorJson(ApiError(status, type, code, param, message)),
)

internal fun sse(data: String): String = "data: $data\n\n"
