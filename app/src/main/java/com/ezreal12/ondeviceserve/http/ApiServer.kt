package com.ezreal12.ondeviceserve.http

import android.util.Log
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.metrics.MetricsSink
import fi.iki.elonen.NanoHTTPD
import java.io.ByteArrayInputStream
import java.io.IOException
import java.util.Locale
import org.json.JSONArray
import org.json.JSONObject

/**
 * 앱 내부에서 실제 소켓을 여는 HTTP 서버. 기본 포트 8080.
 *
 * 노출 범위(R-d):
 * - `/` 는 웹 채팅 페이지(HTML)를 인증 없이 돌려준다(F9). 페이지는 `/health` 와
 *   `/v1/chat/completions` 만 호출하며, 관리·모델 교체 경로는 들어 있지 않다(D-07).
 * - `/health` 와 모든 `/v1/` 하위 경로는 서버가 바인딩한 모든 인터페이스(0.0.0.0)에서 응답한다.
 * - `/admin/` 과 `/metrics/` 하위 경로는 클라이언트 IP 가 loopback(127.0.0.0/8, ::1)일 때만
 *   처리한다. 그 외에는 경로 존재 여부를 숨기려고 일반 404 와 같은 응답을 준다.
 *
 * 인증:
 * - 모든 `/v1/` 하위 경로는 [ApiKeyAuth] 로 `Authorization: Bearer <config.json apiKey>` 를 검증한다.
 * - `/health` 는 인증 없이 상태만 돌려준다(웹 채팅이 읽어야 함).
 *
 * 응답 본문은 엔진 결과 또는 오류로만 만든다. 이 클래스에는 고정 답변/가짜 토큰이 없다.
 *
 * @param engine 활성 모델을 로드한 엔진.
 * @param metrics 요청 1건마다 record 를 호출할 저장소(구현은 별도 task 소관).
 * @param auth config.json apiKey 기반 Bearer 검증기.
 * @param activeModelId 현재 활성 모델 id 공급자. null 이면 활성 모델 없음.
 * @param engineLoaded 엔진 로드 여부 공급자. 기본값은 [LlmEngine.capabilities] 의
 *   contextLength > 0 (이 프로젝트의 [com.ezreal12.ondeviceserve.engine.LlamaEngine] 은
 *   미로드 시 0 을 돌려준다).
 */
class ApiServer(
    port: Int = DEFAULT_PORT,
    private val engine: LlmEngine,
    private val metrics: MetricsSink,
    private val auth: ApiKeyAuth,
    private val activeModelId: () -> String?,
    private val engineLoaded: () -> Boolean = { engine.capabilities().contextLength > 0 },
) : NanoHTTPD(port) {

    private val chatHandler = ChatHandler(engine, metrics, activeModelId, engineLoaded)

    /** 앱 전용(루프백) 응답 생성기. 경로 은닉은 이 클래스가 소유한다. */
    private val admin = AdminEndpoints(engine, metrics, auth, activeModelId, engineLoaded, port)

    /** 실제 서버를 시작한다. 포트 충돌 등 실패는 IOException 으로 호출자에게 그대로 올라간다. */
    fun startServer(daemon: Boolean = false) {
        start(SOCKET_READ_TIMEOUT, daemon)
    }

    fun stopServer() {
        stop()
    }

    override fun serve(session: IHTTPSession): Response {
        val path = normalizePath(session.uri)
        val method = session.method
        val clientIp = session.remoteIpAddress.orEmpty()
        val userAgent = session.headers["user-agent"]
        return try {
            when {
                path == "/" -> handleChatPage(method)
                path == "/health" -> handleHealth(method)
                path == "/v1" || path.startsWith("/v1/") -> handleV1(session, path, method, clientIp, userAgent)
                path == "/admin" || path.startsWith("/admin/") -> handleAdmin(path, method, clientIp)
                path == "/metrics" || path.startsWith("/metrics/") -> handleMetrics(path, method, clientIp)
                else -> jsonError(
                    Response.Status.NOT_FOUND,
                    "invalid_request_error",
                    "unsupported_endpoint",
                    null,
                    "no such endpoint: ${method.name} $path",
                )
            }
        } catch (e: ResponseException) {
            // NanoHTTPD 가 던지는 4xx(본문 초과, URI 초과 등)를 500 으로 감추지 않는다.
            jsonError(
                e.status,
                "invalid_request_error",
                "invalid_request",
                null,
                e.message ?: "malformed request",
            )
        } catch (e: IOException) {
            jsonError(
                Response.Status.INTERNAL_ERROR,
                "server_error",
                "io_error",
                null,
                "${e::class.java.name}: ${e.message}",
            )
        } catch (t: Throwable) {
            Log.e(TAG, "unhandled error for ${method.name} $path: ${t::class.java.name}: ${t.message}", t)
            jsonError(
                Response.Status.INTERNAL_ERROR,
                "server_error",
                "internal_error",
                null,
                "${t::class.java.name}: ${t.message}",
            )
        }
    }

    // ------------------------------------------------------------------ web page (F9)

    /**
     * 웹 채팅 페이지. `/` 하나만 HTML 로 응답하고 다른 메서드는 405 JSON 을 돌려준다.
     *
     * 본문 바이트 수를 직접 계산해 Content-Length 를 넘긴다. 한글 문구가 섞인 페이지를
     * 문자열 길이(chars)로 계산하면 바이트 수와 어긋나 응답이 잘릴 수 있다.
     */
    private fun handleChatPage(method: Method): Response {
        if (method != Method.GET) {
            return methodNotAllowed(method, "/")
        }
        val bytes = ChatPage.bytes()
        val response = newFixedLengthResponse(
            Response.Status.OK,
            HTML_MIME,
            ByteArrayInputStream(bytes),
            bytes.size.toLong(),
        )
        // 앱 재설치·페이지 수정 뒤 브라우저가 옛 페이지를 재사용하지 않게 한다.
        response.addHeader("Cache-Control", "no-store")
        return response
    }

    private fun handleHealth(method: Method): Response {
        if (method != Method.GET) {
            return methodNotAllowed(method, "/health")
        }
        val loaded = try {
            engineLoaded()
        } catch (t: Throwable) {
            Log.e(TAG, "engineLoaded() failed in /health: ${t::class.java.name}: ${t.message}", t)
            false
        }
        val backend = try {
            engine.capabilities().backendKind.name.lowercase(Locale.ROOT)
        } catch (t: Throwable) {
            Log.e(TAG, "capabilities() failed in /health: ${t::class.java.name}: ${t.message}", t)
            "unknown"
        }
        val model = try {
            activeModelId()
        } catch (t: Throwable) {
            Log.e(TAG, "activeModelId() failed in /health: ${t::class.java.name}: ${t.message}", t)
            null
        }
        val body = JSONObject()
            .put("status", if (loaded) "ok" else "not_ready")
            .put("model", model ?: JSONObject.NULL)
            .put("backend", backend)
            .toString()
        return newFixedLengthResponse(Response.Status.OK, JSON_MIME, body)
    }

    // ------------------------------------------------------------------ /v1

    private fun handleV1(
        session: IHTTPSession,
        path: String,
        method: Method,
        clientIp: String,
        userAgent: String?,
    ): Response {
        if (!auth.authorize(session.headers["authorization"])) {
            if (path == "/v1/chat/completions") {
                chatHandler.recordRejected(
                    clientIp = clientIp,
                    userAgent = userAgent,
                    modelId = null,
                    statusCode = Response.Status.UNAUTHORIZED.requestStatus,
                    errorType = "invalid_api_key",
                    paramsJson = "{}",
                    promptText = "",
                    startedAt = System.currentTimeMillis(),
                )
            }
            return jsonError(
                Response.Status.UNAUTHORIZED,
                "invalid_request_error",
                "invalid_api_key",
                null,
                "missing or invalid Authorization: Bearer <key>",
            )
        }

        return when (path) {
            "/v1/models" -> if (method == Method.GET) {
                modelsResponse()
            } else {
                methodNotAllowed(method, path)
            }

            "/v1/chat/completions" -> if (method == Method.POST) {
                chatHandler.handle(readBody(session), clientIp, userAgent)
            } else {
                methodNotAllowed(method, path)
            }

            else -> jsonError(
                Response.Status.NOT_FOUND,
                "invalid_request_error",
                "unsupported_endpoint",
                null,
                "unsupported endpoint: ${method.name} $path",
            )
        }
    }

    private fun modelsResponse(): Response {
        val model = try {
            activeModelId()
        } catch (t: Throwable) {
            Log.e(TAG, "activeModelId() failed in /v1/models: ${t::class.java.name}: ${t.message}", t)
            null
        }
        val data = JSONArray()
        if (!model.isNullOrEmpty()) {
            data.put(
                JSONObject()
                    .put("id", model)
                    .put("object", "model")
                    .put("created", System.currentTimeMillis() / 1000L)
                    .put("owned_by", "on-device"),
            )
        }
        val body = JSONObject()
            .put("object", "list")
            .put("data", data)
            .toString()
        return newFixedLengthResponse(Response.Status.OK, JSON_MIME, body)
    }

    // ------------------------------------------------------------------ /admin, /metrics

    /**
     * 관리 경로는 loopback 에서만 응답한다(R-d). LAN 클라이언트에는 경로 존재 자체를 숨긴다
     * ("no such endpoint", 일반 404 와 동일 본문). 루프백에서는 설계 §5-2 의 응답을 준다.
     */
    private fun handleAdmin(path: String, method: Method, clientIp: String): Response {
        if (!isLoopback(clientIp)) {
            return hiddenEndpoint(method, path)
        }
        return when (path) {
            "/admin/state" -> if (method == Method.GET) {
                jsonOk(admin.state())
            } else {
                methodNotAllowed(method, path)
            }

            else -> jsonError(
                Response.Status.NOT_FOUND,
                "invalid_request_error",
                "unsupported_endpoint",
                null,
                "no admin handler is registered: ${method.name} $path",
            )
        }
    }

    /** `/metrics` 하위 경로도 루프백 전용이다(설계 §5-3). LAN 에서는 /admin 과 같은 404 로 숨긴다. */
    private fun handleMetrics(path: String, method: Method, clientIp: String): Response {
        if (!isLoopback(clientIp)) {
            return hiddenEndpoint(method, path)
        }
        return when (path) {
            "/metrics/summary" -> if (method == Method.GET) {
                jsonOk(admin.metricsSummary())
            } else {
                methodNotAllowed(method, path)
            }

            else -> jsonError(
                Response.Status.NOT_FOUND,
                "invalid_request_error",
                "unsupported_endpoint",
                null,
                "no metrics handler is registered: ${method.name} $path",
            )
        }
    }

    /** 루프백이 아닌 클라이언트에게 경로 존재를 알리지 않는 404. 미등록 경로와 본문이 같다. */
    private fun hiddenEndpoint(method: Method, path: String): Response = jsonError(
        Response.Status.NOT_FOUND,
        "invalid_request_error",
        "unsupported_endpoint",
        null,
        "no such endpoint: ${method.name} $path",
    )

    // ------------------------------------------------------------------ body

    /**
     * 요청 본문을 읽는다.
     *
     * NanoHTTPD 2.3.1 의 [IHTTPSession.parseBody] 는 Content-Type 에 charset 이 없으면
     * `ContentType.getEncoding()` 의 기본값 `US-ASCII` 로 String 을 만든다. 그러면 UTF-8 한글
     * 한 글자의 3바이트가 각각 U+FFFD 로 바뀐다. JSON 은 UTF-8 이므로(RFC 8259) 본문 바이트를
     * 직접 읽어 UTF-8 로 디코드한다. 길이 상한은 Content-Length(바이트)로 미리 확인한다.
     */
    private fun readBody(session: IHTTPSession): String {
        val declared = session.headers["content-length"]?.toLongOrNull() ?: -1L
        if (declared > MAX_BODY_BYTES) {
            throw ResponseException(
                Response.Status.PAYLOAD_TOO_LARGE,
                "request body is $declared bytes; max is $MAX_BODY_BYTES",
            )
        }
        // Content-Length 가 없으면 NanoHTTPD 의 getBodySize() 도 0 을 돌려준다. 같은 동작을 유지한다.
        if (declared <= 0L) {
            val parsed = HashMap<String, String>()
            session.parseBody(parsed)
            return parsed["postData"].orEmpty()
        }
        val buffer = ByteArray(declared.toInt())
        val input = session.inputStream
        var read = 0
        while (read < buffer.size) {
            val n = input.read(buffer, read, buffer.size - read)
            if (n < 0) break
            read += n
        }
        return String(buffer, 0, read, Charsets.UTF_8)
    }

    private fun methodNotAllowed(method: Method, path: String): Response = jsonError(
        Response.Status.METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "method_not_allowed",
        null,
        "method ${method.name} is not allowed for $path",
    )

    /** 200 JSON. 관리 응답은 매 요청마다 실제 상태에서 새로 만든다(고정 JSON 아님). */
    private fun jsonOk(body: JSONObject): Response {
        val response = newFixedLengthResponse(Response.Status.OK, JSON_MIME, body.toString())
        // 관리 응답은 상태 스냅샷이므로 캐시를 금지한다.
        response.addHeader("Cache-Control", "no-store")
        return response
    }

    private fun normalizePath(uri: String?): String {
        val withoutQuery = (uri ?: "/").substringBefore('?')
        if (withoutQuery.isEmpty()) return "/"
        return if (withoutQuery.length > 1) withoutQuery.trimEnd('/') else withoutQuery
    }

    private fun isLoopback(ip: String): Boolean {
        val cleaned = ip
            .trim()
            .removePrefix("[")
            .removeSuffix("]")
            .substringBefore('%')
        if (cleaned.isEmpty()) return false
        if (cleaned.equals("localhost", ignoreCase = true)) return true
        if (cleaned == "::1" || cleaned == "0:0:0:0:0:0:0:1") return true
        // IPv4-mapped IPv6 형태(::ffff:127.0.0.1)
        val v4 = if (cleaned.startsWith("::ffff:", ignoreCase = true)) {
            cleaned.substring("::ffff:".length)
        } else {
            cleaned
        }
        return v4.startsWith("127.")
    }

    private companion object {
        const val TAG = "ApiServer"
        const val JSON_MIME = "application/json; charset=utf-8"
        const val HTML_MIME = "text/html; charset=utf-8"
        const val DEFAULT_PORT = 8080
        const val MAX_BODY_BYTES = 4L * 1024L * 1024L
    }
}
