package com.ezreal12.ondeviceserve.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.util.Log
import com.ezreal12.ondeviceserve.MainActivity
import com.ezreal12.ondeviceserve.engine.BackendKind
import com.ezreal12.ondeviceserve.engine.Capabilities
import com.ezreal12.ondeviceserve.engine.ChatMessage
import com.ezreal12.ondeviceserve.engine.ChatRequest
import com.ezreal12.ondeviceserve.engine.EngineMetrics
import com.ezreal12.ondeviceserve.engine.LlamaEngine
import com.ezreal12.ondeviceserve.engine.LlmEngine
import com.ezreal12.ondeviceserve.engine.LoadResult
import com.ezreal12.ondeviceserve.engine.ModelRef
import com.ezreal12.ondeviceserve.engine.TokenEvent
import com.ezreal12.ondeviceserve.http.ApiKeyAuth
import com.ezreal12.ondeviceserve.http.ApiServer
import java.io.IOException
import kotlinx.coroutines.flow.Flow

/**
 * 로컬 LLM HTTP 서버를 유지하는 Foreground Service.
 *
 * - 타입은 `specialUse` 다. `dataSync` 는 시간 제한이 있고, `connectedDevice` 는 Bluetooth/USB/NFC
 *   연결이 필요하다. 이 서비스는 로컬 모델을 상주시켜 LAN 클라이언트 요청에 응답하므로 어느 것도 맞지 않는다
 *   (docs/11-llm-serving-app/research/platform/U3-fgs.md §5).
 * - [onCreate] 에서 알림 채널을 만들고 `startForeground(..., TYPE_SPECIAL_USE)` 를 즉시 호출한다.
 *   그 다음 [ServingRuntime] 의 엔진이 로드되어 있으면 [ApiServer] 를 시작한다. 엔진이 없으면 시작하지
 *   않고 사유를 [ServingRuntime.lastError] 에 남긴 뒤 스스로 정지한다.
 * - [onDestroy] 에서 서버를 멈추고 DB 커넥션을 닫는다.
 */
class ServingService : Service() {

    private var metricsSink: ExportingMetricsSink? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        // 문서 §4.3: startForegroundService 로 시작된 경우 타이머 안에 startForeground 를 불러야 한다.
        startForegroundWithType()
        // 요구: onCreate 에서 ApiServer 시작. 엔진 미로드면 시작 중지 + 사유.
        if (!startServerIfReady()) {
            stopSelf()
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForegroundWithType()
        startServerIfReady()
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        stopServing()
        super.onDestroy()
    }

    // ------------------------------------------------------------------ server

    private fun startServerIfReady(): Boolean {
        if (ServingRuntime.running && ServingRuntime.server != null) {
            return true
        }
        val engine = ServingRuntime.engineOrNull()
        if (engine == null || !ServingRuntime.isEngineLoaded()) {
            val reason = "engine is not loaded; load the model in the app before starting the server"
            ServingRuntime.lastError = reason
            ServingRuntime.running = false
            Log.w(TAG, reason)
            ServingRuntime.markServingFailed(this, ServingRuntime.activeModelId, ServingRuntime.selectedBackend.name, reason)
            return false
        }
        val throttledEngine = ThermalThrottleEngine(engine)

        val apiKey = ServingRuntime.ensureApiKey(this)
        Log.i(TAG, "apiKey ready (length=${apiKey.length})")

        val metrics = metricsSink ?: ExportingMetricsSink(this).also { metricsSink = it }
        ServingRuntime.metrics = metrics

        val server = ApiServer(
            port = ServingRuntime.PORT,
            engine = throttledEngine,
            metrics = metrics,
            auth = ApiKeyAuth(ServingRuntime.configFile(this)),
            activeModelId = { ServingRuntime.activeModelId },
            engineLoaded = { ServingRuntime.isEngineLoaded() },
        )

        return try {
            server.startServer(daemon = false)
            ServingRuntime.server = server
            ServingRuntime.running = true
            ServingRuntime.lastError = null
            ServingRuntime.lastStartAt = System.currentTimeMillis()
            ServingRuntime.markServingStarted(this, ServingRuntime.activeModelId, ServingRuntime.selectedBackend.name)
            Log.i(
                TAG,
                "serving started on 0.0.0.0:${ServingRuntime.PORT} activeModel=${ServingRuntime.activeModelId}",
            )
            true
        } catch (e: IOException) {
            val reason = "failed to bind port ${ServingRuntime.PORT}: ${e::class.java.name}: ${e.message}"
            ServingRuntime.lastError = reason
            ServingRuntime.running = false
            Log.e(TAG, reason, e)
            runCatching { server.stopServer() }
            ServingRuntime.markServingFailed(this, ServingRuntime.activeModelId, ServingRuntime.selectedBackend.name, reason)
            false
        }
    }

    private fun stopServing() {
        val server = ServingRuntime.server
        ServingRuntime.server = null
        ServingRuntime.running = false
        ServingRuntime.markServingStopped(this, ServingRuntime.activeModelId, ServingRuntime.selectedBackend.name)
        if (server != null) {
            try {
                server.stopServer()
                Log.i(TAG, "serving stopped")
            } catch (t: Throwable) {
                Log.e(TAG, "server.stopServer failed: ${t::class.java.name}: ${t.message}", t)
            }
        }
        metricsSink?.close()
        metricsSink = null
        ServingRuntime.metrics = null
        ServingRuntime.closeLifecycleDb()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    // ------------------------------------------------------------------ notification

    private fun createNotificationChannel() {
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (manager.getNotificationChannel(CHANNEL_ID) == null) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "On-Device Serving",
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = "Keeps the local LLM HTTP server running"
                setShowBadge(false)
            }
            manager.createNotificationChannel(channel)
        }
    }

    private fun startForegroundWithType() {
        startForeground(
            NOTIFICATION_ID,
            buildNotification(),
            ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE,
        )
    }

    private fun buildNotification(): Notification {
        val contentIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
        )
        return Notification.Builder(this, CHANNEL_ID)
            .setContentTitle("On-Device Serving")
            .setContentText("Local LLM API server listening on port ${ServingRuntime.PORT}")
            .setSmallIcon(android.R.drawable.stat_sys_upload)
            .setContentIntent(contentIntent)
            .setOngoing(true)
            .build()
    }

    companion object {
        private const val TAG = "ServingService"
        private const val CHANNEL_ID = "ondevice_serving"
        private const val NOTIFICATION_ID = 4211

        const val ACTION_START = "com.ezreal12.ondeviceserve.action.START_SERVER"
        const val ACTION_STOP = "com.ezreal12.ondeviceserve.action.STOP_SERVER"

        /** Activity 에서 서버를 시작한다. Foreground Service 로 띄운다. */
        fun start(context: Context) {
            val intent = Intent(context, ServingService::class.java).setAction(ACTION_START)
            runCatching {
                ServingRuntime.beginOutage(context, System.currentTimeMillis(), ServingRuntime.activeModelId, ServingRuntime.selectedBackend.name)
            }.onFailure {
                Log.e(TAG, "beginOutage failed: ${it::class.java.name}: ${it.message}", it)
            }
            context.startForegroundService(intent)
        }

        /** Activity 에서 서버를 정지한다. 서비스 onDestroy 가 서버를 닫는다. */
        fun stop(context: Context) {
            context.stopService(Intent(context, ServingService::class.java).setAction(ACTION_STOP))
        }
    }
}

/**
 * 열 스로틀 래퍼. 요청마다 [LlamaEngine.applyThermalThrottle] 로 max_tokens 를 조정하고,
 * 하향이 적용되면 로그 1줄을 남긴 뒤 조정된 요청을 엔진에 전달한다.
 * 엔진이 [LlamaEngine] 이 아니면 아무 것도 바꾸지 않고 그대로 위임한다.
 */
private class ThermalThrottleEngine(
    private val delegate: LlmEngine,
) : LlmEngine {

    override suspend fun load(model: ModelRef, backend: BackendKind): LoadResult =
        delegate.load(model, backend)

    override suspend fun unload() = delegate.unload()

    override fun generate(req: ChatRequest): Flow<TokenEvent> {
        val engine = delegate as? LlamaEngine ?: return delegate.generate(req)
        val decision = engine.applyThermalThrottle(req)
        if (decision.applied) {
            Log.i(
                THROTTLE_LOG_TAG,
                "throttle applied: max_tokens ${decision.beforeMaxTokens}->${decision.afterMaxTokens} thermal=${decision.thermalLevel}",
            )
        }
        // 하향 판정이 반영된(max_tokens 가 낮아진) 요청을 그대로 엔진에 전달한다.
        val throttledRequest = decision.request
        return delegate.generate(throttledRequest)
    }

    override fun metrics(): EngineMetrics = delegate.metrics()

    override fun capabilities(): Capabilities = delegate.capabilities()

    override fun applyChatTemplate(messages: List<ChatMessage>): String? =
        delegate.applyChatTemplate(messages)
}

private const val THROTTLE_LOG_TAG = "ServingService"
