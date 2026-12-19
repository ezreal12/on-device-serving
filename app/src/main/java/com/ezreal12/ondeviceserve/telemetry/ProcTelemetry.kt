package com.ezreal12.ondeviceserve.telemetry

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.Process
import android.util.Log
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/**
 * F14: 무root 커널 텔레메트리 수집기.
 *
 * 항목 11개는 docs/10-android-llm/research/01-device-platform.md §C15 (45~61행) 의 순서를 그대로 쓴다.
 * 각 항목은 실제 `/proc`·`/sys` 읽기를 먼저 시도하고, 실패하면 공개 Android API 로 대체한다.
 * 대체도 실패하면 status=FAIL 로 남기고 예외 원문을 기록한다(성공으로 바꾸지 않는다).
 *
 * status 의미:
 * - OK       : `/proc`·`/sys` 읽기 성공
 * - FALLBACK : 읽기 실패 → 공개 API 값으로 대체
 * - FAIL     : 읽기 실패 + 공개 API 대체도 없거나 실패
 */
class ProcTelemetry(context: Context) : Telemetry {

    private val app: Context = context.applicationContext

    override suspend fun snapshot(): ResourceSnapshot =
        withContext(Dispatchers.IO) { collect(System.currentTimeMillis()) }

    /** 실제 수집 1회. IO 스레드에서 호출한다. */
    fun collect(sampledAt: Long): ResourceSnapshot {
        val battery = BatteryFields()
        val items = ArrayList<Item>(ITEM_COUNT)
        items += readMeminfo()
        items += readCpuinfo()
        items += readProcStat()
        items += readThermalZones()
        items += readPowerSupply(battery)
        items += readCpufreq()
        items += readGpuClock()
        items += readPerfEventParanoid()
        items += readUnprivilegedBpf()
        items += readSelinux()
        items += probeNnapiQnn()

        fillBatteryFallback(battery)
        val thermal = thermalStatus()
        val rss = readRss()

        val okCount = items.count { it.status == STATUS_OK }
        val fallbackCount = items.count { it.status == STATUS_FALLBACK }
        val failCount = items.count { it.status == STATUS_FAIL }

        val procJson = JSONObject().apply {
            put("schema", "resource_sample/1")
            put("sampled_at", sampledAt)
            put("summary", JSONObject().apply {
                put("items", items.size)
                put("ok", okCount)
                put("fallback", fallbackCount)
                put("fail", failCount)
            })
            put("items", JSONArray().apply { items.forEach { put(it.toJson()) } })
            put("battery_source", battery.source ?: JSONObject.NULL)
            put("rss", JSONObject().apply {
                put("rss_kb", rss.first ?: JSONObject.NULL)
                put("source", rss.second ?: JSONObject.NULL)
            })
        }.toString()

        Log.i(
            TAG,
            "resource_sample ok=$okCount fallback=$fallbackCount fail=$failCount " +
                items.joinToString(" ") { "${it.index}:${it.name}:${it.status}" },
        )

        return ResourceSnapshot(
            sampledAt = sampledAt,
            batteryPct = battery.pct,
            currentUa = battery.currentUa,
            tempC = battery.tempC,
            thermalStatus = thermal,
            rssKb = rss.first,
            procJson = procJson,
        )
    }

    // ------------------------------------------------------------ 11항목

    /** 1. /proc/meminfo — 대체: ActivityManager.MemoryInfo + getMemoryClass() */
    private fun readMeminfo(): Item {
        val item = Item(1, "/proc/meminfo")
        try {
            val text = File("/proc/meminfo").readText(Charsets.UTF_8)
            val total = valueOf(text, "MemTotal")
            val avail = valueOf(text, "MemAvailable")
            item.readOk(
                "MemTotal=$total MemAvailable=$avail\n" + nonBlankHead(text, 3),
            )
        } catch (t: Throwable) {
            item.readFailed(t)
        }
        if (item.status != STATUS_OK) {
            try {
                val am = app.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
                val info = ActivityManager.MemoryInfo()
                am.getMemoryInfo(info)
                item.fallback(
                    "ActivityManager.MemoryInfo",
                    "totalMem=${info.totalMem / 1024}kB availMem=${info.availMem / 1024}kB " +
                        "lowMemory=${info.lowMemory} memoryClass=${am.memoryClass}MB " +
                        "largeMemoryClass=${am.largeMemoryClass}MB",
                )
            } catch (t: Throwable) {
                item.fallbackFailed(t)
            }
        }
        return item
    }

    /** 2. /proc/cpuinfo — 대체: Build.SUPPORTED_ABIS + Runtime.availableProcessors() */
    private fun readCpuinfo(): Item {
        val item = Item(2, "/proc/cpuinfo")
        try {
            val text = File("/proc/cpuinfo").readText(Charsets.UTF_8)
            val processors = text.lineSequence().count { it.startsWith("processor") }
            val hardware = text.lineSequence().firstOrNull { it.startsWith("Hardware") }
                ?: text.lineSequence().firstOrNull { it.startsWith("model name") }
            item.readOk(
                "processors=$processors hardware=${hardware?.trim() ?: "-"}\n" +
                    nonBlankHead(text, 3),
            )
        } catch (t: Throwable) {
            item.readFailed(t)
        }
        if (item.status != STATUS_OK) {
            try {
                item.fallback(
                    "Build.SUPPORTED_ABIS + Runtime.availableProcessors()",
                    "abis=${Build.SUPPORTED_ABIS.joinToString(",")} " +
                        "availableProcessors=${Runtime.getRuntime().availableProcessors()}",
                )
            } catch (t: Throwable) {
                item.fallbackFailed(t)
            }
        }
        return item
    }

    /** 3. /proc/stat — 대체: Debug.threadCpuTimeNanos() */
    private fun readProcStat(): Item {
        val item = Item(3, "/proc/stat")
        try {
            val text = File("/proc/stat").readText(Charsets.UTF_8)
            item.readOk(
                nonBlankHead(text, 2).let { head ->
                    val total = text.lineSequence().firstOrNull { it.startsWith("cpu ") }
                    (total?.trim() ?: head).take(MAX_DETAIL)
                },
            )
        } catch (t: Throwable) {
            item.readFailed(t)
        }
        if (item.status != STATUS_OK) {
            try {
                val mainThread = Debug.threadCpuTimeNanos()
                item.fallback(
                    "Debug.threadCpuTimeNanos()",
                    "mainThreadCpuTimeNanos=$mainThread",
                )
            } catch (t: Throwable) {
                item.fallbackFailed(t)
            }
        }
        return item
    }

    /** 4. /sys/class/thermal — 대체: PowerManager.getCurrentThermalStatus()/getThermalHeadroom() */
    private fun readThermalZones(): Item {
        val item = Item(4, "/sys/class/thermal")
        try {
            val dir = File("/sys/class/thermal")
            val zones = dir.listFiles { f -> f.name.startsWith("thermal_zone") }
                ?.sortedBy { it.name }
                .orEmpty()
            if (zones.isEmpty()) {
                throw IllegalStateException("no thermal_zone* entries under ${dir.absolutePath} (list=${dir.list()?.size})")
            }
            val parts = ArrayList<String>()
            for (zone in zones) {
                val type = runCatching { File(zone, "type").readText().trim() }.getOrNull()
                val temp = runCatching { File(zone, "temp").readText().trim() }.getOrNull()
                parts += "${zone.name}(type=${type ?: "-"},temp=${temp ?: "-"})"
                if (parts.size >= MAX_ZONES) break
            }
            if (parts.all { it.contains("temp=-") }) {
                throw IllegalStateException("thermal_zone dir listed but every temp read failed: $parts")
            }
            item.readOk("zones=${zones.size} " + parts.joinToString(" "))
        } catch (t: Throwable) {
            item.readFailed(t)
        }
        if (item.status != STATUS_OK) {
            try {
                val pm = app.getSystemService(Context.POWER_SERVICE) as PowerManager
                val headroom: Float = runCatching { pm.getThermalHeadroom(THERMAL_FORECAST_SECONDS) }
                    .onFailure { t -> Log.w(TAG, "getThermalHeadroom failed: ${t.message}") }
                    .getOrDefault(Float.NaN)
                item.fallback(
                    "PowerManager.getCurrentThermalStatus()/getThermalHeadroom()",
                    "thermalStatus=${thermalStatusName(pm.currentThermalStatus)} " +
                        "headroom=${if (headroom.isNaN()) "unavailable" else headroom.toString()}",
                )
            } catch (t: Throwable) {
                item.fallbackFailed(t)
            }
        }
        return item
    }

    /** 5. /sys/class/power_supply — 대체: BatteryManager + ACTION_BATTERY_CHANGED */
    private fun readPowerSupply(battery: BatteryFields): Item {
        val item = Item(5, "/sys/class/power_supply")
        try {
            val dir = File("/sys/class/power_supply")
            val entries = dir.listFiles()?.sortedBy { it.name }.orEmpty()
            if (entries.isEmpty()) {
                throw IllegalStateException("no entries under ${dir.absolutePath}")
            }
            val parts = ArrayList<String>()
            for (entry in entries) {
                val capacity = runCatching { File(entry, "capacity").readText().trim() }.getOrNull()
                val temp = runCatching { File(entry, "temp").readText().trim() }.getOrNull()
                val current = runCatching { File(entry, "current_now").readText().trim() }.getOrNull()
                val status = runCatching { File(entry, "status").readText().trim() }.getOrNull()
                parts += "${entry.name}(cap=${capacity ?: "-"},temp=${temp ?: "-"}," +
                    "current_now=${current ?: "-"},status=${status ?: "-"})"
                if (entry.name == BATTERY_NODE) {
                    capacity?.toIntOrNull()?.let { battery.pct = it }
                    temp?.toDoubleOrNull()?.let { battery.tempC = it / 10.0 }
                    current?.toIntOrNull()?.let { battery.currentUa = it }
                }
            }
            if (battery.pct != null) battery.source = "power_supply"
            item.readOk(parts.joinToString(" ").take(MAX_DETAIL))
        } catch (t: Throwable) {
            item.readFailed(t)
        }
        if (item.status != STATUS_OK) {
            try {
                val bm = app.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
                val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
                val ua = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                item.fallback(
                    "BatteryManager (BATTERY_PROPERTY_CAPACITY/CURRENT_NOW)",
                    "capacity=$pct currentNowUa=$ua",
                )
            } catch (t: Throwable) {
                item.fallbackFailed(t)
            }
        }
        return item
    }

    /** 6. /sys/devices/system/cpu (거버너·주파수) — 공개 API 대체 없음(앱 수준 조절만) */
    private fun readCpufreq(): Item {
        val item = Item(6, "/sys/devices/system/cpu")
        try {
            val base = File("/sys/devices/system/cpu")
            val governor = File(base, "cpu0/cpufreq/scaling_governor").readText().trim()
            val cur = File(base, "cpu0/cpufreq/scaling_cur_freq").readText().trim()
            val maxFreq = File(base, "cpu0/cpufreq/cpuinfo_max_freq").readText().trim()
            val lastCpu = (Runtime.getRuntime().availableProcessors() - 1).coerceAtLeast(0)
            val lastCur = runCatching {
                File(base, "cpu$lastCpu/cpufreq/scaling_cur_freq").readText().trim()
            }.getOrNull()
            item.readOk(
                "cpu0: governor=$governor cur=$cur max=$maxFreq " +
                    "cpu$lastCpu: cur=${lastCur ?: "-"}",
            )
        } catch (t: Throwable) {
            item.readFailed(t)
            item.fallback("없음(무root 범위 밖) - 스레드 수/우선순위로 앱 수준 조절만", null)
        }
        return item
    }

    /** 7. GPU 주파수 노드 — 공개 API 대체 없음(외부 프로파일러) */
    private fun readGpuClock(): Item {
        val item = Item(7, "GPU 주파수 노드")
        val candidates = listOf(
            "/sys/class/kgsl/kgsl-3d0/gpuclk",
            "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq",
            "/sys/class/kgsl/kgsl-3d0/clock_mhz",
            "/sys/class/devfreq/3d00000.qcom,kgsl-3d0/cur_freq",
            "/sys/kernel/gpu/gpu_clock",
        )
        val errors = ArrayList<String>()
        for (path in candidates) {
            try {
                val text = File(path).readText().trim()
                item.readOk("$path=$text")
                return item
            } catch (t: Throwable) {
                errors += "$path -> ${t::class.java.simpleName}: ${t.message}"
            }
        }
        item.readFailed(
            IllegalStateException("all GPU clock candidates failed: " + errors.joinToString(" | ")),
        )
        item.fallback("없음(무root 범위 밖) - 외부 프로파일러(GPU Inspector/Streamline)", null)
        return item
    }

    /** 8. perf_event 제한값 — 대체: Debug.startMethodTracing()/Perfetto */
    private fun readPerfEventParanoid(): Item {
        val item = Item(8, "/proc/sys/kernel/perf_event_paranoid")
        try {
            item.readOk(File(PERF_EVENT_PARANOID).readText().trim())
        } catch (t: Throwable) {
            item.readFailed(t)
            item.fallback("Debug.startMethodTracing()/Perfetto", null)
        }
        return item
    }

    /** 9. eBPF 허용 범위 — 대체: statsd 수집 + 앱 자체 계측 */
    private fun readUnprivilegedBpf(): Item {
        val item = Item(9, "/proc/sys/kernel/unprivileged_bpf_disabled")
        try {
            item.readOk(File(UNPRIVILEGED_BPF_DISABLED).readText().trim())
        } catch (t: Throwable) {
            item.readFailed(t)
            item.fallback("커널 텔레메트리는 statsd, 앱은 자체 계측", null)
        }
        return item
    }

    /** 10. SELinux 정책 — 대체: 권한 있는 공개 API + logcat avc */
    private fun readSelinux(): Item {
        val item = Item(10, "SELinux 정책")
        val parts = ArrayList<String>()
        var any = false
        for (path in listOf(SELINUX_ENFORCE, SELINUX_CURRENT)) {
            try {
                parts += "$path=${File(path).readText().trim()}"
                any = true
            } catch (t: Throwable) {
                parts += "$path -> ${t::class.java.simpleName}: ${t.message}"
            }
        }
        if (any) {
            item.readOk(parts.joinToString(" "))
        } else {
            item.readFailed(IllegalStateException(parts.joinToString(" | ")))
            item.fallback("권한 있는 공개 API만 사용, 거부는 logcat avc 메시지로 확인", null)
        }
        return item
    }

    /** 11. NNAPI/QNN API 경로 — 파일이 아니라 API. 공개 API로 판정하고 라이브러리 존재를 함께 기록 */
    private fun probeNnapiQnn(): Item {
        val item = Item(11, "NNAPI/QNN API 경로")
        val libs = listOf(
            "/vendor/lib64/libneuralnetworks.so",
            "/system/lib64/libneuralnetworks.so",
            "/vendor/lib64/libQnnHtp.so",
            "/vendor/lib64/libQnnSystem.so",
        )
        val present = libs.filter { File(it).exists() }
        val missing = libs.filterNot { File(it).exists() }
        try {
            val shared = app.packageManager.systemSharedLibraryNames.orEmpty().toList()
            val nnapi = shared.any { it.contains("neuralnetwork", ignoreCase = true) }
            val detail = "sdkInt=${Build.VERSION.SDK_INT} nnapiSharedLib=$nnapi " +
                "libsPresent=${present.joinToString(",").ifEmpty { "-" }} " +
                "libsMissing=${missing.joinToString(",").ifEmpty { "-" }}"
            if (nnapi) {
                item.readOk(detail)
            } else {
                item.readFailed(IllegalStateException("NNAPI not in systemSharedLibraryNames: $detail"))
                item.fallback("QNN(Qualcomm AI Engine Direct) SDK + LiteRT/TFLite delegate", null)
            }
        } catch (t: Throwable) {
            item.readFailed(t)
            item.fallback("QNN SDK + LiteRT/TFLite delegate", null)
        }
        return item
    }

    // ------------------------------------------------------------ 보조 값

    private fun fillBatteryFallback(fields: BatteryFields) {
        if (fields.pct != null && fields.currentUa != null && fields.tempC != null) return
        try {
            val bm = app.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
            if (fields.pct == null) {
                val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
                if (pct >= 0) fields.pct = pct
            }
            if (fields.currentUa == null) {
                val ua = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                fields.currentUa = ua
            }
            if (fields.tempC == null) {
                val sticky = app.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                val tenths = sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
                if (tenths != null && tenths != Int.MIN_VALUE) fields.tempC = tenths / 10.0
            }
            if (fields.source == null) fields.source = "BatteryManager+ACTION_BATTERY_CHANGED"
            else fields.source = fields.source + "+BatteryManager"
        } catch (t: Throwable) {
            Log.e(TAG, "battery fallback failed: ${t::class.java.name}: ${t.message}", t)
        }
    }

    private fun thermalStatus(): String? = try {
        val pm = app.getSystemService(Context.POWER_SERVICE) as PowerManager
        thermalStatusName(pm.currentThermalStatus)
    } catch (t: Throwable) {
        Log.e(TAG, "currentThermalStatus failed: ${t::class.java.name}: ${t.message}")
        null
    }

    /** rssKb: /proc/self/status VmRSS 우선, 실패 시 ActivityManager.getProcessMemoryInfo(). */
    private fun readRss(): Pair<Long?, String?> {
        val fromProc = runCatching {
            val line = File("/proc/self/status").readLines()
                .firstOrNull { it.startsWith("VmRSS:") }
            line?.substringAfter("VmRSS:")?.trim()?.substringBefore(" ")?.toLongOrNull()
        }.getOrNull()
        if (fromProc != null) return fromProc to "/proc/self/status VmRSS"
        val fromApi = runCatching {
            val am = app.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            am.getProcessMemoryInfo(intArrayOf(Process.myPid())).firstOrNull()?.totalPss?.toLong()
        }.getOrNull()
        return fromApi to (if (fromApi != null) "ActivityManager.getProcessMemoryInfo().totalPss" else null)
    }

    private fun thermalStatusName(status: Int): String = when (status) {
        PowerManager.THERMAL_STATUS_NONE -> "NONE($status)"
        PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT($status)"
        PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE($status)"
        PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE($status)"
        PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL($status)"
        PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY($status)"
        PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN($status)"
        else -> "UNKNOWN($status)"
    }

    private fun valueOf(text: String, key: String): String? = text.lineSequence()
        .firstOrNull { it.startsWith("$key:") }
        ?.substringAfter(":")
        ?.trim()

    private fun nonBlankHead(text: String, count: Int): String = text.lineSequence()
        .filter { it.isNotBlank() }
        .take(count)
        .joinToString("\n")
        .take(MAX_DETAIL)

    // ------------------------------------------------------------ 데이터

    private class BatteryFields {
        var pct: Int? = null
        var currentUa: Int? = null
        var tempC: Double? = null
        var source: String? = null
    }

    private inner class Item(val index: Int, val name: String) {
        var status: String = STATUS_FAIL
            private set
        var detail: String? = null
            private set
        var error: String? = null
            private set
        var fallbackSource: String? = null
            private set
        var fallbackValue: String? = null
            private set
        var fallbackError: String? = null
            private set

        fun readOk(text: String) {
            status = STATUS_OK
            detail = cap(text)
        }

        fun readFailed(t: Throwable) {
            status = STATUS_FAIL
            error = describe(t)
        }

        fun fallback(source: String, value: String?) {
            fallbackSource = source
            fallbackValue = value?.let { cap(it) }
            // 공개 API 값이 있을 때만 FALLBACK. 없으면 FAIL 로 남기고 사유(source)만 기록한다.
            if (value != null) status = STATUS_FALLBACK
        }

        fun fallbackFailed(t: Throwable) {
            fallbackError = describe(t)
        }

        fun toJson(): JSONObject = JSONObject().apply {
            put("index", index)
            put("name", name)
            put("status", status)
            put("detail", detail ?: JSONObject.NULL)
            put("error", error ?: JSONObject.NULL)
            put("fallback_source", fallbackSource ?: JSONObject.NULL)
            put("fallback_value", fallbackValue ?: JSONObject.NULL)
            put("fallback_error", fallbackError ?: JSONObject.NULL)
        }
    }

    companion object {
        const val TAG = "LLM"

        /** 열 스로틀 임계값: thermal_status 가 이 값 이상이면 max_tokens 를 낮춘다. */
        const val THERMAL_THROTTLE_THRESHOLD = 3

        /** 열 스로틀 해제 임계값: thermal_status 가 이 값 이하이면 max_tokens 를 복원한다. */
        const val THERMAL_RESTORE_THRESHOLD = 1

        /**
         * 현재 thermal_status 레벨(PowerManager.THERMAL_STATUS_*).
         * 엔진·서비스가 같은 임계 판정을 쓰도록 노출한다. 읽기 실패 시 -1.
         */
        fun currentThermalLevel(context: Context): Int = try {
            val pm = context.applicationContext.getSystemService(Context.POWER_SERVICE) as PowerManager
            pm.currentThermalStatus
        } catch (t: Throwable) {
            Log.e(TAG, "currentThermalStatus failed: ${t::class.java.name}: ${t.message}")
            -1
        }

        /** thermal_status 가 스로틀 임계 이상인지. */
        fun shouldThrottle(level: Int): Boolean = level >= THERMAL_THROTTLE_THRESHOLD

        /** thermal_status 가 복원 임계 이하인지. -1(읽기 실패)은 복원 대상이 아니다. */
        fun shouldRestore(level: Int): Boolean = level in 0..THERMAL_RESTORE_THRESHOLD

        /**
         * Context 하나로 thermal 임계(3 이상) 판정을 끝낸다.
         * 엔진·서비스는 레벨을 따로 읽지 않고 이 함수만 호출하면 된다. 읽기 실패(-1)는 false.
         */
        fun isThermallyThrottled(context: Context): Boolean =
            shouldThrottle(currentThermalLevel(context))

        /**
         * Context 하나로 thermal 복원 임계(1 이하) 판정을 끝낸다.
         * [isThermallyThrottled] 의 대칭이며, 읽기 실패(-1)는 false.
         */
        fun isThermallyRestored(context: Context): Boolean =
            shouldRestore(currentThermalLevel(context))

        const val ITEM_COUNT = 11
        const val MAX_DETAIL = 600
        const val MAX_ZONES = 8

        const val STATUS_OK = "OK"
        const val STATUS_FALLBACK = "FALLBACK"
        const val STATUS_FAIL = "FAIL"

        const val BATTERY_NODE = "battery"
        const val PERF_EVENT_PARANOID = "/proc/sys/kernel/perf_event_paranoid"
        const val UNPRIVILEGED_BPF_DISABLED = "/proc/sys/kernel/unprivileged_bpf_disabled"
        const val SELINUX_ENFORCE = "/sys/fs/selinux/enforce"
        const val SELINUX_CURRENT = "/proc/self/attr/current"
        const val THERMAL_FORECAST_SECONDS = 10
    }
}

private fun cap(text: String): String =
    if (text.length <= 600) text else text.take(600) + "…(truncated)"

private fun describe(t: Throwable): String =
    t::class.java.name + ": " + (t.message ?: "<no message>")
