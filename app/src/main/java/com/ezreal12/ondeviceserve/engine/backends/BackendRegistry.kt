package com.ezreal12.ondeviceserve.engine.backends

import android.util.Log
import com.ezreal12.ondeviceserve.engine.Backend
import com.ezreal12.ondeviceserve.engine.BackendKind
import com.ezreal12.ondeviceserve.engine.HEXAGON_DEVICE_NAME
import com.ezreal12.ondeviceserve.engine.LlamaNative
import com.ezreal12.ondeviceserve.engine.PrepareResult
import com.ezreal12.ondeviceserve.engine.ProbeResult
import java.io.File

/**
 * F6: 백엔드 가용성 probe + 배타 선택(D-12, R-a).
 *
 * - CPU 는 이 빌드에서 항상 사용 가능하다. 실제 로드/해제는 기존 경로
 *   ([com.ezreal12.ondeviceserve.engine.LlamaEngine.load]) 가 그대로 맡는다.
 * - OPENCL 은 `libggml-opencl.so` 가 APK 에 실려 있고 dlopen 이 되는지를 본다.
 *   현재 기본 빌드는 `ONDEVICE_OPENCL=OFF` 라 이 라이브러리가 없다(evidence/gpu/probe.md).
 * - HEXAGON 은 `libondevice_llm.so` 안의 ggml 장치 레지스트리를 직접 조회해 판정한다
 *   ([LlamaNative.nativeBackendDevices]). `dev=` 목록에 `HTP0` 이 있으면 등록된 것이다.
 *   장치 이름 근거는 ggml-hexagon.cpp:3823 이다(evidence/npu/backend-code.md).
 *
 * 실패해도 다른 백엔드로 조용히 넘어가지 않는다(R-a). 사유는 호출자가 화면과
 * `load_event`(logcat tag LLM)에 남긴다.
 */
class CpuBackend : Backend {

    override val kind: BackendKind = BackendKind.CPU

    override suspend fun probe(): ProbeResult = ProbeResult(available = true)

    /** 로드/언로드는 [com.ezreal12.ondeviceserve.engine.LlamaEngine] 이 수행한다. */
    override suspend fun prepare(): PrepareResult = PrepareResult(ready = true)
}

/** Adreno OpenCL 백엔드. APK 에 `libggml-opencl.so` 가 있는지와 dlopen 성공 여부만 본다. */
class OpenClBackend(private val nativeLibDir: File?) : Backend {

    override val kind: BackendKind = BackendKind.OPENCL

    override suspend fun probe(): ProbeResult {
        // extractNativeLibs=false builds keep the .so inside the APK, so nativeLibraryDir
        // may hold no regular file even when the library is packaged. The only reliable
        // check is the dynamic loader: success means it is packaged and dlopen-able.
        return try {
            System.loadLibrary("ggml-opencl")
            ProbeResult(available = true)
        } catch (t: UnsatisfiedLinkError) {
            val checked = nativeLibDir?.let { File(it, LIBRARY_NAME).absolutePath }
                ?: "<no nativeLibraryDir>"
            ProbeResult(
                available = false,
                reason = "$LIBRARY_NAME could not be loaded (checked nativeLibraryDir=$checked; " +
                    "the APK may still package it under lib/arm64-v8a): " +
                    "${t::class.java.name}: ${t.message}. No silent fallback to CPU (D-12).",
            )
        }
    }

    override suspend fun prepare(): PrepareResult {
        val probe = probe()
        return PrepareResult(ready = probe.available, reason = probe.reason)
    }


    private companion object {
        const val LIBRARY_NAME = "libggml-opencl.so"
    }
}

/**
 * Hexagon(HTP) 백엔드.
 *
 * 가용성은 추측이 아니라 프로세스 안 ggml 장치 레지스트리 스냅숏으로 판정한다:
 * `libondevice_llm.so` 의 [LlamaNative.nativeBackendDevices] 가 돌려주는 `dev=` 목록에
 * 장치 이름 `HTP0` 이 있으면 등록된 것이다(이름 근거: ggml-hexagon.cpp:3823).
 * 실패 사유는 항상 실제 레지스트리 문자열을 포함한다.
 */
class HexagonBackend : Backend {

    override val kind: BackendKind = BackendKind.HEXAGON

    override suspend fun probe(): ProbeResult {
        val snapshot = try {
            LlamaNative.nativeBackendDevices().orEmpty()
        } catch (t: UnsatisfiedLinkError) {
            return ProbeResult(
                available = false,
                reason = "nativeBackendDevices is missing from libondevice_llm.so, so HTP " +
                    "availability cannot be read from the ggml registry; the installed .so " +
                    "predates Hexagon device selection (rebuild required): " +
                    "${t::class.java.name}: ${t.message}. No silent fallback to CPU (D-12).",
            )
        } catch (t: Throwable) {
            return ProbeResult(
                available = false,
                reason = "nativeBackendDevices failed: ${t::class.java.name}: ${t.message}. " +
                    "No silent fallback to CPU (D-12).",
            )
        }
        val devices = deviceNames(snapshot)
        val htp = devices.firstOrNull { it.startsWith("HTP") }
        return if (htp == null) {
            ProbeResult(
                available = false,
                reason = "the ggml registry in libondevice_llm.so exposes no HTP device " +
                    "(expected '$HEXAGON_DEVICE_NAME', name source ggml-hexagon.cpp:3823); " +
                    "registry=[$snapshot]. The .so was built without a Hexagon backend linked in, " +
                    "so there is nothing to offload to. No silent fallback to CPU (D-12).",
            )
        } else {
            ProbeResult(
                available = true,
                reason = "ggml registry exposes Hexagon device '$htp' (registry=[$snapshot])",
            )
        }
    }

    override suspend fun prepare(): PrepareResult {
        val probe = probe()
        return PrepareResult(ready = probe.available, reason = probe.reason)
    }

    /** `reg=...;dev=CPU:CPU,HTP0:GPU` 에서 장치 이름만 뽑는다. */
    private fun deviceNames(snapshot: String): List<String> =
        snapshot.split(';')
            .firstOrNull { it.startsWith(DEV_PREFIX) }
            ?.removePrefix(DEV_PREFIX)
            ?.split(',')
            ?.map { it.substringBefore(':').trim() }
            ?.filter { it.isNotEmpty() }
            .orEmpty()

    private companion object {
        const val DEV_PREFIX = "dev="
    }
}

/** 세 백엔드를 한 곳에서 만든다. 선택은 언제나 하나다(D-12). */
object BackendRegistry {

    private const val TAG = "LLM"

    fun all(nativeLibDir: File?): List<Backend> = listOf(
        CpuBackend(),
        OpenClBackend(nativeLibDir),
        HexagonBackend(),
    )

    fun of(kind: BackendKind, nativeLibDir: File?): Backend = when (kind) {
        BackendKind.CPU -> CpuBackend()
        BackendKind.OPENCL -> OpenClBackend(nativeLibDir)
        BackendKind.HEXAGON -> HexagonBackend()
    }

    suspend fun probe(kind: BackendKind, nativeLibDir: File?): ProbeResult =
        of(kind, nativeLibDir).probe()

    /** 화면에 쓰는 이름. `BackendKind.name` 은 enum 이름이라 UI 에 그대로 쓰지 않는다. */
    fun label(kind: BackendKind): String = when (kind) {
        BackendKind.CPU -> "CPU"
        BackendKind.OPENCL -> "GPU (OpenCL)"
        BackendKind.HEXAGON -> "NPU (Hexagon)"
    }

    /**
     * `load_event` 1줄을 logcat 에 남기고 같은 문자열을 돌려준다.
     * 설계 §4-5: probe/로드 실패는 `load_event(result=fail, reason=...)` 로 남긴다.
     */
    fun loadEvent(kind: BackendKind, result: String, reason: String?): String {
        val line = "load_event result=$result backend=${kind.name}" +
            (reason?.takeIf { it.isNotBlank() }?.let { " reason=$it" } ?: "")
        if (result == "fail") {
            Log.e(TAG, line)
        } else {
            Log.i(TAG, line)
        }
        return line
    }
}
