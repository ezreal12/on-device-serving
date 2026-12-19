package com.ezreal12.ondeviceserve.engine

/**
 * `libondevice_llm.so` JNI 선언.
 *
 * 이름과 인자 순서는 `app/src/main/cpp/jni/llm_bridge.cpp` 의 export 그대로다(추측 금지):
 *  - `Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLoadModel(JNIEnv*, jobject, jstring path, jint n_ctx, jint n_threads, jint n_gpu_layers)` -> `jlong`
 *  - `Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeGenerateStream(JNIEnv*, jobject, jlong handle_ptr, jstring prompt, jint max_tokens, jfloat temperature, jfloat top_p, jobject callback)` -> `void`
 *  - `Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeUnload(JNIEnv*, jobject, jlong handle_ptr)` -> `void`
 *  - `Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastError(JNIEnv*, jobject)` -> `jstring`
 *  - `Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeStateSave(JNIEnv*, jobject, jlong handle_ptr, jstring path)` -> `jboolean`
 *  - `Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeStateLoad(JNIEnv*, jobject, jlong handle_ptr, jstring path)` -> `jint`
 *
 * 브리지는 콜백 객체에서 `onToken` 을 `("onToken", "(Ljava/lang/String;)V")` 로 찾는다
 * (`llm_bridge.cpp`, `GetMethodID(callback_class, "onToken", "(Ljava/lang/String;)V")`).
 * 그래서 [TokenCallback] 은 `void onToken(String)` 하나만 가진 인터페이스여야 한다.
 *
 * 라이브러리 이름은 CMake 타깃 `ondevice_llm` (`add_library(ondevice_llm SHARED jni/llm_bridge.cpp)`)과 같다.
 */
object LlamaNative {
    /**
     * 브리지 기본 스레드 수. 호출자가 nativeLoadModel/nativeLoadModelOnDevice 의 nThreads 로 덮어쓸 수 있다.
     * Round 3: 리버트 라운드2 변인과 무관하게 6 을 유지한다(-O3 단독 효과 측정용).
     */
    const val DEFAULT_N_THREADS = 6

    init {
        System.loadLibrary("ondevice_llm")
    }

    /**
     * 모델을 로드하고 네이티브 핸들을 돌려준다.
     *
     * 실패하면 `0` 을 돌려주고 사유는 [nativeLastError] 에 남는다.
     * `nCtx <= 0` 이면 브리지가 `min(n_ctx_train, 2048)` 로 정한다. `nThreads <= 0` 이면 [DEFAULT_N_THREADS](6) 를 쓰고, 실제 적용 값은 브리지 로드 로그(`nativeLoadModel: loaded ... n_threads=`)에 남는다.
     * `nGpuLayers` 는 llama.cpp `n_gpu_layers` 다: CPU 는 0, OpenCL 은 99(전 레이어).
     * 음수면 브리지 빌드 기본값을 쓴다.
     *
     * w3 주입 지점: `nCtx`/`nThreads` 와 별개로 아래 키가 로드 시점에 읽힌다.
     * 우선순위는 env > 시스템 프로퍼티 > 위 인자 > 브리지 기본값이며, 아무것도
     * 설정하지 않으면 동작은 예전과 같다(F16 KV, FA=AUTO, n_ubatch=n_batch, n_threads=6).
     *  - KV Q8: `ONDEVICE_LLM_KV_Q8` / `debug.ondevice_llm.kv_q8` (1|true)
     *  - n_ctx: `ONDEVICE_LLM_N_CTX` / `debug.ondevice_llm.n_ctx` (>0)
     *  - n_ubatch: `ONDEVICE_LLM_N_UBATCH` / `debug.ondevice_llm.n_ubatch` (>0)
     *  - n_threads: `ONDEVICE_LLM_N_THREADS` / `debug.ondevice_llm.n_threads` (>0)
     *  - FA: `ONDEVICE_LLM_FA` / `debug.ondevice_llm.fa` (auto|on|off)
     * 프로퍼티는 `adb shell setprop debug.ondevice_llm.n_ctx 4096` 로 재설치 없이 지정한다.
     * 적용값은 로드 로그 `nativeLoadModel: tuning kv_k=... FA=...` 한 줄로 확인한다.
     */
    external fun nativeLoadModel(path: String, nCtx: Int, nThreads: Int, nGpuLayers: Int): Long

    /**
     * [nativeLoadModel] 과 같은 로드지만 offload 장치를 이름으로 지정한다.
     *
     * `deviceName` 은 ggml 장치 레지스트리의 이름이다(Hexagon 이면 "HTP0"). 브리지는
     * `llama_model_params.devices`(llama.h:333, NULL 종료 배열)에 그 장치만 넣고 로드한다.
     * 이름이 등록되어 있지 않으면 `0` 을 돌려주고 [nativeLastError] 에 등록 장치 목록을
     * 포함한 사유를 남긴다(CPU 로 조용히 내려가지 않는다, D-12).
     */
    external fun nativeLoadModelOnDevice(
        path: String,
        nCtx: Int,
        nThreads: Int,
        nGpuLayers: Int,
        deviceName: String?,
    ): Long

    /**
     * 지금 프로세스의 ggml 레지스트리 스냅숏.
     *
     * 형식: `reg=<백엔드이름>,...;dev=<장치이름>:<타입>,...` (타입은 CPU/GPU/IGPU/ACCEL/META).
     * Hexagon 이 컴파일되어 있으면 `dev=` 에 `HTP0:GPU` 가 보이고, 아니면 보이지 않는다.
     */
    external fun nativeBackendDevices(): String?

    /**
     * E-4: backend init 전에 앱의 `filesDir` 를 브리지에 넘긴다. 브리지는 이 값으로
     * `GGML_OPENCL_KERNEL_CACHE_DIR=<filesDir>/cl-cache` 를 설정한다. `nativeBackendDevices`
     * 나 `nativeLoadModel` 보다 먼저 호출해야 하며, 같은 값으로 여러 번 불러도 된다.
     */
    external fun nativeSetFilesDir(path: String)

    /**
     * 블로킹 생성. 스트림이 끝날 때까지 반환하지 않으며, 조각은 [callback] 으로 온다.
     *
     * `maxTokens <= 0` 이면 브리지가 즉시 오류를 남기고 반환한다.
     */
    external fun nativeGenerateStream(
        handle: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topP: Float,
        callback: TokenCallback,
    )

    /** 핸들을 해제한다. 이미 해제된 핸들을 넘기지 않는다. */
    external fun nativeUnload(handle: Long)

    /** 마지막 호출이 남긴 오류 문자열. 성공했으면 빈 문자열. */
    external fun nativeLastError(): String?

    /** 마지막 `nativeGenerateStream` 호출의 프롬프트 토큰 수. 실패했으면 0. */
    external fun nativeLastPromptTokens(): Int

    /** 마지막 `nativeGenerateStream` 호출이 실제로 디코드한 완료 토큰 수(EOG 제외). 실패했으면 0. */
    external fun nativeLastCompletionTokens(): Int

    /** 마지막 `nativeGenerateStream` 호출의 prompt+completion 합계(두 값 모두 실책). */
    external fun nativeLastTotalTokens(): Int

    /**
     * 마지막 `nativeGenerateStream` 호출의 종료 이유 코드.
     *
     * `0`=stop(EOG), `1`=length, `2`=stop_sequence, `-1`=오류/미생성.
     * (`llm_bridge.cpp` `nativeLastFinishReason` export 그대로.)
     */
    external fun nativeLastFinishReason(): Int

    /**
     * 마지막 `nativeGenerateStream` 호출이 프리픽스 캐시에서 재사용한 프롬프트 토큰 수.
     *
     * 캐시를 끄거나(`ONDEVICE_LLM_PREFIX_CACHE=0`) 공통 프리픽스가 없으면 0 이다.
     * (`llm_bridge.cpp` `nativeLastCacheHitTokens` export 그대로.)
     */
    external fun nativeLastCacheHitTokens(): Int

    /**
     * `[{role, content}, ...]` JSON 을 모델 내장 채팅 템플릿으로 프롬프트 문자열로 만든다.
     *
     * 실패하면 `null` 을 돌려주고 사유는 [nativeLastError] 에 남는다.
     * (`llama_model_chat_template` + `llama_chat_apply_template` — llm_bridge.cpp)
     */
    external fun nativeApplyChatTemplate(handle: Long, jsonMessages: String): String?

    /**
     * seq 0 상태(KV 캐시 + 마지막 프롬프트 토큰)를 [path] 파일에 저장한다.
     *
     * 성공하면 `true`, 실패하면 `false` 를 돌려주고 사유는 [nativeLastError] 에 남는다.
     * (`llm_bridge.cpp` `nativeStateSave` export 그대로 — `jboolean nativeStateSave(jlong, jstring)`.)
     */
    external fun nativeStateSave(handle: Long, path: String): Boolean

    /**
     * [path] 에 저장한 seq 0 상태를 지금 핸들로 복원하고, 복원된 토큰 수를 돌려준다.
     *
     * 실패하거나 파일이 없으면 `0` 을 돌려주고 사유는 [nativeLastError] 에 남는다.
     * (`llm_bridge.cpp` `nativeStateLoad` export 그대로 — `jint nativeStateLoad(jlong, jstring)`.)
     */
    external fun nativeStateLoad(handle: Long, path: String): Int
}

/** 브리지가 요구하는 콜백 모양: `void onToken(String)`. */
fun interface TokenCallback {
    fun onToken(text: String)
}
