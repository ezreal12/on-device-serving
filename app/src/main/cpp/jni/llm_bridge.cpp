// JNI bridge between Kotlin (com.ezreal12.ondeviceserve.engine.LlamaNative) and
// llama.cpp. All llama.cpp calls use signatures taken from
// include/llama.h of the vendored checkout (see evidence/native/build-native.log
// for the pinned commit SHA).

#include <jni.h>

#include <android/log.h>

#if defined(__ANDROID__)
#include <sys/system_properties.h>   // __system_property_get (w3 tuning channel)
#endif

// E-4 opens the OpenCL kernel disk cache, E-5 preloads the model with
// posix_fadvise. Both need POSIX file APIs; the bridge is only built for Android.
#if defined(__ANDROID__) || defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "llama.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#define LOG_TAG "ondevice_llm"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

// ---------------------------------------------------------------------------
// handle
// ---------------------------------------------------------------------------

struct LlamaHandle {
    llama_model *       model   = nullptr;
    llama_context *     ctx     = nullptr;
    const llama_vocab * vocab   = nullptr;
    int                 n_ctx   = 0;
    int                 n_batch = 0;
    // Prefix cache: prompt token ids of the last successful prefill. Empty
    // means nothing is reusable; a new prompt is compared against this row.
    std::vector<llama_token> last_prompt_tokens;
    // llama context is not re-entrant; one generation at a time per handle.
    std::mutex          mu;
    // A2 speculative decoding. The draft model/context are allocated only when
    // spec is explicitly enabled and the draft loads; otherwise they stay null
    // and the generation path is exactly the pre-A2 code.
    llama_model *       dft_model = nullptr;
    llama_context *     dft_ctx   = nullptr;
    const llama_vocab * dft_vocab = nullptr;
    int                 n_draft   = 3;
    bool                spec_on   = false;
    // oom14b: original model path, kept so nativeUnload can drop its page cache.
    std::string         model_path;
};

std::mutex  g_error_mu;
std::string g_last_error;

// A2: prompt token count of the last nativeGenerateStream call. Kotlin reads it
// through nativeLastPromptTokens() so TokenEvent.Done.promptTokens carries a real
// number instead of the 0 the engine used to hardcode.
std::mutex g_stats_mu;
int        g_last_prompt_tokens = 0;
int        g_last_completion_tokens = 0;   // B2/§3: real generated token count of the last call
int        g_last_cache_hit_tokens = 0;    // prompt tokens reused from the previous KV
int        g_last_finish_reason = -1;       // 0=stop 1=length 2=stop_sequence -1=error
int        g_last_restored_tokens = 0;      // tokens measured after a state restore

void set_last_error(const std::string & msg) {
    std::lock_guard<std::mutex> lock(g_error_mu);
    g_last_error = msg;
    LOGE("%s", msg.c_str());
}

std::string get_last_error() {
    std::lock_guard<std::mutex> lock(g_error_mu);
    return g_last_error;
}

void set_last_prompt_tokens(int n) {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    g_last_prompt_tokens = n;
}

int get_last_prompt_tokens() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    return g_last_prompt_tokens;
}

void set_last_completion_tokens(int n) {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    g_last_completion_tokens = n;
}

int get_last_completion_tokens() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    return g_last_completion_tokens;
}

void set_last_cache_hit_tokens(int n) {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    g_last_cache_hit_tokens = n;
}

int get_last_cache_hit_tokens() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    return g_last_cache_hit_tokens;
}

void set_last_finish_reason(int n) {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    g_last_finish_reason = n;
}

int get_last_finish_reason() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    return g_last_finish_reason;
}

void set_last_restored_tokens(int n) {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    g_last_restored_tokens = n;
}

int get_last_restored_tokens() {
    std::lock_guard<std::mutex> lock(g_stats_mu);
    return g_last_restored_tokens;
}

std::once_flag g_backend_once;

#ifdef ONDEVICE_OPENCL_ENABLED
// Backend for this build is OpenCL, so offload everything llama.cpp will accept.
static constexpr int kNGpuLayers = 99;
#else
static constexpr int kNGpuLayers = 0;
#endif

// B2: default generation thread count when the caller passes n_threads <= 0.
// Kotlin can override it per load (LlamaEngine.nThreads). 6 measured best on
// target device round 1 (decode 1.681 -> 1.840 tok/s).
static constexpr int kDefaultThreads = 6;
// Round 3 revert: n_batch returns to n_ctx (round-2's fixed 512 constant is gone)
// so the -O3 flag is the only thing that differs from the round-2 control.
// Round 3 revert: n_ubatch returns to the default (n_batch); the 128 constant is gone.
// Round 3 revert: keep the default F16 KV cache (kKvQ8=false) so -O3 is measurable alone.
//
// w3: every constant below is still the *default*. Nothing is added to the
// inference path; the values just became injectable at load time so a later
// wave can A/B them without a rebuild. Override order per knob:
//   env var > Android system property > Kotlin load argument > this default
//   ONDEVICE_LLM_KV_Q8    debug.ondevice_llm.kv_q8     1/true => Q8_0 K+V
//   ONDEVICE_LLM_KV_K     debug.ondevice_llm.kv_k      1/true => Q8_0 K only
//   ONDEVICE_LLM_KV_V     debug.ondevice_llm.kv_v      1/true => Q8_0 V only
//   ONDEVICE_LLM_N_CTX    debug.ondevice_llm.n_ctx     >0 => context size
//   ONDEVICE_LLM_N_BATCH  debug.ondevice_llm.n_batch   >0 => batch size, else n_ctx
//   ONDEVICE_LLM_N_UBATCH debug.ondevice_llm.n_ubatch  >0 => ubatch, else n_batch
//   ONDEVICE_LLM_N_THREADS debug.ondevice_llm.n_threads >0 => threads, else 6
//   ONDEVICE_LLM_FA       debug.ondevice_llm.fa        auto|on|off
// The property channel is readable from any app process and can be set with
//   adb shell setprop debug.ondevice_llm.n_ctx 4096
//   ONDEVICE_LLM_PREFIX_CACHE debug.ondevice_llm.prefix_cache 0/false => clear KV every request
//   ONDEVICE_LLM_CHUNK    debug.ondevice_llm.chunk    prefill chunk in tokens, clamp [64, 2048]
//   ONDEVICE_LLM_STOP_SEQ debug.ondevice_llm.stop_seq comma separated stop strings
// without reinstalling; the env channel covers host-side/unit use.
//
// oom14b native knob batch (wave 2, task b08). Every default is the pre-wave-2
// value, so an unset knob changes nothing:
//   ONDEVICE_LLM_HEX_VMEM           debug.ondevice_llm.hex_vmem          e.g. 3g -> GGML_HEXAGON_VMEM (set before backend init)
//   ONDEVICE_LLM_KV_Q4              debug.ondevice_llm.kv_q4            1/true => Q4_0 K+V (FA required to quantize V)
//   ONDEVICE_LLM_MOE_CACHE_MIB      debug.ondevice_llm.moe_cache_mib     >0 => MoE expert cache size in MiB
//   ONDEVICE_LLM_MOE_CACHE_CPU_SHARE debug.ondevice_llm.moe_cache_cpu_share 0..1, MoE cache miss share on CPU
//   ONDEVICE_LLM_EXTRA_BUFTS        debug.ondevice_llm.extra_bufts       0/false => no repack extra buffer types
//   ONDEVICE_LLM_FADVISE_DONTNEED   debug.ondevice_llm.fadvise_dontneed  1/true => drop model page cache on unload
static constexpr bool kKvQ8 = false;

struct RuntimeTuning {
    bool kv_q8      = kKvQ8;                                 // F16 KV unless overridden
    bool kv_k       = false;                                 // true => Q8_0 K only (F16 if unset)
    bool kv_v       = false;                                 // true => Q8_0 V only (F16 if unset)
    bool kv_k_set   = false;                                 // explicit kv_k seen, so false => F16
    bool kv_v_set   = false;                                 // explicit kv_v seen, so false => F16
    int  n_ctx      = 0;                                     // 0 = use caller/bridge default
    int  n_batch    = 0;                                     // 0 = follow n_ctx (default)
    int  n_ubatch   = 0;                                     // 0 = follow n_batch (default)
    int  n_threads  = 0;                                     // 0 = caller value, else 6
    int  flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;            // AUTO unless overridden
    // oom14b knob batch (see the comment block above).
    std::string hex_vmem;                                  // GGML_HEXAGON_VMEM, empty = leave unset
    bool kv_q4          = false;                           // true => Q4_0 K+V
    int  moe_cache_mib  = 0;                               // MoE expert cache MiB, 0 = off
    float moe_cache_cpu_share = 0.0f;                      // MoE cache miss CPU share, 0 = all uploaded
    bool use_extra_bufts = true;                           // weight repacking extra buffers
    bool fadvise_dontneed = false;                         // drop model page cache on unload
};

std::string ascii_lower(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// Env first, then system property. Empty result means "not set".
std::string tuning_value(const char * env_name, const char * prop_name) {
    if (const char * env = std::getenv(env_name)) {
        if (*env != '\0') {
            return std::string(env);
        }
    }
#if defined(__ANDROID__)
    char buf[PROP_VALUE_MAX] = {0};
    const int n = __system_property_get(prop_name, buf);
    if (n > 0) {
        return std::string(buf, static_cast<size_t>(n));
    }
#endif
    return std::string();
}

bool parse_int_value(const std::string & raw, int & out) {
    if (raw.empty()) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long parsed = std::strtol(raw.c_str(), &end, 10);
    if (errno != 0 || end == raw.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int>(parsed);
    return true;
}

bool parse_float_value(const std::string & raw, float & out) {
    if (raw.empty()) {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const float parsed = std::strtof(raw.c_str(), &end);
    if (errno != 0 || end == raw.c_str() || *end != '\0') {
        return false;
    }
    out = parsed;
    return true;
}

bool parse_bool_value(const std::string & raw, bool & out) {
    const std::string v = ascii_lower(raw);
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        out = true;
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        out = false;
        return true;
    }
    return false;
}

bool parse_flash_attn(const std::string & raw, int & out) {
    const std::string v = ascii_lower(raw);
    if (v == "auto" || v == "-1") {
        out = LLAMA_FLASH_ATTN_TYPE_AUTO;
        return true;
    }
    if (v == "on" || v == "enabled" || v == "1") {
        out = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        return true;
    }
    if (v == "off" || v == "disabled" || v == "0") {
        out = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        return true;
    }
    return false;
}

const char * flash_attn_name(int value) {
    switch (value) {
        case LLAMA_FLASH_ATTN_TYPE_AUTO:     return "auto";
        case LLAMA_FLASH_ATTN_TYPE_DISABLED: return "off";
        case LLAMA_FLASH_ATTN_TYPE_ENABLED:  return "on";
    }
    return "?";
}

// Unset or unparsable knobs keep the pre-w3 default, so a silent app behaves
// exactly as it did before this change.
RuntimeTuning read_runtime_tuning() {
    RuntimeTuning t;
    bool b = false;
    int  i = 0;
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_KV_Q8", "debug.ondevice_llm.kv_q8"), b)) {
        t.kv_q8 = b;
    }
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_KV_K", "debug.ondevice_llm.kv_k"), b)) {
        t.kv_k = b;
        t.kv_k_set = true;
    }
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_KV_V", "debug.ondevice_llm.kv_v"), b)) {
        t.kv_v = b;
        t.kv_v_set = true;
    }
    if (parse_int_value(tuning_value("ONDEVICE_LLM_N_CTX", "debug.ondevice_llm.n_ctx"), i)) {
        t.n_ctx = i;
    }
    if (parse_int_value(tuning_value("ONDEVICE_LLM_N_BATCH", "debug.ondevice_llm.n_batch"), i)) {
        t.n_batch = i;
    }
    if (parse_int_value(tuning_value("ONDEVICE_LLM_N_UBATCH", "debug.ondevice_llm.n_ubatch"), i)) {
        t.n_ubatch = i;
    }
    if (parse_int_value(tuning_value("ONDEVICE_LLM_N_THREADS", "debug.ondevice_llm.n_threads"), i)) {
        t.n_threads = i;
    }
    if (parse_flash_attn(tuning_value("ONDEVICE_LLM_FA", "debug.ondevice_llm.fa"), i)) {
        t.flash_attn = i;
    }
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_KV_Q4", "debug.ondevice_llm.kv_q4"), b)) {
        t.kv_q4 = b;
    }
    if (parse_int_value(tuning_value("ONDEVICE_LLM_MOE_CACHE_MIB",
                                     "debug.ondevice_llm.moe_cache_mib"), i)) {
        t.moe_cache_mib = i < 0 ? 0 : i;
    }
    float f = 0.0f;
    if (parse_float_value(tuning_value("ONDEVICE_LLM_MOE_CACHE_CPU_SHARE",
                                       "debug.ondevice_llm.moe_cache_cpu_share"), f)) {
        t.moe_cache_cpu_share = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
    }
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_EXTRA_BUFTS",
                                      "debug.ondevice_llm.extra_bufts"), b)) {
        t.use_extra_bufts = b;
    }
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_FADVISE_DONTNEED",
                                      "debug.ondevice_llm.fadvise_dontneed"), b)) {
        t.fadvise_dontneed = b;
    }
    t.hex_vmem = tuning_value("ONDEVICE_LLM_HEX_VMEM", "debug.ondevice_llm.hex_vmem");
    return t;
}

// A2 speculative decoding knobs. Unset keeps spec OFF, so a silent app runs
// the pre-A2 generation path unchanged.
//   ONDEVICE_LLM_SPEC     debug.ondevice_llm.spec     1/true => run speculative
//   ONDEVICE_LLM_DRAFT    debug.ondevice_llm.draft    draft GGUF path
//   ONDEVICE_LLM_N_DRAFT  debug.ondevice_llm.n_draft  draft tokens per step, [1,8]
struct SpecTuning {
    bool        enabled    = false;
    std::string draft_path;
    int         n_draft    = 3;
};

SpecTuning read_spec_tuning() {
    SpecTuning s;
    bool b = false;
    if (!parse_bool_value(tuning_value("ONDEVICE_LLM_SPEC", "debug.ondevice_llm.spec"), b)) {
        return s;
    }
    s.enabled = b;
    if (!s.enabled) {
        return s;
    }
    s.draft_path = tuning_value("ONDEVICE_LLM_DRAFT", "debug.ondevice_llm.draft");
    int i = 0;
    if (parse_int_value(tuning_value("ONDEVICE_LLM_N_DRAFT", "debug.ondevice_llm.n_draft"), i)) {
        s.n_draft = i < 1 ? 1 : (i > 8 ? 8 : i);
    }
    return s;
}

// ---------------------------------------------------------------------------
// Group E runtime switches (E-4, E-5)
// ---------------------------------------------------------------------------
// Both default ON (treatment). A baseline run can flip them without a rebuild:
//   adb shell setprop debug.ondevice_llm.e4_opencl_cache 0
//   adb shell setprop debug.ondevice_llm.e5_fadvise 0
// or with the env equivalents. Unset keeps the treatment value, so the A/B pair
// can use one binary and the flag is still recorded per row.

std::mutex  g_files_dir_mu;
std::string g_files_dir;

bool runtime_flag_enabled(const char * env_name, const char * prop_name, bool fallback) {
    bool value = fallback;
    if (parse_bool_value(tuning_value(env_name, prop_name), value)) {
        return value;
    }
    return fallback;
}

bool e4_opencl_cache_enabled() {
    return runtime_flag_enabled("ONDEVICE_LLM_E4_OPENCL_CACHE",
                                "debug.ondevice_llm.e4_opencl_cache", true);
}

bool e5_fadvise_enabled() {
    return runtime_flag_enabled("ONDEVICE_LLM_E5_FADVISE",
                                "debug.ondevice_llm.e5_fadvise", true);
}

std::string files_dir_snapshot() {
    std::lock_guard<std::mutex> lock(g_files_dir_mu);
    return g_files_dir;
}

// E-4: ggml-opencl reads GGML_OPENCL_KERNEL_CACHE_DIR at backend init and writes
// compiled kernels there. Point it at <filesDir>/cl-cache before llama_backend_init
// so one warm run leaves cache artifacts under app-private storage.
void enable_opencl_kernel_cache() {
    const std::string base = files_dir_snapshot();
    if (base.empty()) {
        LOGI("E-4: filesDir not set; GGML_OPENCL_KERNEL_CACHE_DIR left to backend default");
        return;
    }
    const std::string cache_dir = base + "/cl-cache";
#if defined(__ANDROID__) || defined(__linux__)
    ::mkdir(cache_dir.c_str(), 0770);
#endif
    if (::setenv("GGML_OPENCL_KERNEL_CACHE_DIR", cache_dir.c_str(), 1) != 0) {
        LOGE("E-4: setenv(GGML_OPENCL_KERNEL_CACHE_DIR) failed: %s", std::strerror(errno));
        return;
    }
    LOGI("E-4: GGML_OPENCL_KERNEL_CACHE_DIR=%s", cache_dir.c_str());
}

// E-5: ask the kernel to read the model into page cache before llama maps it.
// Cold TTFT is dominated by the first read of a multi-GB GGUF; WILLNEED is a
// hint and is safe when the file is already cached.
void advise_model_willneed(const std::string & path) {
#if defined(__ANDROID__) || defined(__linux__)
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        LOGI("E-5: open(%s) failed: %s", path.c_str(), std::strerror(errno));
        return;
    }
    const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
    if (rc != 0) {
        LOGI("E-5: posix_fadvise failed: %s", std::strerror(rc));
    } else {
        LOGI("E-5: posix_fadvise WILLNEED %s", path.c_str());
    }
    ::close(fd);
#else
    (void) path;
#endif
}

// oom14b: drop cached pages for the model file after unload so the kernel can
// reclaim them. The mapping is already freed by llama_model_free; this only
// touches the page cache. Best-effort: a failure is logged and ignored.
void advise_model_dontneed(const std::string & path) {
#if defined(__ANDROID__) || defined(__linux__)
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        LOGI("oom14b: open(%s) failed: %s", path.c_str(), std::strerror(errno));
        return;
    }
    const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (rc != 0) {
        LOGI("oom14b: posix_fadvise DONTNEED failed: %s", std::strerror(rc));
    } else {
        LOGI("oom14b: posix_fadvise DONTNEED %s", path.c_str());
    }
    ::close(fd);
#else
    (void) path;
#endif
}

// ggml/llama write to stderr, which is discarded on Android, so route the
// backend logs (e.g. "ggml_opencl: ...") into logcat instead.
void android_llama_log_cb(enum ggml_log_level level, const char * text, void * /*user*/) {
    int prio = ANDROID_LOG_DEBUG;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR: prio = ANDROID_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  prio = ANDROID_LOG_WARN;  break;
        case GGML_LOG_LEVEL_INFO:  prio = ANDROID_LOG_INFO;  break;
        default:                   prio = ANDROID_LOG_DEBUG; break;
    }
    __android_log_write(prio, "llama_cpp", text);
}

void ensure_backend() {
    std::call_once(g_backend_once, []() {
        // E-4 must run before llama_backend_init: ggml-opencl captures the
        // kernel cache directory while initializing its OpenCL backend.
        if (e4_opencl_cache_enabled()) {
            enable_opencl_kernel_cache();
        } else {
            LOGI("E-4: OpenCL kernel disk cache disabled");
        }
        // oom14b: expose GGML_HEXAGON_VMEM before backend init. ggml-hexagon
        // reads this env once while initializing (ggml-hexagon.cpp:3555,3639);
        // setting it later has no effect. Unset keeps the backend default.
        const RuntimeTuning hex_tuning = read_runtime_tuning();
        if (!hex_tuning.hex_vmem.empty()) {
            if (::setenv("GGML_HEXAGON_VMEM", hex_tuning.hex_vmem.c_str(), 1) != 0) {
                LOGE("oom14b: setenv(GGML_HEXAGON_VMEM=%s) failed: %s",
                     hex_tuning.hex_vmem.c_str(), std::strerror(errno));
            } else {
                LOGI("oom14b: GGML_HEXAGON_VMEM=%s", hex_tuning.hex_vmem.c_str());
            }
        } else {
            LOGI("oom14b: GGML_HEXAGON_VMEM unset (backend default)");
        }
        llama_log_set(android_llama_log_cb, nullptr);
        llama_backend_init();
        LOGI("llama_backend_init done");
    });
}

const char * backend_dev_type_name(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "ACCEL";
        case GGML_BACKEND_DEVICE_TYPE_META:  return "META";
    }
    return "UNKNOWN";
}

// Snapshot of the in-process ggml registry: which backend libraries are registered
// and which devices they expose. llama picks the offload device from this same
// registry, so it shows whether Hexagon is present without guessing from file names.
// Format: "reg=<name>,...;dev=<name>:<type>,..."
std::string list_backend_devices() {
    std::string out = "reg=";
    const size_t n_reg = ggml_backend_reg_count();
    for (size_t i = 0; i < n_reg; ++i) {
        ggml_backend_reg_t reg = ggml_backend_reg_get(i);
        const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (i != 0) out += ",";
        out += name ? name : "?";
    }
    out += ";dev=";
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = dev ? ggml_backend_dev_name(dev) : nullptr;
        if (i != 0) out += ",";
        out += name ? name : "?";
        out += ":";
        out += dev ? backend_dev_type_name(ggml_backend_dev_type(dev)) : "?";
    }
    return out;
}

// ---------------------------------------------------------------------------
// UTF-8 <-> UTF-16
// ---------------------------------------------------------------------------

// Returns the byte length of the longest prefix of `s` that ends on a complete
// UTF-8 sequence. A trailing partial sequence is left for the next call.
size_t utf8_complete_prefix(const std::string & s) {
    size_t i    = 0;
    size_t last = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len = 1;
        if (c < 0x80) {
            len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
        } else {
            // Invalid lead byte: drop it as a single unit instead of stalling.
            i += 1;
            last = i;
            continue;
        }
        if (i + len > s.size()) {
            break; // incomplete tail, wait for more bytes
        }
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            i += 1;
            last = i;
            continue;
        }
        i += len;
        last = i;
    }
    return last;
}

std::u16string utf8_to_utf16(const std::string & s) {
    std::u16string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        size_t   len = 0;
        if (c < 0x80) {
            cp = c;
            len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            len = 4;
        } else {
            ++i; // invalid, skip
            continue;
        }
        if (i + len > s.size()) {
            break;
        }
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) {
            ++i;
            continue;
        }
        i += len;
        if (cp <= 0xFFFF) {
            out.push_back(static_cast<char16_t>(cp));
        } else if (cp <= 0x10FFFF) {
            cp -= 0x10000;
            out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
            out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
        }
        // else: out of range, drop
    }
    return out;
}

std::string utf16_to_utf8(const jchar * data, jsize n) {
    std::string out;
    out.reserve(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        uint32_t cp = data[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n) {
            const uint32_t low = data[i + 1];
            if (low >= 0xDC00 && low <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                ++i;
            }
        }
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

std::string jstring_to_utf8(JNIEnv * env, jstring s) {
    if (s == nullptr) {
        return std::string();
    }
    const jsize n = env->GetStringLength(s);
    const jchar * data = env->GetStringChars(s, nullptr);
    if (data == nullptr) {
        return std::string();
    }
    std::string out = utf16_to_utf8(data, n);
    env->ReleaseStringChars(s, data);
    return out;
}

// Emits complete UTF-8 sequences only, so a token piece that splits a
// multi-byte character never reaches Java as broken text.
class TokenEmitter {
public:
    TokenEmitter(JNIEnv * env, jobject callback, jmethodID on_token)
        : env_(env), callback_(callback), on_token_(on_token) {}

    bool append(const char * data, size_t n) {
        pending_.append(data, n);
        const size_t cut = utf8_complete_prefix(pending_);
        if (cut == 0) {
            return true;
        }
        const std::string chunk = pending_.substr(0, cut);
        pending_.erase(0, cut);
        return emit(chunk);
    }

    bool flush() {
        if (pending_.empty()) {
            return true;
        }
        const std::string chunk = pending_;
        pending_.clear();
        return emit(chunk);
    }

private:
    bool emit(const std::string & chunk) {
        const std::u16string utf16 = utf8_to_utf16(chunk);
        jstring js = env_->NewString(reinterpret_cast<const jchar *>(utf16.data()),
                                     static_cast<jsize>(utf16.size()));
        if (js == nullptr) {
            return false; // pending Java exception (OutOfMemory) propagates
        }
        env_->CallVoidMethod(callback_, on_token_, js);
        env_->DeleteLocalRef(js);
        return !env_->ExceptionCheck(); // callback threw: stop the stream
    }

    JNIEnv *       env_;
    jobject        callback_;
    jmethodID      on_token_;
    std::string    pending_;
};

// ---------------------------------------------------------------------------
// token helpers
// ---------------------------------------------------------------------------

std::string piece_of_token(const llama_vocab * vocab, llama_token id) {
    std::vector<char> buf(64);
    for (;;) {
        const int32_t n = llama_token_to_piece(vocab, id, buf.data(),
                                               static_cast<int32_t>(buf.size()),
                                               0, /*special=*/false);
        if (n >= 0) {
            return std::string(buf.data(), static_cast<size_t>(n));
        }
        const int32_t need = -n;
        if (need <= static_cast<int32_t>(buf.size()) || need > 1 << 20) {
            return std::string();
        }
        buf.resize(static_cast<size_t>(need));
    }
}

// ---------------------------------------------------------------------------
// chat template input: [{role, content}] JSON
// ---------------------------------------------------------------------------

struct ChatMsg {
    std::string role;
    std::string content;
};

void json_skip_ws(const std::string & s, size_t & i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
        ++i;
    }
}

void utf8_append_cp(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Reads exactly 4 hex digits; advances `i` only on success.
bool json_read_hex4(const std::string & s, size_t & i, uint32_t & out) {
    if (i + 4 > s.size()) {
        return false;
    }
    uint32_t value = 0;
    for (int k = 0; k < 4; ++k) {
        const char c = s[i + k];
        uint32_t digit = 0;
        if (c >= '0' && c <= '9') {
            digit = static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            digit = static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            digit = static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
        value = (value << 4) | digit;
    }
    i += 4;
    out = value;
    return true;
}

bool json_read_string(const std::string & s, size_t & i, std::string & out) {
    if (i >= s.size() || s[i] != '"') {
        return false;
    }
    ++i;
    out.clear();
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"') {
            ++i;
            return true;
        }
        if (c == '\\') {
            ++i;
            if (i >= s.size()) {
                return false;
            }
            const char escaped = s[i++];
            switch (escaped) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!json_read_hex4(s, i, cp)) {
                        return false;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() &&
                        s[i] == '\\' && s[i + 1] == 'u') {
                        size_t next = i + 2;
                        uint32_t low = 0;
                        if (json_read_hex4(s, next, low) && low >= 0xDC00 && low <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            i = next;
                        }
                    }
                    utf8_append_cp(out, cp);
                    break;
                }
                default:
                    return false;
            }
            continue;
        }
        out.push_back(static_cast<char>(c));
        ++i;
    }
    return false;
}

bool json_skip_value(const std::string & s, size_t & i, int depth) {
    if (depth > 32) {
        return false;
    }
    json_skip_ws(s, i);
    if (i >= s.size()) {
        return false;
    }
    const char c = s[i];
    if (c == '"') {
        std::string ignored;
        return json_read_string(s, i, ignored);
    }
    if (c == '{' || c == '[') {
        const char close = (c == '{') ? '}' : ']';
        const bool object = (c == '{');
        ++i;
        for (;;) {
            json_skip_ws(s, i);
            if (i >= s.size()) {
                return false;
            }
            if (s[i] == close) {
                ++i;
                return true;
            }
            if (object) {
                std::string key;
                if (!json_read_string(s, i, key)) {
                    return false;
                }
                json_skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') {
                    return false;
                }
                ++i;
            }
            if (!json_skip_value(s, i, depth + 1)) {
                return false;
            }
            json_skip_ws(s, i);
            if (i < s.size() && s[i] == ',') {
                ++i;
            }
        }
    }
    const size_t start = i;
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
        ++i;
    }
    return i > start;
}

// Accepts the array shape Kotlin sends: [{role, content}, ...].
bool parse_chat_messages_json(const std::string & s, std::vector<ChatMsg> & out) {
    size_t i = 0;
    json_skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') {
        return false;
    }
    ++i;
    json_skip_ws(s, i);
    if (i < s.size() && s[i] == ']') {
        return true;
    }
    for (;;) {
        json_skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') {
            return false;
        }
        ++i;
        ChatMsg msg;
        bool has_role = false;
        bool has_content = false;
        json_skip_ws(s, i);
        if (i < s.size() && s[i] == '}') {
            ++i;
        } else {
            for (;;) {
                json_skip_ws(s, i);
                std::string key;
                if (!json_read_string(s, i, key)) {
                    return false;
                }
                json_skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') {
                    return false;
                }
                ++i;
                json_skip_ws(s, i);
                if (key == "role") {
                    if (!json_read_string(s, i, msg.role)) {
                        return false;
                    }
                    has_role = true;
                } else if (key == "content") {
                    if (!json_read_string(s, i, msg.content)) {
                        return false;
                    }
                    has_content = true;
                } else if (!json_skip_value(s, i, 0)) {
                    return false;
                }
                json_skip_ws(s, i);
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    break;
                }
                return false;
            }
        }
        if (!has_role || !has_content) {
            return false;
        }
        out.push_back(std::move(msg));
        json_skip_ws(s, i);
        if (i < s.size() && s[i] == ',') {
            ++i;
            continue;
        }
        if (i < s.size() && s[i] == ']') {
            ++i;
            return true;
        }
        return false;
    }
}

// ---------------------------------------------------------------------------
// generation tuning (re-read per request so adb setprop needs no reload)
// ---------------------------------------------------------------------------

int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

size_t common_prefix_len(const std::vector<llama_token> & a,
                         const std::vector<llama_token> & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

// Comma separated, as ONDEVICE_LLM_STOP_SEQ defines it. Empty items are skipped,
// so a stop string itself cannot contain a comma.
std::vector<std::string> parse_stop_seqs(const std::string & raw) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        const size_t comma = raw.find(',', start);
        std::string item = (comma == std::string::npos)
                ? raw.substr(start)
                : raw.substr(start, comma - start);
        const size_t first = item.find_first_not_of(" \t\r\n");
        if (first != std::string::npos) {
            const size_t last = item.find_last_not_of(" \t\r\n");
            out.push_back(item.substr(first, last - first + 1));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

struct GenTuning {
    bool                     prefix_cache = true;
    int                      chunk        = 2048;
    std::vector<std::string> stop_seqs;
};

GenTuning read_gen_tuning() {
    GenTuning g;
    bool b = false;
    int  i = 0;
    if (parse_bool_value(tuning_value("ONDEVICE_LLM_PREFIX_CACHE",
                                      "debug.ondevice_llm.prefix_cache"), b)) {
        g.prefix_cache = b;
    }
    if (parse_int_value(tuning_value("ONDEVICE_LLM_CHUNK", "debug.ondevice_llm.chunk"), i)) {
        g.chunk = i;
    }
    g.chunk = clamp_int(g.chunk, 64, 2048);
    g.stop_seqs = parse_stop_seqs(tuning_value("ONDEVICE_LLM_STOP_SEQ",
                                               "debug.ondevice_llm.stop_seq"));
    return g;
}

// Decode tokens[0..n) into sequence 0 starting at position pos0. Positions are
// explicit so a prefix-cache suffix lands exactly where the reused KV ends.
// Only the last token of the last chunk requests logits (sampler reads idx -1).
int decode_tokens_ext(llama_context * ctx, const llama_token * tokens, int n,
                      int pos0, int chunk, bool want_logits) {
    if (ctx == nullptr || tokens == nullptr || n <= 0) {
        return 0;
    }
    if (chunk < 1) {
        chunk = 1;
    }
    for (int off = 0; off < n; off += chunk) {
        const int nc = std::min(chunk, n - off);
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        if (batch == nullptr) {
            return -1;
        }
        int rc = 0;
        for (int j = 0; j < nc; ++j) {
            const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/0, tokens[off + j]);
            if (idx < 0) {
                rc = -1;
                break;
            }
            const llama_pos pos = static_cast<llama_pos>(pos0 + off + j);
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
                rc = -1;
                break;
            }
        }
        if (rc == 0 && want_logits && off + nc == n) {
            if (!llama_batch_ext_set_output_logits(batch, nc - 1, true)) {
                rc = -1;
            }
        }
        if (rc == 0) {
            rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        }
        llama_batch_ext_free(batch);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// A2 speculative decoding (plan B: manual greedy verify on the same vocab)
// ---------------------------------------------------------------------------

// Draft and target must share the tokenizer. Compare the token count, BOS id,
// and the rendered piece of a bounded probe set; a mismatch keeps spec off.
bool vocab_compatible(const llama_vocab * tgt, const llama_vocab * dft, std::string & why) {
    if (tgt == nullptr || dft == nullptr) {
        why = "null vocab";
        return false;
    }
    const int32_t nt = llama_vocab_n_tokens(tgt);
    const int32_t nd = llama_vocab_n_tokens(dft);
    if (nt != nd) {
        why = "n_tokens " + std::to_string(nt) + " vs " + std::to_string(nd);
        return false;
    }
    if (llama_vocab_bos(tgt) != llama_vocab_bos(dft)) {
        why = "bos id differs";
        return false;
    }
    std::vector<llama_token> probe;
    probe.reserve(256);
    const int32_t head = std::min<int32_t>(nt, 64);
    for (int32_t i = 0; i < head; ++i) {
        probe.push_back(i);
    }
    const int32_t stride = std::max<int32_t>(1, nt / 128);
    for (int32_t i = 0; i < nt; i += stride) {
        probe.push_back(i);
    }
    const int32_t tail = std::max<int32_t>(0, nt - 64);
    for (int32_t i = tail; i < nt; ++i) {
        probe.push_back(i);
    }
    for (const llama_token id : probe) {
        if (piece_of_token(tgt, id) != piece_of_token(dft, id)) {
            why = "token piece differs at id " + std::to_string(id);
            return false;
        }
    }
    return true;
}

// Decode tokens into seq 0 at explicit positions and request logits for every
// token, so the verifier can read the target distribution at each draft slot.
int decode_tokens_all_logits(llama_context * ctx, const llama_token * tokens, int n, int pos0) {
    if (ctx == nullptr || tokens == nullptr || n <= 0) {
        return 0;
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        return -1;
    }
    int rc = 0;
    for (int j = 0; j < n; ++j) {
        const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/0, tokens[j]);
        if (idx < 0) {
            rc = -1;
            break;
        }
        const llama_pos pos = static_cast<llama_pos>(pos0 + j);
        if (!llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, true)) {
            rc = -1;
            break;
        }
    }
    if (rc == 0) {
        rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    }
    llama_batch_ext_free(batch);
    return rc;
}

llama_token greedy_argmax(const float * logits, int32_t n_vocab) {
    if (logits == nullptr || n_vocab <= 0) {
        return LLAMA_TOKEN_NULL;
    }
    int32_t best = 0;
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<llama_token>(best);
}

struct SpecGenOutcome {
    bool        handled       = false; // false => the baseline loop must run
    int32_t     generated     = 0;
    int         finish_reason = -1;
    std::string error;
};

// Minimal greedy speculative loop. The draft proposes n_draft tokens, the target
// verifies then accepts the matching prefix, and both KV caches are advanced to
// the accepted prefix plus one bonus token. spec=1 only; the caller keeps the
// pre-A2 loop for spec=0.
SpecGenOutcome generate_speculative(LlamaHandle * handle,
                                    const std::vector<llama_token> & prompt_tokens,
                                    TokenEmitter & emitter,
                                    int32_t max_tokens,
                                    const GenTuning & gen) {
    SpecGenOutcome out;
    if (handle == nullptr || handle->ctx == nullptr || handle->vocab == nullptr ||
        !handle->spec_on || handle->dft_ctx == nullptr || handle->dft_model == nullptr ||
        handle->dft_vocab == nullptr) {
        return out;
    }
    llama_context * tgt_ctx = handle->ctx;
    llama_context * dft_ctx = handle->dft_ctx;
    const llama_vocab * tgt_vocab = handle->vocab;
    const llama_vocab * dft_vocab = handle->dft_vocab;
    const int32_t n_vocab_tgt = llama_vocab_n_tokens(tgt_vocab);
    const int32_t n_vocab_dft = llama_vocab_n_tokens(dft_vocab);
    if (n_vocab_tgt != n_vocab_dft) {
        LOGI("spec: vocab mismatch at runtime; staying on baseline");
        return out;
    }
    llama_memory_t tgt_mem = llama_get_memory(tgt_ctx);
    llama_memory_t dft_mem = llama_get_memory(dft_ctx);
    if (tgt_mem == nullptr || dft_mem == nullptr) {
        LOGI("spec: missing memory handle; staying on baseline");
        return out;
    }
    if (prompt_tokens.empty() ||
        prompt_tokens.size() >= static_cast<size_t>(llama_n_ctx(tgt_ctx))) {
        LOGI("spec: prompt does not fit; staying on baseline");
        return out;
    }

    // The draft KV must mirror the target prompt. Reset it because the target
    // KV may come from a prefix cache or a state restore, and this failure
    // happens before any token is emitted, so baseline can still run.
    llama_memory_clear(dft_mem, true);
    const int dft_batch = static_cast<int>(llama_n_batch(dft_ctx));
    const int chunk = std::max(1, std::min(gen.chunk, dft_batch));
    if (decode_tokens_ext(dft_ctx, prompt_tokens.data(),
                          static_cast<int>(prompt_tokens.size()), 0, chunk, true) != 0) {
        LOGI("spec: draft prefill failed; falling back to baseline");
        return out;
    }

    out.handled = true;
    out.finish_reason = 1;

    int P = static_cast<int>(prompt_tokens.size());
    // A2 counter instrumentation: per-request tallies for the speculative loop.
    // This function is only entered when spec is enabled, so the spec=0 path
    // and its logging are untouched.
    int drafted_tokens  = 0;
    int accepted_tokens = 0;
    int bonus_tokens    = 0;
    int rounds          = 0;
    std::string pending;
    size_t max_stop_len = 0;
    for (const std::string & s : gen.stop_seqs) {
        max_stop_len = std::max(max_stop_len, s.size());
    }
    auto emit_one = [&](llama_token id) -> bool {
        const std::string piece = piece_of_token(tgt_vocab, id);
        ++out.generated;
        if (piece.empty()) {
            return true;
        }
        pending.append(piece);
        size_t hit_pos = std::string::npos;
        for (const std::string & s : gen.stop_seqs) {
            if (s.empty()) {
                continue;
            }
            const size_t p = pending.find(s);
            if (p != std::string::npos && (hit_pos == std::string::npos || p < hit_pos)) {
                hit_pos = p;
            }
        }
        if (hit_pos != std::string::npos) {
            if (hit_pos > 0 && !emitter.append(pending.data(), hit_pos)) {
                out.error = "nativeGenerateStream: onToken callback threw";
                out.finish_reason = -1;
                return false;
            }
            pending.clear();
            out.finish_reason = 2;
            return false;
        }
        if (pending.size() > max_stop_len) {
            const size_t emit_len = pending.size() - max_stop_len;
            if (!emitter.append(pending.data(), emit_len)) {
                out.error = "nativeGenerateStream: onToken callback threw";
                out.finish_reason = -1;
                return false;
            }
            pending.erase(0, emit_len);
        }
        return true;
    };

    while (out.generated < max_tokens) {
        ++rounds;
        float * tlog = llama_get_logits_ith(tgt_ctx, -1);
        if (tlog == nullptr) {
            out.error = "spec: target logits missing";
            out.finish_reason = -1;
            break;
        }
        const llama_token t_next = greedy_argmax(tlog, n_vocab_tgt);
        if (t_next == LLAMA_TOKEN_NULL) {
            out.error = "spec: target argmax failed";
            out.finish_reason = -1;
            break;
        }

        int k = handle->n_draft;
        k = std::min(k, max_tokens - out.generated);
        k = std::min(k, static_cast<int>(llama_n_ctx(tgt_ctx)) - P - 1);
        if (k <= 0) {
            break;
        }

        std::vector<llama_token> draft;
        draft.reserve(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) {
            float * dlog = llama_get_logits_ith(dft_ctx, -1);
            if (dlog == nullptr) {
                out.error = "spec: draft logits missing";
                out.finish_reason = -1;
                break;
            }
            const llama_token dj = greedy_argmax(dlog, n_vocab_dft);
            if (dj == LLAMA_TOKEN_NULL) {
                out.error = "spec: draft argmax failed";
                out.finish_reason = -1;
                break;
            }
            draft.push_back(dj);
            if (decode_tokens_ext(dft_ctx, draft.data() + j, 1, P + j, 1, true) != 0) {
                out.error = "spec: draft decode failed at pos " + std::to_string(P + j);
                out.finish_reason = -1;
                break;
            }
            if (llama_vocab_is_eog(dft_vocab, dj)) {
                break;
            }
        }
        if (!out.error.empty() || draft.empty()) {
            break;
        }
        k = static_cast<int>(draft.size());
        drafted_tokens += k;

        if (decode_tokens_all_logits(tgt_ctx, draft.data(), k, P) != 0) {
            out.error = "spec: target verify decode failed";
            out.finish_reason = -1;
            break;
        }

        int accept = 0;
        llama_token bonus = LLAMA_TOKEN_NULL;
        if (t_next == draft[0]) {
            accept = 1;
            for (int i = 1; i < k; ++i) {
                float * l = llama_get_logits_ith(tgt_ctx, i - 1);
                const llama_token ti = greedy_argmax(l, n_vocab_tgt);
                if (ti == draft[i]) {
                    ++accept;
                } else {
                    break;
                }
            }
        }
        if (accept == 0) {
            bonus = t_next;
        } else {
            float * l = llama_get_logits_ith(tgt_ctx, accept - 1);
            bonus = greedy_argmax(l, n_vocab_tgt);
        }
        accepted_tokens += accept;
        if (bonus == LLAMA_TOKEN_NULL) {
            out.error = "spec: target bonus missing";
            out.finish_reason = -1;
            break;
        }

        bool stop = false;
        for (int i = 0; i < accept; ++i) {
            if (llama_vocab_is_eog(tgt_vocab, draft[i])) {
                out.finish_reason = 0;
                stop = true;
                break;
            }
            if (!emit_one(draft[i])) {
                stop = true;
                break;
            }
            if (out.generated >= max_tokens) {
                out.finish_reason = 1;
                stop = true;
                break;
            }
        }
        if (stop) {
            break;
        }
        if (llama_vocab_is_eog(tgt_vocab, bonus)) {
            out.finish_reason = 0;
            break;
        }
        if (!emit_one(bonus)) {
            break;
        }
        ++bonus_tokens;
        if (out.generated >= max_tokens) {
            out.finish_reason = 1;
            break;
        }

        // Keep both caches at the accepted prefix, then decode the bonus so the
        // next iteration reads the distribution right after the last token.
        if (!llama_memory_seq_rm(tgt_mem, 0, static_cast<llama_pos>(P + accept), -1)) {
            out.error = "spec: target kv truncate failed";
            out.finish_reason = -1;
            break;
        }
        if (decode_tokens_ext(tgt_ctx, &bonus, 1, P + accept, 1, true) != 0) {
            out.error = "spec: target bonus decode failed";
            out.finish_reason = -1;
            break;
        }
        if (!llama_memory_seq_rm(dft_mem, 0, static_cast<llama_pos>(P + accept), -1)) {
            out.error = "spec: draft kv truncate failed";
            out.finish_reason = -1;
            break;
        }
        if (decode_tokens_ext(dft_ctx, &bonus, 1, P + accept, 1, true) != 0) {
            out.error = "spec: draft bonus decode failed";
            out.finish_reason = -1;
            break;
        }
        P += accept + 1;
    }

    if (out.finish_reason != 2 && out.error.empty() && !pending.empty()) {
        if (!emitter.append(pending.data(), pending.size())) {
            out.error = "nativeGenerateStream: onToken callback threw";
            out.finish_reason = -1;
        }
    }
    if (out.error.empty() && !emitter.flush()) {
        out.error = "nativeGenerateStream: onToken callback threw";
        out.finish_reason = -1;
    }
    LOGI("spec_stats: drafted=%d accepted=%d bonus=%d rounds=%d",
         drafted_tokens, accepted_tokens, bonus_tokens, rounds);
    LOGI("spec: finished generated=%d finish_reason=%d",
         out.generated, out.finish_reason);
    return out;
}

// Load the draft model and context and turn spec on. Any failure leaves the
// handle on the pre-A2 path; spec=0 never calls this at all.
void load_draft_impl(LlamaHandle * handle, const SpecTuning & spec,
                     const llama_model_params & mparams_base,
                     const llama_context_params & cparams_base) {
    if (spec.draft_path.empty()) {
        LOGI("spec: enabled but debug.ondevice_llm.draft is empty; staying off");
        return;
    }
    llama_model_params dmparams = mparams_base;
    llama_model * dft_model = llama_model_load_from_file(spec.draft_path.c_str(), dmparams);
    if (dft_model == nullptr) {
        LOGE("spec: draft load failed for %s; staying off", spec.draft_path.c_str());
        return;
    }
    const llama_vocab * dft_vocab = llama_model_get_vocab(dft_model);
    std::string why;
    if (!vocab_compatible(handle->vocab, dft_vocab, why)) {
        LOGE("spec: draft vocab incompatible (%s); staying off", why.c_str());
        llama_model_free(dft_model);
        return;
    }
    llama_context_params dcparams = cparams_base;
    llama_context * dft_ctx = llama_init_from_model(dft_model, dcparams);
    if (dft_ctx == nullptr) {
        LOGE("spec: draft context init failed for %s; staying off", spec.draft_path.c_str());
        llama_model_free(dft_model);
        return;
    }
    handle->dft_model = dft_model;
    handle->dft_ctx   = dft_ctx;
    handle->dft_vocab = dft_vocab;
    handle->n_draft   = spec.n_draft;
    handle->spec_on   = true;
    LOGI("spec: draft loaded %s (n_draft=%d n_ctx=%d n_batch=%d)",
         spec.draft_path.c_str(), handle->n_draft,
         static_cast<int>(llama_n_ctx(dft_ctx)), static_cast<int>(llama_n_batch(dft_ctx)));
}

// On-disk container for a saved sequence state. The KV blob alone carries no
// token ids, so the prompt tokens are stored next to it; a restore then lets
// the prefix cache continue from the same place.
constexpr char kStateMagic[8] = {'O', 'D', 'L', 'L', 'M', 'S', 'T', '1'};

bool write_bytes(std::FILE * f, const void * data, size_t n) {
    return n == 0 || std::fwrite(data, 1, n, f) == n;
}

bool read_bytes(std::FILE * f, void * data, size_t n) {
    return n == 0 || std::fread(data, 1, n, f) == n;
}
} // namespace

// ---------------------------------------------------------------------------
// JNI entry points
// ---------------------------------------------------------------------------

// Offload device list for llama_model_params.devices (llama.h:333). The array must
// be NULL-terminated (llama.h:332). Kotlin serializes loads, so one static array
// is enough.
static ggml_backend_dev_t g_load_devices[2] = { nullptr, nullptr };

static jlong load_model_impl(JNIEnv * env, jstring path, jint n_ctx, jint n_threads,
                             jint n_gpu_layers, const std::string & device_spec) {
    const std::string model_path = jstring_to_utf8(env, path);
    if (model_path.empty()) {
        set_last_error("nativeLoadModel: model path is empty");
        return 0;
    }

    ensure_backend();

    // oom14b: read the native knobs before the model loads so model params
    // (repack buffers) and context params share one effective set.
    const RuntimeTuning tuning = read_runtime_tuning();

    // Resolve the requested offload device before touching the model. An unknown
    // name is a hard error, never a silent CPU fallback (D-12).
    g_load_devices[0] = nullptr;
    g_load_devices[1] = nullptr;
    if (!device_spec.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(device_spec.c_str());
        if (dev == nullptr) {
            set_last_error("nativeLoadModel: offload device '" + device_spec +
                           "' is not registered in this build; registered devices: " +
                           list_backend_devices());
            return 0;
        }
        g_load_devices[0] = dev;
    }

    // The Kotlin side owns the exclusive backend choice (D-12). Negative means
    // "use the build default" (99 with OpenCL, 0 otherwise). CPU asks for 0 so
    // the OpenCL backend being compiled in does not silently offload CPU work.
    int gpu_layers = n_gpu_layers < 0 ? kNGpuLayers : n_gpu_layers;
#ifndef ONDEVICE_OPENCL_ENABLED
    // Without the OpenCL backend, gpu_layers > 0 is only legitimate when the caller
    // named an offload device explicitly (Hexagon/HTP). Everything else is refused.
    if (gpu_layers > 0 && g_load_devices[0] == nullptr) {
        set_last_error("nativeLoadModel: n_gpu_layers=" + std::to_string(gpu_layers) +
                       " requested but this build has no GPU backend (ONDEVICE_OPENCL=OFF) "
                       "and no offload device was named; registered devices: " +
                       list_backend_devices());
        return 0;
    }
#endif

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = gpu_layers;
    // oom14b: weight repacking uses extra buffer types by default; the knob can
    // turn that off to shrink repack buffers at load (llama.h:364).
    mparams.use_extra_bufts = tuning.use_extra_bufts;
    if (g_load_devices[0] != nullptr) {
        mparams.devices = g_load_devices;   // llama.h:333
        LOGI("nativeLoadModel: offload device = %s", device_spec.c_str());
    }

    // E-5: read-ahead the GGUF into page cache immediately before llama opens it.
    if (e5_fadvise_enabled()) {
        advise_model_willneed(model_path);
    }
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        set_last_error("nativeLoadModel: llama_model_load_from_file returned NULL for " +
                       model_path);
        return 0;
    }

    // w3: the knobs read above win over the Kotlin load argument.
    // Unset keeps it.
    const int32_t n_ctx_train = llama_model_n_ctx_train(model);
    int ctx_size = tuning.n_ctx > 0 ? tuning.n_ctx : n_ctx;
    if (ctx_size <= 0) {
        ctx_size = n_ctx_train > 0 ? std::min<int>(n_ctx_train, 2048) : 2048;
    }
    if (n_ctx_train > 0 && ctx_size > n_ctx_train) {
        LOGI("nativeLoadModel: requested n_ctx %d > n_ctx_train %d, clamping",
             ctx_size, n_ctx_train);
        ctx_size = n_ctx_train;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = static_cast<uint32_t>(ctx_size);
    // w4: n_batch is injectable (env > prop > default). The default stays n_ctx,
    // so an unset knob behaves exactly as before (prefill loop uses handle->n_batch).
    const int n_batch       = tuning.n_batch > 0
            ? std::min<int>(tuning.n_batch, ctx_size)
            : ctx_size;
    cparams.n_batch         = static_cast<uint32_t>(n_batch);
    const int threads       = tuning.n_threads > 0
            ? tuning.n_threads
            : (n_threads > 0 ? n_threads : kDefaultThreads);
    cparams.n_threads       = threads;
    cparams.n_threads_batch = threads;
    // Default: n_ubatch follows n_batch, exactly as before w3.
    cparams.n_ubatch        = tuning.n_ubatch > 0
            ? static_cast<uint32_t>(std::min<int>(tuning.n_ubatch, n_batch))
            : cparams.n_batch;
    // C3: KV cache types. type_k/type_v exist in the vendored llama.h (406-407).
    // A quantized V cache requires Flash Attention; flash_attn_type stays at its
    // default AUTO, so llama.cpp enables FA for it (src/llama-context.cpp:4517).
    // Default remains K+V F16. kv_q8 applies Q8_0 to both, then an explicit
    // kv_k / kv_v overrides that one side (false => F16). FA is never forced here,
    // so the existing fa=off + quantized V load error is not bypassed.
    // oom14b: KV q4_0. q4 wins over q8 when both are set; an explicit kv_k/kv_v
    // still overrides one side (true => Q8_0, false => F16, unchanged meaning).
    if (tuning.kv_q4) {
        cparams.type_k = GGML_TYPE_Q4_0;
        cparams.type_v = GGML_TYPE_Q4_0;
        if (tuning.kv_q8) {
            LOGI("nativeLoadModel: kv_q4 and kv_q8 both set; q4_0 wins");
        }
    } else if (tuning.kv_q8) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    if (tuning.kv_k_set) {
        cparams.type_k = tuning.kv_k ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    }
    if (tuning.kv_v_set) {
        cparams.type_v = tuning.kv_v ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    }
    // w3: FA stays AUTO unless an override asked for on/off.
    if (tuning.flash_attn != LLAMA_FLASH_ATTN_TYPE_AUTO) {
        cparams.flash_attn_type = static_cast<enum llama_flash_attn_type>(tuning.flash_attn);
    }
    // oom14b: MoE expert cache ([EXPERIMENTAL], llama.h:409-410). 0 keeps the
    // default (disabled); only a positive knob changes behavior. MoE models only.
    if (tuning.moe_cache_mib > 0) {
        cparams.moe_cache_size = static_cast<size_t>(tuning.moe_cache_mib) * 1024u * 1024u;
        cparams.moe_cache_cpu_share = tuning.moe_cache_cpu_share;
    }
    // One line per load carrying every effective knob (verified against llama_n_*).
    LOGI("nativeLoadModel: tuning kv_q8=%d kv_q4=%d n_threads=%d n_batch=%d n_ctx=%d n_ubatch=%d fa=%s (kv_k=%s kv_v=%s)",
         tuning.kv_q8 ? 1 : 0, tuning.kv_q4 ? 1 : 0, threads,
         static_cast<int>(cparams.n_batch), ctx_size,
         static_cast<int>(cparams.n_ubatch),
         flash_attn_name(static_cast<int>(cparams.flash_attn_type)),
         ggml_type_name(cparams.type_k), ggml_type_name(cparams.type_v));
    // oom14b: each effective native knob value, once per load.
    LOGI("nativeLoadModel: oom14b hex_vmem=%s moe_cache_size=%zu moe_cache_cpu_share=%.3f use_extra_bufts=%d fadvise_dontneed=%d",
         tuning.hex_vmem.empty() ? "(unset)" : tuning.hex_vmem.c_str(),
         cparams.moe_cache_size, cparams.moe_cache_cpu_share,
         tuning.use_extra_bufts ? 1 : 0, tuning.fadvise_dontneed ? 1 : 0);

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        set_last_error("nativeLoadModel: llama_init_from_model returned NULL");
        llama_model_free(model);
        return 0;
    }

    auto * handle = new LlamaHandle();
    handle->model   = model;
    handle->ctx     = ctx;
    handle->vocab   = llama_model_get_vocab(model);
    handle->n_ctx   = static_cast<int>(llama_n_ctx(ctx));
    handle->n_batch = static_cast<int>(llama_n_batch(ctx));
    handle->model_path = model_path;

    // A2: the draft is optional. spec=0 (default) skips this block entirely, so
    // the load result is identical to the pre-A2 binary.
    const SpecTuning spec = read_spec_tuning();
    if (spec.enabled) {
        load_draft_impl(handle, spec, mparams, cparams);
    }

    set_last_error("");
    LOGI("nativeLoadModel: loaded %s (n_ctx=%d, n_batch=%d, n_ubatch=%d, n_threads=%d, n_gpu_layers=%d)",
         model_path.c_str(), handle->n_ctx, handle->n_batch,
         static_cast<int>(cparams.n_ubatch), threads, gpu_layers);
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLoadModel(
        JNIEnv * env, jobject /*thiz*/, jstring path, jint n_ctx, jint n_threads,
        jint n_gpu_layers) {
    return load_model_impl(env, path, n_ctx, n_threads, n_gpu_layers, std::string());
}

// Same as nativeLoadModel, but the offload device is named explicitly. Kotlin passes
// "HTP0" for the Hexagon backend (ggml-hexagon.cpp:3823).
extern "C" JNIEXPORT jlong JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLoadModelOnDevice(
        JNIEnv * env, jobject /*thiz*/, jstring path, jint n_ctx, jint n_threads,
        jint n_gpu_layers, jstring device_name) {
    return load_model_impl(env, path, n_ctx, n_threads, n_gpu_layers,
                           jstring_to_utf8(env, device_name));
}

// "reg=<name>,...;dev=<name>:<type>,..." for the live ggml registry.
extern "C" JNIEXPORT jstring JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeBackendDevices(
        JNIEnv * env, jobject /*thiz*/) {
    ensure_backend();
    const std::string snapshot = list_backend_devices();
    const std::u16string utf16 = utf8_to_utf16(snapshot);
    return env->NewString(reinterpret_cast<const jchar *>(utf16.data()),
                          static_cast<jsize>(utf16.size()));
}

// E-4: Kotlin passes context.filesDir before any backend probe/load so the
// OpenCL kernel cache can be rooted under app-private storage.
extern "C" JNIEXPORT void JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeSetFilesDir(
        JNIEnv * env, jobject /*thiz*/, jstring path) {
    const std::string value = jstring_to_utf8(env, path);
    {
        std::lock_guard<std::mutex> lock(g_files_dir_mu);
        g_files_dir = value;
    }
    LOGI("nativeSetFilesDir: %s", value.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeGenerateStream(
        JNIEnv * env, jobject /*thiz*/, jlong handle_ptr, jstring prompt,
        jint max_tokens, jfloat temperature, jfloat top_p, jobject callback) {
    auto * handle = reinterpret_cast<LlamaHandle *>(handle_ptr);
    if (handle == nullptr || handle->ctx == nullptr || handle->vocab == nullptr) {
        set_last_error("nativeGenerateStream: handle is not loaded");
        return;
    }
    if (callback == nullptr) {
        set_last_error("nativeGenerateStream: callback is null");
        return;
    }
    if (max_tokens <= 0) {
        set_last_error("nativeGenerateStream: maxTokens must be > 0");
        return;
    }

    // Reset per call so a failure never reports the previous request's count.
    set_last_prompt_tokens(0);
    set_last_completion_tokens(0);
    set_last_cache_hit_tokens(0);
    set_last_finish_reason(-1);

    jclass callback_class = env->GetObjectClass(callback);
    if (callback_class == nullptr) {
        set_last_error("nativeGenerateStream: GetObjectClass failed");
        return;
    }
    jmethodID on_token = env->GetMethodID(callback_class, "onToken", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(callback_class);
    if (on_token == nullptr) {
        set_last_error("nativeGenerateStream: callback has no onToken(String) method");
        return;
    }

    std::lock_guard<std::mutex> lock(handle->mu);

    const std::string prompt_utf8 = jstring_to_utf8(env, prompt);
    if (prompt_utf8.empty()) {
        set_last_error("nativeGenerateStream: prompt is empty");
        return;
    }

    const llama_vocab * vocab = handle->vocab;

    std::vector<llama_token> tokens(prompt_utf8.size() + 8);
    int32_t n_tokens = llama_tokenize(vocab, prompt_utf8.c_str(),
                                      static_cast<int32_t>(prompt_utf8.size()),
                                      tokens.data(), static_cast<int32_t>(tokens.size()),
                                      llama_vocab_get_add_bos(vocab), /*parse_special=*/true);
    if (n_tokens < 0) {
        tokens.resize(static_cast<size_t>(-n_tokens));
        n_tokens = llama_tokenize(vocab, prompt_utf8.c_str(),
                                  static_cast<int32_t>(prompt_utf8.size()),
                                  tokens.data(), static_cast<int32_t>(tokens.size()),
                                  llama_vocab_get_add_bos(vocab), /*parse_special=*/true);
    }
    if (n_tokens <= 0) {
        set_last_error("nativeGenerateStream: llama_tokenize failed");
        return;
    }
    tokens.resize(static_cast<size_t>(n_tokens));
    set_last_prompt_tokens(static_cast<int>(n_tokens));

    if (n_tokens >= handle->n_ctx) {
        set_last_error("nativeGenerateStream: prompt has " + std::to_string(n_tokens) +
                       " tokens, context is " + std::to_string(handle->n_ctx) +
                       " (no context shifting implemented)");
        return;
    }

    // (1) prefix cache + (3) chunked prefill.
    // Reuse the longest common prefix of the previous prompt that the KV still
    // holds, drop everything after it, and decode only the suffix. A zero
    // prefix (or the ONDEVICE_LLM_PREFIX_CACHE kill switch) falls back to a
    // full clear + full prefill.
    const GenTuning gen = read_gen_tuning();
    llama_memory_t memory = llama_get_memory(handle->ctx);
    int reused = 0;
    int prefill_start = 0;
    if (memory == nullptr) {
        LOGI("nativeGenerateStream: llama_get_memory returned NULL, KV not cleared");
    } else if (!gen.prefix_cache) {
        llama_memory_clear(memory, true);
        LOGI("nativeGenerateStream: kv_clear ok (prefix cache off, prompt_tokens=%d)",
             n_tokens);
    } else {
        size_t l = common_prefix_len(handle->last_prompt_tokens, tokens);
        // Keep at least the last prompt token: sampling needs its logits, so a
        // fully cached prompt would otherwise leave no output row.
        if (l >= tokens.size()) {
            l = tokens.size() - 1;
        }
        bool removed = false;
        if (l > 0) {
            removed = llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(l), -1);
        }
        if (removed) {
            reused = static_cast<int>(l);
            prefill_start = reused;
            LOGI("nativeGenerateStream: prefix hit %d/%d tokens (kept KV, dropped tail)",
                 reused, n_tokens);
        } else {
            llama_memory_clear(memory, true);
            LOGI("nativeGenerateStream: kv_clear ok (full prefill, prompt_tokens=%d)",
                 n_tokens);
        }
    }
    set_last_cache_hit_tokens(reused);

    // Per-request prefill log: the chunk actually used, the batch cap, the
    // prompt token count and how many tokens the prefix cache reused. One
    // line per request, so the r6 chunk log can be read from logcat alone.
    const int chunk = std::max(1, std::min(gen.chunk, handle->n_batch));
    LOGI("nativeGenerateStream: prefill chunk=%d n_batch=%d prompt_tokens=%d cache_hit=%d",
         chunk, handle->n_batch, static_cast<int>(n_tokens), reused);

    if (prefill_start < n_tokens) {
        const int rc = decode_tokens_ext(handle->ctx, tokens.data() + prefill_start,
                                         n_tokens - prefill_start, prefill_start,
                                         chunk, /*want_logits=*/true);
        if (rc != 0) {
            set_last_error("nativeGenerateStream: prefill decode failed rc=" +
                           std::to_string(rc));
            // The KV may be half filled; drop the cache marker so the next
            // request starts from a full clear.
            handle->last_prompt_tokens.clear();
            return;
        }
    }
    // The KV now holds exactly this prompt, so the next request compares
    // against it. Set before generation: a generation error does not
    // invalidate the prefilled prompt.
    handle->last_prompt_tokens = tokens;

    llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (sampler == nullptr) {
        set_last_error("nativeGenerateStream: llama_sampler_chain_init returned NULL");
        return;
    }
    // A3: temperature<=0 keeps the deterministic greedy path the server used before.
    // Otherwise build the chain the vendored llama.h documents (top_p -> temp -> dist);
    // top_p == 1.0 is a no-op so it is skipped.
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        if (top_p > 0.0f && top_p < 1.0f) {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    TokenEmitter emitter(env, callback, on_token);

    // A2: speculative decoding runs only for greedy generation (temperature<=0)
    // and only when the draft loaded. A draft prefill failure returns handled
    // false before any token is emitted, so the baseline loop below still runs.
    if (handle->spec_on && temperature <= 0.0f) {
        SpecGenOutcome spec_out = generate_speculative(handle, tokens, emitter, max_tokens, gen);
        if (spec_out.handled) {
            llama_sampler_free(sampler);
            set_last_finish_reason(spec_out.finish_reason);
            if (!spec_out.error.empty()) {
                set_last_error(spec_out.error);
                return;
            }
            set_last_error("");
            set_last_completion_tokens(spec_out.generated);
            LOGI("nativeGenerateStream: speculative finished, prompt_tokens=%d completion_tokens=%d finish_reason=%d",
                 static_cast<int>(tokens.size()), spec_out.generated, spec_out.finish_reason);
            return;
        }
        LOGI("nativeGenerateStream: speculative requested but not run; using baseline");
    }
    int32_t generated = 0;
    std::string error;
    // (4) finish reason: 0=stop(EOG) 1=length 2=stop_sequence -1=error.
    // Start at "length": that is what a loop that runs out of max_tokens means.
    int finish_reason = 1;
    size_t max_stop_len = 0;
    for (const std::string & s : gen.stop_seqs) {
        max_stop_len = std::max(max_stop_len, s.size());
    }
    // Bytes not yet sent to the callback. Holding back max_stop_len bytes lets
    // a stop string that spans several token pieces be seen before it leaves.
    std::string pending;

    for (int32_t i = 0; i < max_tokens; ++i) {
        const llama_token id = llama_sampler_sample(sampler, handle->ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) {
            finish_reason = 0;
            break;
        }

        const std::string piece = piece_of_token(vocab, id);
        ++generated;

        if (!piece.empty()) {
            pending.append(piece);

            size_t hit_pos = std::string::npos;
            for (const std::string & s : gen.stop_seqs) {
                if (s.empty()) {
                    continue;
                }
                const size_t p = pending.find(s);
                if (p != std::string::npos &&
                        (hit_pos == std::string::npos || p < hit_pos)) {
                    hit_pos = p;
                }
            }
            if (hit_pos != std::string::npos) {
                // Send only the text before the stop string, then stop.
                if (hit_pos > 0 && !emitter.append(pending.data(), hit_pos)) {
                    error = "nativeGenerateStream: onToken callback threw";
                    finish_reason = -1;
                    break;
                }
                pending.clear();
                finish_reason = 2;
                break;
            }

            // A byte leaving the holdback window cannot begin a stop string that
            // completes later, so it is safe to send now.
            if (pending.size() > max_stop_len) {
                const size_t emit_len = pending.size() - max_stop_len;
                if (!emitter.append(pending.data(), emit_len)) {
                    error = "nativeGenerateStream: onToken callback threw";
                    finish_reason = -1;
                    break;
                }
                pending.erase(0, emit_len);
            }
        }

        llama_batch batch = llama_batch_get_one(const_cast<llama_token *>(&id), 1);
        const int32_t rc = llama_decode(handle->ctx, batch);
        if (rc != 0) {
            error = "nativeGenerateStream: decode llama_decode failed rc=" +
                    std::to_string(rc);
            finish_reason = -1;
            break;
        }
    }

    // No stop was hit: the held-back tail is real output, send it.
    if (finish_reason != 2 && error.empty() && !pending.empty()) {
        if (!emitter.append(pending.data(), pending.size())) {
            error = "nativeGenerateStream: onToken callback threw";
        }
        pending.clear();
    }
    if (error.empty() && !emitter.flush()) {
        error = "nativeGenerateStream: onToken callback threw";
    }
    if (!error.empty()) {
        finish_reason = -1;
    }

    llama_sampler_free(sampler);
    set_last_finish_reason(finish_reason);

    if (!error.empty()) {
        set_last_error(error);
        return;
    }
    set_last_error("");
    set_last_completion_tokens(generated);
    LOGI("nativeGenerateStream: finished, prompt_tokens=%d completion_tokens=%d "
         "total_tokens=%d cache_hit=%d finish_reason=%d",
         n_tokens, generated, n_tokens + generated, reused, finish_reason);
}

extern "C" JNIEXPORT void JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeUnload(
        JNIEnv * /*env*/, jobject /*thiz*/, jlong handle_ptr) {
    auto * handle = reinterpret_cast<LlamaHandle *>(handle_ptr);
    if (handle == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(handle->mu);
        if (handle->ctx != nullptr) {
            llama_free(handle->ctx);
            handle->ctx = nullptr;
        }
        if (handle->model != nullptr) {
            llama_model_free(handle->model);
            handle->model = nullptr;
        }
        handle->vocab = nullptr;
        if (handle->dft_ctx != nullptr) {
            llama_free(handle->dft_ctx);
            handle->dft_ctx = nullptr;
        }
        if (handle->dft_model != nullptr) {
            llama_model_free(handle->dft_model);
            handle->dft_model = nullptr;
        }
        handle->dft_vocab = nullptr;
    }
    // oom14b: optionally drop the model file's page cache after the mapping is freed.
    if (read_runtime_tuning().fadvise_dontneed) {
        advise_model_dontneed(handle->model_path);
    }
    delete handle;
    LOGI("nativeUnload: released");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastError(
        JNIEnv * env, jobject /*thiz*/) {
    const std::string msg = get_last_error();
    const std::u16string utf16 = utf8_to_utf16(msg);
    return env->NewString(reinterpret_cast<const jchar *>(utf16.data()),
                          static_cast<jsize>(utf16.size()));
}


extern "C" JNIEXPORT jstring JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeApplyChatTemplate(
        JNIEnv * env, jobject /*thiz*/, jlong handle_ptr, jstring json_messages) {
    auto * handle = reinterpret_cast<LlamaHandle *>(handle_ptr);
    if (handle == nullptr || handle->model == nullptr) {
        set_last_error("nativeApplyChatTemplate: handle is not loaded");
        return nullptr;
    }

    const std::string json = jstring_to_utf8(env, json_messages);
    std::vector<ChatMsg> msgs;
    if (!parse_chat_messages_json(json, msgs)) {
        set_last_error("nativeApplyChatTemplate: jsonMessages is not a JSON array of "
                       "{role,content} string pairs");
        return nullptr;
    }
    if (msgs.empty()) {
        set_last_error("nativeApplyChatTemplate: jsonMessages is empty");
        return nullptr;
    }

    std::vector<llama_chat_message> chat;
    chat.reserve(msgs.size());
    for (const ChatMsg & m : msgs) {
        llama_chat_message item;
        item.role    = m.role.c_str();
        item.content = m.content.c_str();
        chat.push_back(item);
    }

    // llama_chat_apply_template maps tmpl==NULL to "chatml" (src/llama.cpp:510),
    // so read the model's embedded template first and pass it explicitly.
    const char * tmpl = llama_model_chat_template(handle->model, nullptr);
    if (tmpl == nullptr) {
        LOGI("nativeApplyChatTemplate: model has no embedded template, falling back to chatml");
    }

    int32_t needed = llama_chat_apply_template(tmpl, chat.data(), chat.size(),
                                              /*add_ass=*/true, nullptr, 0);
    if (needed < 0) {
        set_last_error("nativeApplyChatTemplate: llama_chat_apply_template failed rc=" +
                       std::to_string(needed) +
                       " (template not supported by llama_chat_apply_template?)");
        return nullptr;
    }

    std::string formatted;
    for (int attempt = 0; attempt < 3; ++attempt) {
        std::vector<char> buf(static_cast<size_t>(needed) + 1, '\0');
        const int32_t written = llama_chat_apply_template(
                tmpl, chat.data(), chat.size(), true,
                buf.data(), static_cast<int32_t>(buf.size()));
        if (written < 0) {
            set_last_error("nativeApplyChatTemplate: llama_chat_apply_template failed rc=" +
                           std::to_string(written));
            return nullptr;
        }
        if (written > needed) {
            needed = written; // buffer too small, grow and retry
            continue;
        }
        formatted.assign(buf.data(), static_cast<size_t>(written));
        break;
    }
    if (formatted.empty()) {
        set_last_error("nativeApplyChatTemplate: formatted prompt is empty");
        return nullptr;
    }

    set_last_error("");
    LOGI("nativeApplyChatTemplate: messages=%zu template_bytes=%d",
         msgs.size(), static_cast<int>(formatted.size()));
    const std::u16string utf16 = utf8_to_utf16(formatted);
    return env->NewString(reinterpret_cast<const jchar *>(utf16.data()),
                          static_cast<jsize>(utf16.size()));
}

// A2: prompt token count of the last nativeGenerateStream call (0 when that call
// failed before tokenization).
extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastPromptTokens(
        JNIEnv * /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(get_last_prompt_tokens());
}

// §3: completion token count of the last nativeGenerateStream call (real decoded
// tokens, EOG excluded; 0 when it failed before generating).
extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastCompletionTokens(
        JNIEnv * /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(get_last_completion_tokens());
}

// §3: total_tokens = prompt_tokens + completion_tokens, both measured.
extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastTotalTokens(
        JNIEnv * /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(get_last_prompt_tokens() + get_last_completion_tokens());
}

// ---------------------------------------------------------------------------
// (1) prefix cache counter / (4) finish reason / (2) restored token counter
// ---------------------------------------------------------------------------

extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastCacheHitTokens(
        JNIEnv * /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(get_last_cache_hit_tokens());
}

// 0=stop(EOG) 1=length 2=stop_sequence -1=error, for the last generate call.
extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastFinishReason(
        JNIEnv * /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(get_last_finish_reason());
}

// Tokens measured in sequence 0 after the last restore (0 when none ran).
extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeLastRestoredTokens(
        JNIEnv * /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(get_last_restored_tokens());
}

// ---------------------------------------------------------------------------
// (2) sequence state save / restore for seq 0
// ---------------------------------------------------------------------------

static bool state_save_impl(LlamaHandle * handle, const std::string & path) {
    if (handle == nullptr || handle->ctx == nullptr) {
        set_last_error("nativeStateSave: handle is not loaded");
        return false;
    }
    std::lock_guard<std::mutex> lock(handle->mu);

    const size_t size = llama_state_seq_get_size_ext(handle->ctx, 0,
                                                      LLAMA_STATE_SEQ_FLAGS_NONE);
    if (size == 0) {
        set_last_error("nativeStateSave: llama_state_seq_get_size_ext returned 0");
        return false;
    }
    std::vector<uint8_t> blob(size);
    const size_t got = llama_state_seq_get_data_ext(handle->ctx, blob.data(), blob.size(),
                                                    0, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (got == 0 || got > blob.size()) {
        set_last_error("nativeStateSave: llama_state_seq_get_data_ext failed");
        return false;
    }
    blob.resize(got);

    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        set_last_error("nativeStateSave: cannot open " + path);
        return false;
    }
    const uint32_t n_tokens = static_cast<uint32_t>(handle->last_prompt_tokens.size());
    const uint64_t state_size = static_cast<uint64_t>(blob.size());
    bool ok = write_bytes(f, kStateMagic, sizeof(kStateMagic));
    ok = ok && write_bytes(f, &n_tokens, sizeof(n_tokens));
    ok = ok && write_bytes(f, handle->last_prompt_tokens.data(),
                           handle->last_prompt_tokens.size() * sizeof(llama_token));
    ok = ok && write_bytes(f, &state_size, sizeof(state_size));
    ok = ok && write_bytes(f, blob.data(), blob.size());
    if (std::fclose(f) != 0) {
        ok = false;
    }
    if (!ok) {
        set_last_error("nativeStateSave: write failed for " + path);
        return false;
    }
    set_last_error("");
    LOGI("nativeStateSave: seq 0 saved state_bytes=%zu tokens=%u path=%s",
         blob.size(), n_tokens, path.c_str());
    return true;
}

static int state_load_impl(LlamaHandle * handle, const std::string & path) {
    set_last_restored_tokens(0);
    if (handle == nullptr || handle->ctx == nullptr) {
        set_last_error("nativeStateLoad: handle is not loaded");
        return 0;
    }
    std::lock_guard<std::mutex> lock(handle->mu);
    llama_memory_t memory = llama_get_memory(handle->ctx);
    if (memory == nullptr) {
        set_last_error("nativeStateLoad: context has no memory");
        return 0;
    }

    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        set_last_error("nativeStateLoad: cannot open " + path);
        return 0;
    }
    char magic[sizeof(kStateMagic)] = {0};
    uint32_t n_tokens = 0;
    uint64_t state_size = 0;
    bool ok = read_bytes(f, magic, sizeof(magic));
    ok = ok && std::memcmp(magic, kStateMagic, sizeof(kStateMagic)) == 0;
    ok = ok && read_bytes(f, &n_tokens, sizeof(n_tokens));
    ok = ok && n_tokens <= static_cast<uint32_t>(handle->n_ctx);
    std::vector<llama_token> toks;
    if (ok) {
        toks.resize(n_tokens);
        ok = read_bytes(f, toks.data(), toks.size() * sizeof(llama_token));
    }
    ok = ok && read_bytes(f, &state_size, sizeof(state_size));
    std::vector<uint8_t> blob;
    if (ok) {
        // Trust the file length, not the header alone: a corrupt state_size
        // must not trigger a multi-GB allocation on the device.
        const long here = std::ftell(f);
        ok = here >= 0;
        long total = -1;
        if (ok) {
            ok = std::fseek(f, 0, SEEK_END) == 0;
            total = ok ? std::ftell(f) : -1;
            ok = ok && total >= here && std::fseek(f, here, SEEK_SET) == 0;
        }
        if (ok) {
            const uint64_t remaining = static_cast<uint64_t>(total - here);
            if (state_size == 0 || state_size != remaining) {
                ok = false;
            } else {
                blob.resize(static_cast<size_t>(state_size));
                ok = read_bytes(f, blob.data(), blob.size());
            }
        }
    }
    std::fclose(f);
    if (!ok) {
        set_last_error("nativeStateLoad: file is not a saved ondevice-llm state: " + path);
        return 0;
    }

    // Drop seq 0 first: removing a whole sequence never fails. Then restore.
    llama_memory_seq_rm(memory, 0, -1, -1);
    const size_t read_back = llama_state_seq_set_data_ext(handle->ctx, blob.data(),
                                                          blob.size(), 0,
                                                          LLAMA_STATE_SEQ_FLAGS_NONE);

    // Do not trust read_back for the token count: measure what the memory now
    // holds. (OpenCL q8 KV view bug: research/perf/P4-attention-kv.md:224.)
    int restored = 0;
    const llama_pos pmax = llama_memory_seq_pos_max(memory, 0);
    if (pmax >= 0) {
        restored = static_cast<int>(pmax) + 1;
    }
    if (read_back == 0 || restored <= 0 || restored > handle->n_ctx) {
        set_last_error("nativeStateLoad: restore produced " + std::to_string(restored) +
                       " tokens (read_back=" + std::to_string(read_back) + ")");
        llama_memory_seq_rm(memory, 0, -1, -1);
        return 0;
    }

    handle->last_prompt_tokens = std::move(toks);
    set_last_restored_tokens(restored);
    set_last_error("");
    LOGI("nativeStateLoad: seq 0 restored tokens=%d (measured) read_back=%zu path=%s",
         restored, read_back, path.c_str());
    return restored;
}

// Saves seq 0 state + the prompt tokens that produced it to `path`.
extern "C" JNIEXPORT jboolean JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeStateSave(
        JNIEnv * env, jobject /*thiz*/, jlong handle_ptr, jstring path) {
    auto * handle = reinterpret_cast<LlamaHandle *>(handle_ptr);
    return state_save_impl(handle, jstring_to_utf8(env, path)) ? JNI_TRUE : JNI_FALSE;
}

// Restores seq 0 from `path`; returns the restored token count measured from
// the memory (0 on failure).
extern "C" JNIEXPORT jint JNICALL
Java_com_ezreal12_ondeviceserve_engine_LlamaNative_nativeStateLoad(
        JNIEnv * env, jobject /*thiz*/, jlong handle_ptr, jstring path) {
    auto * handle = reinterpret_cast<LlamaHandle *>(handle_ptr);
    return static_cast<jint>(state_load_impl(handle, jstring_to_utf8(env, path)));
}
