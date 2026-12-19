plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// A candidate is only accepted when <candidate>/tools/HEXAGON_Tools exists.
// Without that check a stale machine-wide HEXAGON_SDK_ROOT (for example
// C:\Users\<user>\.hexagon-sdk\6.4.0.2, which has no tools/HEXAGON_Tools) wins
// only because it is set in the shell, and the Hexagon configure step then dies
// with FATAL_ERROR from ggml/src/ggml-hexagon/CMakeLists.txt:4-6.
// The plugins {} block has to stay first in this script, so the helpers live here.
fun userEnv(name: String): String? = try {
    val proc = ProcessBuilder("reg", "query", "HKCU\\Environment", "/v", name)
        .redirectErrorStream(true)
        .start()
    val text = proc.inputStream.bufferedReader().readText()
    proc.waitFor()
    Regex("\\s+REG_(?:EXPAND_)?SZ\\s+(.+)").find(text)?.groupValues?.get(1)?.trim()?.ifEmpty { null }
} catch (e: Exception) {
    null
}

val repoRoot = rootProject.projectDir.parentFile?.parentFile ?: rootProject.projectDir
val hexagonSdkDefault = "$repoRoot/.tools/Hexagon_SDK/6.7.0.0"
val hexagonToolsDefault = "$hexagonSdkDefault/tools/HEXAGON_Tools/21.0.04"

val hexagonSdkCandidates = listOf(
    providers.gradleProperty("hexagonSdkRoot").orNull,
    System.getenv("HEXAGON_SDK_ROOT"),
    userEnv("HEXAGON_SDK_ROOT"),
    hexagonSdkDefault,
)
val hexagonToolsCandidates = listOf(
    providers.gradleProperty("hexagonToolsRoot").orNull,
    System.getenv("HEXAGON_TOOLS_ROOT"),
    userEnv("HEXAGON_TOOLS_ROOT"),
    hexagonToolsDefault,
)
fun pickHexagonPath(label: String, candidates: List<String?>, accept: (String) -> Boolean): String {
    val tried = candidates.filterNotNull().filter { it.isNotBlank() }
    tried.forEach {
        logger.lifecycle("ondevice-llm: hexagon $label candidate $it -> ${if (accept(it)) "usable" else "unusable"}")
    }
    val chosen = tried.firstOrNull(accept)
        ?: throw GradleException(
            "ondevice-llm: no usable Hexagon $label found (need <candidate>/tools/HEXAGON_Tools " +
                "for the SDK). Tried: ${tried.joinToString()}. Pass -Phexagon$label or set the " +
                "environment variable.")
    return chosen.replace('\\', '/')
}

// SDK candidate check: <candidate>/tools/HEXAGON_Tools must exist.
val hexagonSdkRoot = pickHexagonPath("SdkRoot", hexagonSdkCandidates) {
    file("$it/tools/HEXAGON_Tools").isDirectory
}
val hexagonToolsRoot = pickHexagonPath("ToolsRoot", hexagonToolsCandidates) {
    file("$it/Tools/bin").isDirectory
}
logger.lifecycle("ondevice-llm: HEXAGON_SDK_ROOT=$hexagonSdkRoot")
logger.lifecycle("ondevice-llm: HEXAGON_TOOLS_ROOT=$hexagonToolsRoot")
logger.lifecycle("ondevice-llm: HEXAGON_SDK_ROOT=$hexagonSdkRoot")
logger.lifecycle("ondevice-llm: HEXAGON_TOOLS_ROOT=$hexagonToolsRoot")

android {
    namespace = "com.ezreal12.ondeviceserve"
    compileSdk = 35
    ndkVersion = "27.0.12077973"

    defaultConfig {
        applicationId = "com.ezreal12.ondeviceserve"
        minSdk = 34
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                val ndkPath = "C:\\Android\\ndk\\27.0.12077973"
                arguments += listOf(
                    "-DONDEVICE_NDK=$ndkPath",
                    // Explicit: without this the GGML_OPENCL/ggml-opencl target is never
                    // created and no libggml-opencl.so / libOpenCL_linkstub.so is packaged.
                    "-DONDEVICE_OPENCL=ON",
                    // ggml-hexagon (HTP/NPU) backend. SDK/Tools paths are resolved above:
                    // property -> process env -> Windows User env -> <repo>\.tools default.
                    "-DONDEVICE_HEXAGON=ON",
                    "-DHEXAGON_SDK_ROOT=$hexagonSdkRoot",
                    "-DHEXAGON_TOOLS_ROOT=$hexagonToolsRoot",
                    "-DANDROID_STL=c++_static",
                    "-DONDEVICE_NDK=$ndkPath",
                    "-DANDROID_STL=c++_static",
                    // 16 KB page size support (Android 15+). NDK r27 emits
                    // -Wl,-z,max-page-size=16384 for every shared library.
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                    // C1: ggml CPU backend -> armv8.6-a with i8mm + dotprod + fp16.
                    // Same value CMakeLists.txt forces into GGML_CPU_ARM_ARCH.
                    "-DGGML_CPU_ARM_ARCH=armv8.6-a+i8mm+dotprod+fp16",
                    // Round 3: the .cxx Debug compile_commands.json had zero -O flags
                    // (clang default -O0). Force -O3 on the Debug build type so the
                    // -O3-only effect can be measured against the round-2 control.
                    "-DCMAKE_C_FLAGS_DEBUG=-O3 -DNDEBUG",
                    "-DCMAKE_CXX_FLAGS_DEBUG=-O3 -DNDEBUG",
                    "-DCMAKE_ASM_FLAGS_DEBUG=-O3",
                    "-DCMAKE_MAKE_PROGRAM=" + rootProject.projectDir.parentFile.parentFile.resolve("tools/ninja/ninja.exe").absolutePath,
                    "-DCMAKE_OBJECT_PATH_MAX=1024",
                )
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // ggml-hexagon resolves the skel .so through an empty htp_lib_dir() when
    // the native libs are not extracted (APK entries are stored, so the
    // loader maps them straight from the APK and <lib>/arm64 stays empty).
    // Legacy packaging installs real files under the app lib dir, which the
    // absolute-path / search-path stages of ggml-hexagon need.
    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("org.nanohttpd:nanohttpd:2.3.1")
}
