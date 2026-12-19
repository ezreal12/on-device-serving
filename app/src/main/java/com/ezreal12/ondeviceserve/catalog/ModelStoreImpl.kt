package com.ezreal12.ondeviceserve.catalog

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * [ModelStore] 의 구현. E-6 토글에 따라 저장 위치가 갈린다:
 * - 처리(기본): `filesDir/models` (내부 저장소).
 * - 기준선: `getExternalFilesDir(null)/models` (외부 저장소).
 *
 * - 다운로드: HF `/resolve/main/<path>` 를 호출하고, 기존 파일이 있으면 `Range` 로 이어받는다.
 *   서버가 206 을 주면 append, 200 을 주면 처음부터 다시 받는다(HttpURLConnection 재시도 안전).
 * - 진행률: `onProgress(받은바이트, 전체바이트)`. 전체를 모르면 total = -1.
 * - 검증: `lfs.sha256`(U1 §5)과 로컬 SHA-256 을 비교한다. 불일치면 파일을 지우고 ok=false.
 * - 삭제·용량: models 디렉터리 파일 합계 + 남은 공간.
 *
 * 고정 값 없음: 크기·해시·경로는 호출 응답과 실제 파일에서 나온다.
 */
class ModelStoreImpl(
    context: Context,
    private val baseUrl: String = "https://huggingface.co",
    private val connectTimeoutMs: Int = 30_000,
    private val readTimeoutMs: Int = 60_000,
) : ModelStore {

    private val dir: File = modelsDir(context)

    init {

        // E-6: internal storage is the treatment default. When it is selected,
        // copy models already downloaded to getExternalFilesDir(null)/models into
        // filesDir/models once, so the switch does not force a re-download.
        if (E6_INTERNAL_STORAGE) copyExternalModelsToInternal(context)
    }

    override suspend fun download(
        file: RepoFile,
        onProgress: (Long, Long) -> Unit,
    ): DownloadResult = withContext(Dispatchers.IO) {
        val id = fileNameFor(file.repoId, file.path)
        val target = File(dir, id)
        val expected = file.sizeBytes.takeIf { it > 0 } ?: -1L
        try {
            val existing = if (target.isFile) target.length() else 0L
            if (existing > 0 && expected > 0 && existing >= expected) {
                onProgress(existing, expected)
                return@withContext finish(id, target, file, expected)
            }

            var url = resolveUrl(file)
            var redirects = 0
            var code: Int
            var conn: HttpURLConnection
            while (true) {
                conn = open(url, existing)
                code = conn.responseCode
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    val location = conn.getHeaderField("Location")
                    conn.disconnect()
                    if (location.isNullOrBlank() || redirects++ >= 5) {
                        return@withContext DownloadResult(id, false, existing, "redirect failed (HTTP $code)")
                    }
                    url = if (location.startsWith("http")) location else URL(URL(url), location).toString()
                    continue
                }
                break
            }

            if (code == 416) {
                conn.disconnect()
                target.delete()
                return@withContext DownloadResult(
                    id, false, 0, "HTTP 416: range $existing- not satisfiable; partial file removed, retry",
                )
            }
            if (code != 200 && code != 206) {
                val err = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                conn.disconnect()
                return@withContext DownloadResult(id, false, existing, "HTTP $code: ${err.take(300)}")
            }

            val append = code == 206 && existing > 0
            val base = if (append) existing else 0L
            if (!append) target.delete()

            val contentLength = conn.contentLengthLong
            val total = when {
                contentLength > 0 && append -> base + contentLength
                contentLength > 0 -> contentLength
                expected > 0 -> expected
                else -> -1L
            }

            var written = base
            FileOutputStream(target, append).use { out ->
                conn.inputStream.use { input ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        written += n
                        onProgress(written, total)
                    }
                }
            }
            conn.disconnect()
            return@withContext finish(id, target, file, expected)
        } catch (t: Throwable) {
            if (t is kotlinx.coroutines.CancellationException) throw t
            return@withContext DownloadResult(
                id, false, if (target.isFile) target.length() else 0L,
                "${t::class.java.simpleName}: ${t.message}",
            )
        }
    }

    override suspend fun verify(id: String, sha256: String): Boolean = withContext(Dispatchers.IO) {
        val f = File(dir, id)
        f.isFile && sha256Of(f).equals(sha256, ignoreCase = true)
    }

    override suspend fun delete(id: String) = withContext(Dispatchers.IO) {
        val f = File(dir, id)
        if (f.exists() && !f.delete()) {
            throw IOException("failed to delete ${f.absolutePath}")
        }
    }

    override fun usage(): StorageUsage {
        val used = (dir.listFiles() ?: emptyArray()).filter { it.isFile }.sumOf { it.length() }
        return StorageUsage(usedBytes = used, freeBytes = dir.usableSpace)
    }

    /** 로컬 파일의 SHA-256. UI 가 검증값을 그대로 보여줄 때 쓴다(파일 없으면 null). */
    fun localSha256(id: String): String? {
        val f = File(dir, id)
        return if (f.isFile) sha256Of(f) else null
    }

    /** models 디렉터리(읽기 전용 조회용). */
    fun directory(): File = dir

    private fun open(url: String, rangeStart: Long): HttpURLConnection =
        (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            instanceFollowRedirects = false
            setRequestProperty("Accept-Encoding", "identity")
            setRequestProperty("User-Agent", "ondevice-llm-catalog/1.0")
            if (rangeStart > 0) setRequestProperty("Range", "bytes=$rangeStart-")
        }

    private fun resolveUrl(file: RepoFile): String {
        val encodedPath = file.path.split('/').joinToString("/") {
            URLEncoder.encode(it, "UTF-8").replace("+", "%20")
        }
        return "$baseUrl/${file.repoId}/resolve/main/$encodedPath"
    }

    private fun finish(id: String, target: File, file: RepoFile, expected: Long): DownloadResult {
        val bytes = if (target.isFile) target.length() else 0L
        val sizeOk = expected <= 0 || bytes == expected
        val actualSha = if (target.isFile) sha256Of(target) else null
        val shaOk = file.sha256.isNullOrBlank() || actualSha.equals(file.sha256, ignoreCase = true)
        val ok = sizeOk && shaOk

        val reason = if (ok) {
            null
        } else {
            val parts = ArrayList<String>()
            if (!sizeOk) parts += "size mismatch: expected=$expected actual=$bytes"
            if (!shaOk) parts += "sha256 mismatch: expected=${file.sha256} actual=$actualSha"
            parts.joinToString("; ").also {
                // 잘못된 파일은 모델로 쓰이지 않도록 지운다. 다음 다운로드는 처음부터 시작한다.
                if (target.isFile) target.delete()
            }
        }
        return DownloadResult(id = id, ok = ok, bytes = bytes, reason = reason)
    }

    companion object {
        /**
         * E-6 저장소 토글.
         * - `true` (처리 기본값): `filesDir/models` — 내부 저장소.
         * - `false` (기준선): `getExternalFilesDir(null)/models` — 외부 저장소.
         *
         * A/B 는 APK 빌드 시 이 값을 바꾸거나, 기기에서 아래 시스템 프로퍼티로
         * 앱 프로세스 시작 전에 뒤집는다. 어느 쪽이든 같은 코드 경로다.
         */
        @Volatile
        var E6_INTERNAL_STORAGE: Boolean = readInternalStorageFlag()

        private const val ENV_E6 = "ONDEVICE_LLM_E6_INTERNAL"

        /** `ONDEVICE_LLM_E6_INTERNAL=0|false` 이면 기준선(외부), 그 외에는 내부. */
        private fun readInternalStorageFlag(): Boolean {
            val raw = System.getenv(ENV_E6)?.trim()?.lowercase()
            return !(raw == "0" || raw == "false" || raw == "off" || raw == "no")
        }

        /** E-6: 현재 플래그가 고르는 models 디렉터리. 없다면 만든다. */
        fun modelsDir(context: Context): File =
            if (E6_INTERNAL_STORAGE) {
                // E-6 treatment: app-private internal storage.
                File(context.filesDir, "models").apply { mkdirs() }
            } else {
                // E-6 baseline: external storage. This literal is the reference
                // line checked by scripts/exp/e/check/check-e-c6.ps1.
                File(context.getExternalFilesDir(null) ?: context.filesDir, "models").apply { mkdirs() }
            }

        /**
         * E-6 내부 복사 경로. 외부 저장소의 모델 파일을 `filesDir/models` 로 복사한다.
         * 이름과 크기가 같은 파일은 이미 복사된 것으로 보고 건너뛴다. 복사 실패 시
         * 원본을 지우지 않는다(모델 유실 방지). 실패는 조용히 넘기고 다음 파일로 간다.
         */
        fun copyExternalModelsToInternal(context: Context) {
            val externalRoot = context.getExternalFilesDir(null) ?: return
            val external = File(externalRoot, "models")
            val internal = File(context.filesDir, "models")
            if (!external.isDirectory || external.absolutePath == internal.absolutePath) return
            internal.mkdirs()
            val sources = external.listFiles() ?: return
            for (src in sources) {
                if (!src.isFile) continue
                val dst = File(internal, src.name)
                if (dst.isFile && dst.length() == src.length()) continue
                try {
                    src.copyTo(dst, overwrite = true)
                } catch (_: Throwable) {
                    // Keep the external copy; a failed migration must not lose data.
                }
            }
        }
    }
}

/** 저장 파일명: `<repo 의 / 와 구분자>__<파일 경로>`. repo 가 달라도 충돌하지 않게 한다. */
fun fileNameFor(repoId: String, path: String): String =
    (repoId + "__" + path).replace('/', '_').replace('\\', '_')

private fun sha256Of(file: File): String {
    val digest = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
        val buf = ByteArray(256 * 1024)
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            digest.update(buf, 0, n)
        }
    }
    return digest.digest().joinToString("") { "%02x".format(it) }
}
