package com.ezreal12.ondeviceserve.catalog

import android.util.Log
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/**
 * [ModelCatalog] 의 HF 구현. 스키마 근거: docs/11-llm-serving-app/research/hf/U1-hf-api.md
 *
 * - 목록: `GET /api/models?search=<q>&filter=gguf&limit=N` -> JSON 배열.
 *   목록 응답에는 `siblings` 가 없다(파일은 상세에서만).
 * - 상세: `GET /api/models/<repo>?blobs=true` -> 객체. 파일은 `siblings[]` 중
 *   `rfilename` 이 `.gguf` 인 항목만. 크기는 `size`(바이트), 해시는 `lfs.sha256`.
 * - 익명 401 은 "비공개 또는 미존재"다. 200 이 아니면 예외로 올려 UI 가 원문을 표시한다.
 *
 * 고정 데이터 없음: 모든 값은 호출 응답에서 읽는다.
 */
class HfCatalogImpl(
    private val baseUrl: String = "https://huggingface.co",
    private val timeoutMs: Int = 20_000,
) : ModelCatalog {

    override suspend fun search(query: CatalogQuery): List<CatalogEntry> = withContext(Dispatchers.IO) {
        val text = query.text.trim()
        val url = buildString {
            append(baseUrl)
            append("/api/models?search=")
            append(URLEncoder.encode(text, "UTF-8"))
            if (query.ggufOnly) append("&filter=gguf")
            append("&limit=").append(query.limit.coerceIn(1, 100))
        }
        val body = httpGet(url)
        val arr = JSONArray(body)
        val preview = ArrayList<String>(minOf(arr.length(), 20))
        for (i in 0 until minOf(arr.length(), 20)) {
            val o = arr.optJSONObject(i) ?: continue
            val pid = o.optString("id", "").ifBlank { o.optString("modelId", "") }
            if (pid.isNotBlank()) preview += pid
        }
        Log.i("CATALOG", "CATALOG_SEARCH_RESULT query=$text count=${arr.length()} ids=${preview.size}")
        preview.forEachIndexed { idx, pid -> Log.i("CATALOG", "CATALOG_SEARCH_ID index=$idx id=$pid") }
        val out = ArrayList<CatalogEntry>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val id = o.optString("id", "").ifBlank { o.optString("modelId", "") }
            if (id.isBlank()) continue
            out += CatalogEntry(
                repoId = id,
                modelName = id.substringAfterLast('/'),
                downloads = if (o.has("downloads") && !o.isNull("downloads")) o.optLong("downloads") else null,
                license = licenseFrom(o.optJSONArray("tags")),
            )
        }
        out
    }

    override suspend fun files(repo: String): List<RepoFile> = withContext(Dispatchers.IO) {
        val body = httpGet("$baseUrl/api/models/$repo?blobs=true")
        val root = JSONObject(body)
        val siblings = root.optJSONArray("siblings") ?: JSONArray()
        val out = ArrayList<RepoFile>()
        for (i in 0 until siblings.length()) {
            val s = siblings.optJSONObject(i) ?: continue
            val path = s.optString("rfilename", "")
            if (!path.endsWith(".gguf", ignoreCase = true)) continue
            val lfs = s.optJSONObject("lfs")
            val size = when {
                s.has("size") && !s.isNull("size") -> s.optLong("size")
                lfs != null && lfs.has("size") -> lfs.optLong("size")
                else -> 0L
            }
            val sha = lfs?.optString("sha256")?.takeIf { it.isNotBlank() && it != "null" }
            out += RepoFile(
                repoId = repo,
                path = path,
                sizeBytes = size,
                sha256 = sha,
                quantization = quantizationFrom(path),
            )
        }
        out
    }

    private fun licenseFrom(tags: JSONArray?): String? {
        if (tags == null) return null
        for (i in 0 until tags.length()) {
            val t = tags.optString(i, "")
            if (t.startsWith("license:")) return t.removePrefix("license:")
        }
        return null
    }

    private fun httpGet(url: String): String {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = timeoutMs
            readTimeout = timeoutMs
            setRequestProperty("Accept", "application/json")
            setRequestProperty("User-Agent", "ondevice-llm-catalog/1.0")
        }
        try {
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            Log.i("CATALOG", "CATALOG_HTTP url=$url status=$code bytes=${body.length}")
            if (code !in 200..299) {
                throw IOException("HTTP $code for $url: ${body.take(300)}")
            }
            return body
        } finally {
            conn.disconnect()
        }
    }
}

private val QUANT_REGEX =
    Regex("(?i)(IQ[0-9]+_[A-Z0-9]+|Q[0-9]+(?:_[A-Z0-9]+)*|BF16|F16|F32)")

/** 파일명에서 양자화 표기를 뽑는다(없으면 null). 파일명만으로 본체/보조 파일을 구분하지 않는다. */
internal fun quantizationFrom(path: String): String? {
    val name = path.substringAfterLast('/')
    return QUANT_REGEX.find(name)?.value?.uppercase()
}
