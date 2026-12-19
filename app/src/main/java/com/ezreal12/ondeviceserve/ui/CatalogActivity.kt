package com.ezreal12.ondeviceserve.ui

import android.app.Activity
import android.os.Bundle
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.ezreal12.ondeviceserve.catalog.CatalogEntry
import com.ezreal12.ondeviceserve.catalog.CatalogQuery
import com.ezreal12.ondeviceserve.catalog.HfCatalogImpl
import com.ezreal12.ondeviceserve.catalog.ModelStoreImpl
import com.ezreal12.ondeviceserve.catalog.RepoFile
import com.ezreal12.ondeviceserve.catalog.fileNameFor
import java.io.File
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

/**
 * 모델 관리 화면(M3, F1~F3).
 *
 * - 검색: HF `/api/models?...&filter=gguf` 실시간 호출. 결과 건수를 그대로 표시한다.
 * - 파일: `/api/models/<repo>?blobs=true` 의 `siblings[]` 중 `.gguf` 만. 크기·sha256 표시.
 * - 다운로드: `getExternalFilesDir(null)/models` 에 저장. 진행률은 실제 수신 바이트.
 *   완료 후 로컬 SHA-256 을 계산해 HF `lfs.sha256` 과 비교한다(불일치면 실패로 표시).
 * - 삭제: 파일 삭제 후 `exists()` 재확인 결과를 표시한다.
 *
 * 자동화(검증용, 모두 실제 호출):
 * `adb shell am start -n com.ezreal12.ondeviceserve/.ui.CatalogActivity \
 *    --es search "Llama-3.2-1B"` : 검색만
 * `--es autodownload "repoId|rfilename"` : 파일 조회 후 그 파일을 실제 다운로드
 * `--es autodelete "<로컬 id>"` : 실제 삭제
 *
 * logcat tag "CATALOG" 에 검색 건수·다운로드 크기·SHA 비교·삭제 전후 존재 여부를 남긴다.
 * 하드코딩된 목록·진행률·해시는 없다.
 */
class CatalogActivity : Activity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val catalog = HfCatalogImpl()
    private val store by lazy { ModelStoreImpl(this) }

    private lateinit var searchInput: EditText
    private lateinit var searchStatus: TextView
    private lateinit var resultsContainer: LinearLayout
    private lateinit var progressView: TextView
    private lateinit var localHeader: TextView
    private lateinit var localContainer: LinearLayout

    private var downloadJob: Job? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildRoot())
        refreshLocal()

        val searchExtra = intent?.getStringExtra(EXTRA_SEARCH)
        val repoExtra = intent?.getStringExtra(EXTRA_REPO)
        val autoDownload = intent?.getStringExtra(EXTRA_AUTODOWNLOAD)
        val autoDelete = intent?.getStringExtra(EXTRA_AUTODELETE)

        scope.launch {
            if (!searchExtra.isNullOrBlank()) {
                searchInput.setText(searchExtra)
                runSearch(searchExtra)
            }
            if (!repoExtra.isNullOrBlank()) {
                loadFiles(repoExtra)
            }
            if (!autoDownload.isNullOrBlank()) {
                val repo = autoDownload.substringBefore('|').trim()
                val path = autoDownload.substringAfter('|', "").trim()
                if (repo.isEmpty() || path.isEmpty()) {
                    progressView.text = "autodownload 형식 오류: repoId|rfilename 이 필요합니다"
                } else {
                    downloadNamed(repo, path)
                }
            }
            if (!autoDelete.isNullOrBlank()) {
                deleteLocal(autoDelete)
            }
        }
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    // ---------------------------------------------------------------- 화면

    private fun buildRoot(): ScrollView {
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
        }

        column.addView(sectionLabel("모델 검색 (Hugging Face · GGUF)"))
        searchInput = EditText(this).apply {
            setSingleLine(true)
            setText(DEFAULT_QUERY)
        }
        column.addView(searchInput, matchWidth())

        val searchButton = Button(this).apply { text = "검색" }
        searchButton.setOnClickListener { scope.launch { runSearch(searchInput.text.toString()) } }
        column.addView(searchButton, matchWidth(topMargin = 6))

        searchStatus = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(searchStatus, matchWidth(topMargin = 8))

        resultsContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        column.addView(resultsContainer, matchWidth())

        column.addView(sectionLabel("다운로드 진행 / 결과", topMargin = 12))
        progressView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(progressView, matchWidth())

        column.addView(sectionLabel("내 모델 (getExternalFilesDir/models)", topMargin = 16))
        localHeader = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(localHeader, matchWidth())

        localContainer = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        column.addView(localContainer, matchWidth())

        val refreshButton = Button(this).apply { text = "새로고침" }
        refreshButton.setOnClickListener { refreshLocal() }
        column.addView(refreshButton, matchWidth(topMargin = 8))

        return ScrollView(this).apply { addView(column) }
    }

    private fun sectionLabel(text: String, topMargin: Int = 0): TextView =
        TextView(this).apply {
            this.text = text
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            setPadding(0, dp(topMargin), 0, dp(4))
        }

    private fun matchWidth(topMargin: Int = 0): LinearLayout.LayoutParams =
        LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { this.topMargin = dp(topMargin) }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    // ---------------------------------------------------------------- 검색 / 파일

    private suspend fun runSearch(rawQuery: String) {
        val query = rawQuery.trim()
        if (query.isEmpty()) {
            searchStatus.text = "검색어를 입력하세요"
            return
        }
        searchStatus.text = "검색 중: $query"
        resultsContainer.removeAllViews()
        try {
            val entries = catalog.search(CatalogQuery(text = query, ggufOnly = true, limit = 20))
            searchStatus.text = "검색 결과 ${entries.size}건 · query=$query"
            Log.i(TAG, "CATALOG_SEARCH query=$query count=${entries.size}")
            for (e in entries) addEntryRow(e)
        } catch (t: Throwable) {
            if (t is kotlinx.coroutines.CancellationException) throw t
            searchStatus.text = "검색 실패: ${t::class.java.simpleName}: ${t.message}"
            Log.e(TAG, "CATALOG_SEARCH_FAILED query=$query error=${t::class.java.name}: ${t.message}")
        }
    }

    private fun addEntryRow(entry: CatalogEntry) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), 0, dp(8))
        }
        row.addView(TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = buildString {
                append(entry.repoId)
                append("\n downloads=").append(entry.downloads ?: "-")
                append("  license=").append(entry.license ?: "-")
            }
        })
        val open = Button(this).apply { text = "파일 보기" }
        open.setOnClickListener { scope.launch { loadFiles(entry.repoId) } }
        row.addView(open)
        resultsContainer.addView(row, matchWidth())
    }

    private suspend fun loadFiles(repo: String) {
        searchStatus.text = "파일 조회 중: $repo"
        try {
            val files = catalog.files(repo)
            val small = files.count { it.sizeBytes in 1..MAX_DOWNLOAD_BYTES }
            Log.i(TAG, "CATALOG_FILES repo=$repo gguf=${files.size} small_le_100mb=$small")
            resultsContainer.removeAllViews()
            resultsContainer.addView(sectionLabel("$repo · gguf ${files.size}개 (100MB 이하 $small)"))
            if (files.isEmpty()) {
                resultsContainer.addView(TextView(this).apply {
                    setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                    text = "이 저장소에 .gguf 파일이 없습니다"
                })
                return
            }
            for (f in files.sortedBy { it.sizeBytes }) addFileRow(f)
        } catch (t: Throwable) {
            if (t is kotlinx.coroutines.CancellationException) throw t
            searchStatus.text = "파일 조회 실패: ${t::class.java.simpleName}: ${t.message}"
            Log.e(TAG, "CATALOG_FILES_FAILED repo=$repo error=${t::class.java.name}: ${t.message}")
        }
    }

    private fun addFileRow(file: RepoFile) {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(6), 0, dp(6))
        }
        row.addView(TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = buildString {
                append(file.path)
                append("\n ").append(mib(file.sizeBytes)).append("  quant=").append(file.quantization ?: "-")
                append("\n sha256=").append(file.sha256 ?: "(LFS 아님 · 없음)")
            }
        })
        val download = Button(this).apply { text = "다운로드" }
        download.setOnClickListener { startDownload(file) }
        row.addView(download)
        resultsContainer.addView(row, matchWidth())
    }

    // ---------------------------------------------------------------- 다운로드 / 삭제

    private fun startDownload(file: RepoFile) {
        if (downloadJob?.isActive == true) {
            progressView.text = "이미 다운로드 중입니다"
            return
        }
        downloadJob = scope.launch { doDownload(file) }
    }

    /** 자동화: repo 를 조회해 path 와 정확히 일치하는 파일만 다운로드한다(없으면 실패 기록). */
    private suspend fun downloadNamed(repo: String, path: String) {
        progressView.text = "파일 조회 중: $repo"
        try {
            val files = catalog.files(repo)
            Log.i(TAG, "CATALOG_FILES repo=$repo gguf=${files.size} requested=$path")
            val target = files.firstOrNull { it.path == path }
            if (target == null) {
                progressView.text = "다운로드 대상 없음: $path (repo=$repo, gguf=${files.size})"
                Log.e(TAG, "CATALOG_DOWNLOAD_NOT_FOUND repo=$repo path=$path gguf=${files.size}")
                return
            }
            doDownload(target)
        } catch (t: Throwable) {
            if (t is kotlinx.coroutines.CancellationException) throw t
            progressView.text = "다운로드 준비 실패: ${t::class.java.simpleName}: ${t.message}"
            Log.e(TAG, "CATALOG_DOWNLOAD_PREP_FAILED repo=$repo path=$path error=${t.javaClass.name}: ${t.message}")
        }
    }

    private suspend fun doDownload(file: RepoFile) {
        val id = fileNameFor(file.repoId, file.path)
        progressView.text = "다운로드 시작: $id (예상 ${mib(file.sizeBytes)})"
        Log.i(TAG, "CATALOG_DOWNLOAD_START id=$id expected=${file.sizeBytes} sha256=${file.sha256}")

        var nextLog = 25
        val result = try {
            store.download(file) { done, total ->
                val pct = if (total > 0) ((done * 100) / total).toInt() else -1
                if (pct >= nextLog) {
                    Log.i(TAG, "CATALOG_PROGRESS id=$id done=$done total=$total pct=$pct")
                    nextLog = (pct / 25 + 1) * 25
                }
                runOnUiThread {
                    progressView.text = if (pct >= 0) {
                        "다운로드 중: $id  $done / $total bytes ($pct%)"
                    } else {
                        "다운로드 중: $id  $done bytes"
                    }
                }
            }
        } catch (t: Throwable) {
            if (t is kotlinx.coroutines.CancellationException) throw t
            progressView.text = "다운로드 예외: ${t::class.java.simpleName}: ${t.message}"
            Log.e(TAG, "CATALOG_DOWNLOAD_EXCEPTION id=$id error=${t.javaClass.name}: ${t.message}")
            return
        }

        val shaMatch = if (!file.sha256.isNullOrBlank()) store.verify(id, file.sha256) else null
        val actualSha = store.localSha256(id)
        val absolute = File(store.directory(), id).absolutePath
        val summary = buildString {
            append("다운로드 결과: ok=").append(result.ok)
            append("  bytes=").append(result.bytes).append(" / expected=").append(file.sizeBytes)
            append("\n sha_match=").append(shaMatch).append("  path=").append(absolute)
            if (!result.reason.isNullOrBlank()) append("\n reason=").append(result.reason)
        }
        progressView.text = summary
        Log.i(
            TAG,
            "CATALOG_DOWNLOAD id=$id ok=${result.ok} bytes=${result.bytes} expected=${file.sizeBytes} " +
                "sha_expected=${file.sha256} sha_actual=$actualSha sha_match=$shaMatch " +
                "path=$absolute reason=${result.reason}",
        )
        refreshLocal()
    }

    private fun deleteLocal(id: String) {
        scope.launch {
            val f = File(store.directory(), id)
            val existedBefore = f.exists()
            val sizeBefore = if (existedBefore) f.length() else 0L
            val usedBefore = store.usage().usedBytes
            try {
                store.delete(id)
            } catch (t: Throwable) {
                Log.e(TAG, "CATALOG_DELETE_FAILED id=$id error=${t.javaClass.name}: ${t.message}")
                progressView.text = "삭제 실패: $id  ${t::class.java.simpleName}: ${t.message}"
                refreshLocal()
                return@launch
            }
            val existsAfter = File(store.directory(), id).exists()
            val usedAfter = store.usage().usedBytes
            val line = "삭제 결과: id=$id  existed_before=$existedBefore  exists_after=$existsAfter" +
                "  used_before=$usedBefore  used_after=$usedAfter"
            progressView.text = line
            Log.i(
                TAG,
                "CATALOG_DELETE id=$id existed_before=$existedBefore size_before=$sizeBefore " +
                    "exists_after=$existsAfter used_before=$usedBefore used_after=$usedAfter",
            )
            refreshLocal()
        }
    }

    private fun refreshLocal() {
        val files = (store.directory().listFiles() ?: emptyArray())
            .filter { it.isFile }
            .sortedBy { it.name }
        val usage = store.usage()
        localHeader.text = "내 모델 ${files.size}개 · 사용 ${usage.usedBytes} bytes · 남은 ${usage.freeBytes} bytes"
        localContainer.removeAllViews()
        if (files.isEmpty()) {
            localContainer.addView(TextView(this).apply {
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                text = "저장된 모델 없음"
            })
            return
        }
        for (f in files) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(0, dp(6), 0, dp(6))
            }
            row.addView(TextView(this).apply {
                setTextIsSelectable(true)
                setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
                text = "${f.name}\n ${f.length()} bytes"
            })
            val delete = Button(this).apply { text = "삭제" }
            delete.setOnClickListener { deleteLocal(f.name) }
            row.addView(delete)
            localContainer.addView(row, matchWidth())
        }
    }

    private fun mib(bytes: Long): String =
        String.format(Locale.ROOT, "%.1f MiB (%d bytes)", bytes / 1048576.0, bytes)

    private companion object {
        const val TAG = "CATALOG"
        const val EXTRA_SEARCH = "search"
        const val EXTRA_REPO = "repo"
        const val EXTRA_AUTODOWNLOAD = "autodownload"
        const val EXTRA_AUTODELETE = "autodelete"
        const val MAX_DOWNLOAD_BYTES = 100L * 1024 * 1024
        const val DEFAULT_QUERY = "Llama-3.2-1B"
    }
}
