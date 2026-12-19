package com.ezreal12.ondeviceserve.ui

import android.app.Activity
import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.util.TypedValue
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import java.io.File
import org.json.JSONObject

/**
 * F2: HF API 키 저장 화면.
 *
 * - 입력칸은 마스킹(`TYPE_TEXT_VARIATION_PASSWORD`)으로 표시하고, 저장 버튼을 누르면
 *   `files/config.json` 의 `hfApiKey` 필드에 값을 쓴다(다른 최상위 필드는 보존).
 * - 저장 후에는 **앞 4자와 길이만** 상태 줄에 표시한다. 전체 키는 화면에도 로그에도 남기지 않는다.
 * - 로그에는 키 값을 절대 쓰지 않는다(이벤트 이름만 남긴다). 네트워크 Authorization 헤더도 로그 대상이 아니다.
 *
 * 자동화 힌트:
 * `adb shell am start -n com.ezreal12.ondeviceserve/.ui.SettingsActivity` 후 입력칸이 생성 시 포커스를
 * 받으므로 `adb shell input text <key>` → 저장 버튼 탭으로 UI 경로 그대로 저장할 수 있다.
 */
class SettingsActivity : Activity() {

    private lateinit var statusView: TextView
    private lateinit var hfKeyInput: EditText
    private lateinit var saveButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildRoot())
        renderStatus()

        saveButton.setOnClickListener { saveKey() }

        // adb `input text` 자동화가 바로 입력칸으로 들어가도록 포커스를 준다(soft keyboard 는 띄우지 않는다).
        hfKeyInput.requestFocus()
    }

    // ---------------------------------------------------------------- 화면 구성

    private fun buildRoot(): ScrollView {
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(16), dp(16), dp(16))
        }

        column.addView(sectionLabel("Hugging Face API 키"))
        statusView = TextView(this).apply {
            setTextIsSelectable(true)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f)
            text = ""
        }
        column.addView(statusView, matchWidth())

        column.addView(sectionLabel("새 키 입력 (마스킹)", topMargin = 16))
        hfKeyInput = EditText(this).apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            setSingleLine(true)
            hint = "hf_..."
        }
        column.addView(hfKeyInput, matchWidth())

        saveButton = Button(this).apply { text = "저장" }
        column.addView(saveButton, matchWidth(topMargin = 12))

        column.addView(
            sectionLabel(
                "저장 위치: files/config.json 의 hfApiKey 필드. " +
                    "저장 후에는 앞 4자와 길이만 표시합니다.",
                topMargin = 24,
            ),
        )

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

    // ---------------------------------------------------------------- 저장

    private fun saveKey() {
        val key = hfKeyInput.text.toString().trim()
        if (key.isEmpty()) {
            statusView.text = "저장 실패: 키가 비어 있습니다."
            return
        }
        val ok = try {
            writeHfKey(File(filesDir, CONFIG_FILE_NAME), key)
            true
        } catch (t: Throwable) {
            // 키 값은 메시지에 넣지 않는다(예외 메시지에도 키가 없도록 값 대신 타입만).
            Log.e(TAG, "HF_SETTINGS_SAVE_FAILED ${t::class.java.name}")
            statusView.text = "저장 실패: ${t::class.java.name}"
            false
        }
        if (ok) {
            Log.i(TAG, "HF_SETTINGS_SAVED present=true")
            // 저장 후 입력칸을 비워 전체 키가 화면에 남지 않게 한다.
            hfKeyInput.setText("")
            renderStatus()
        }
    }

    /** config.json 을 읽어 hfApiKey 만 갱신한다. 기존 최상위 필드(apiKey 등)는 보존한다. */
    private fun writeHfKey(file: File, key: String) {
        val root = if (file.isFile) {
            try {
                JSONObject(file.readText(Charsets.UTF_8))
            } catch (t: Throwable) {
                JSONObject()
            }
        } else {
            JSONObject()
        }
        root.put("hfApiKey", key)
        file.parentFile?.mkdirs()
        file.writeText(root.toString(2), Charsets.UTF_8)
    }

    /** 저장된 키가 있으면 앞 4자와 길이만 표시한다. 없으면 미저장 안내. */
    private fun renderStatus() {
        val key = try {
            readHfKey(File(filesDir, CONFIG_FILE_NAME))
        } catch (t: Throwable) {
            Log.e(TAG, "HF_SETTINGS_READ_FAILED ${t::class.java.name}")
            ""
        }
        statusView.text = if (key.isEmpty()) {
            "상태: 저장된 키 없음"
        } else {
            "상태: 저장됨  prefix=${key.take(4)}…  len=${key.length}"
        }
    }

    /** config.json 의 hfApiKey 를 읽는다. 파일/필드가 없으면 빈 문자열. */
    private fun readHfKey(file: File): String {
        if (!file.isFile) return ""
        return try {
            val root = JSONObject(file.readText(Charsets.UTF_8))
            if (root.has("hfApiKey") && !root.isNull("hfApiKey")) {
                root.optString("hfApiKey", "").trim()
            } else {
                ""
            }
        } catch (t: Throwable) {
            ""
        }
    }

    private companion object {
        const val TAG = "HF_SETTINGS"
        const val CONFIG_FILE_NAME = "config.json"
    }
}
