package com.ezreal12.ondeviceserve.http

import java.io.File
import java.security.MessageDigest
import org.json.JSONObject

/**
 * `files/config.json` 의 최상위 `apiKey` 값으로 `Authorization: Bearer <key>` 를 검증한다.
 *
 * - 키가 없거나 파일을 읽을 수 없으면 **모든 `/v1/` 하위 요청을 거절**한다(빈 키를 통과시키지 않는다).
 * - 키 회전을 반영하려고 파일의 mtime/size 가 바뀌면 다시 읽는다.
 * - 비교는 [MessageDigest.isEqual] 로 길이·내용 타이밍 차이를 줄인다.
 *
 * config.json 스키마의 소유자는 다른 모듈(설정 저장)이며, 이 클래스는 `apiKey` 한 필드만 읽는다.
 */
class ApiKeyAuth(private val configFile: File) {

    private var cachedKey: String? = null
    private var cachedModified: Long = Long.MIN_VALUE
    private var cachedSize: Long = Long.MIN_VALUE
    private var cachedRead = false

    /**
     * `files/config.json` 경로. 루프백 전용 `/admin/state` 가 설정 스냅샷을 읽는 데 쓴다.
     * 키 검증 로직과 무관하므로 파일을 읽지 않고 경로만 넘긴다.
     */
    fun configSnapshotFile(): File = configFile
    /** 현재 설정된 API 키. 파일이 없거나 `apiKey` 가 비어 있으면 null. */
    fun currentKey(): String? {
        synchronized(this) {
            val exists = configFile.isFile
            val modified = if (exists) configFile.lastModified() else 0L
            val size = if (exists) configFile.length() else 0L
            if (cachedRead && modified == cachedModified && size == cachedSize) {
                return cachedKey
            }
            cachedKey = if (exists) readKey(configFile) else null
            cachedModified = modified
            cachedSize = size
            cachedRead = true
            return cachedKey
        }
    }

    /** 헤더 문자열 전체(`Bearer ...`)를 검사한다. */
    fun authorize(authorizationHeader: String?): Boolean {
        val expected = currentKey() ?: return false
        val presented = extractBearer(authorizationHeader) ?: return false
        return constantTimeEquals(expected, presented)
    }

    private fun readKey(file: File): String? = try {
        val root = JSONObject(file.readText(Charsets.UTF_8))
        val raw = if (root.has("apiKey") && !root.isNull("apiKey")) root.get("apiKey") else null
        val key = raw as? String
        key?.trim()?.takeIf { it.isNotEmpty() }
    } catch (t: Throwable) {
        // 읽기/파싱 실패는 "키 없음"과 같게 처리한다. 통과시키는 쪽으로 넘어가지 않는다.
        null
    }

    companion object {
        const val BEARER_PREFIX = "Bearer "

        /** `Bearer <key>` 에서 key 만 꺼낸다. 스킴이 다르거나 비어 있으면 null. */
        fun extractBearer(header: String?): String? {
            if (header == null) return null
            val trimmed = header.trim()
            if (!trimmed.regionMatches(0, BEARER_PREFIX, 0, BEARER_PREFIX.length, ignoreCase = true)) {
                return null
            }
            if (trimmed.length <= BEARER_PREFIX.length) return null
            return trimmed.substring(BEARER_PREFIX.length).trim().takeIf { it.isNotEmpty() }
        }

        private fun constantTimeEquals(expected: String, presented: String): Boolean {
            val left = expected.toByteArray(Charsets.UTF_8)
            val right = presented.toByteArray(Charsets.UTF_8)
            return MessageDigest.isEqual(left, right)
        }
    }
}
