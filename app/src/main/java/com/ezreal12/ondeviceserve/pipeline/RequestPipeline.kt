package com.ezreal12.ondeviceserve.pipeline

import com.ezreal12.ondeviceserve.engine.ChatRequest
import com.ezreal12.ondeviceserve.engine.TokenEvent
import kotlinx.coroutines.flow.Flow

/**
 * M4: 큐·동시성·타임아웃·배치 정책.
 * 설계: docs/11-llm-serving-app/00-DESIGN.md §4-1, §4-2 (M4).
 *
 * 구현 클래스는 아직 없다. 이 파일은 계약(interface)만 정의한다.
 */
interface RequestPipeline {
    fun submit(req: ChatRequest): Flow<TokenEvent>
}
