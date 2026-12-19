package com.ezreal12.ondeviceserve.experiment.hooks

import com.ezreal12.ondeviceserve.experiment.ExperimentHook
import com.ezreal12.ondeviceserve.experiment.GenContext

/**
 * 디코드 조각에 개행(`\n`)이 나오면 생성을 끝낸다.
 *
 * 엔진 제약(LlamaEngine KDoc 4): JNI 브리지에 중단 API 가 없어 네이티브 루프는 멈추지 못한다.
 * 그래서 중단 지점을 수집자(ExperimentRunner)로 옮겼다. 이 훅이 true 를 돌려주면 수집자가
 * Flow 수집을 즉시 끝내고, 그 때까지 받은 조각만 [com.ezreal12.ondeviceserve.metrics.RequestRecord]
 * 에 기록한다. 따라서 기록되는 response_text 와 completion_tokens 는 NoOpHook 보다 짧다(실제 차이).
 *
 * 대조군과의 차이가 측정되는 값: completion_tokens, decode_tok_per_s, response_text 길이.
 */
class StopAtNewlineHook : ExperimentHook {
    override val id: String = "stop_at_newline"

    override suspend fun onTokenChunk(ctx: GenContext, chunk: String): Boolean = chunk.indexOf('\n') >= 0
}
