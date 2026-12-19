package com.ezreal12.ondeviceserve.experiment.hooks

import com.ezreal12.ondeviceserve.experiment.ExperimentHook
import com.ezreal12.ondeviceserve.experiment.GenContext

/**
 * 대조군: 아무 것도 하지 않는다. 생성은 maxTokens 까지 그대로 진행된다.
 * 실험에서 "기준선" variant 로 쓰인다.
 */
class NoOpHook : ExperimentHook {
    override val id: String = "noop"
}
