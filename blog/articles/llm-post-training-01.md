---
layout: tech-note
blog_post: true
title: "LLM Post-training (1): From SFT to Reinforcement Learning"
description: "Maximum Likelihood Estimation 관점에서 SFT의 학습 원리와 한계를 살펴보고, Reward 기반 Reinforcement Learning이 LLM과 Coding Agent 학습에 어떻게 적용되는지 정리한다."
category: post-training
category_label: Post-training
tags: [LLM, SFT, Reinforcement Learning, RLHF, RLVR, Agentic RL]
date: 2026-12-28
status: Note
permalink: /blog/articles/llm-post-training-01/
---

LLM의 성능을 개선하기 위해 Supervised Fine-tuning(SFT)과 Reinforcement Learning(RL)을 사용한다. 두 방법 모두 모델의 파라미터를 업데이트하지만, 무엇을 학습 신호로 사용하며 어떤 목표를 최적화하는지에 근본적인 차이가 있다.

이번 글에서는 SFT의 학습 원리에서 출발해 RL이 필요한 이유를 살펴보고, 일반적인 LLM에서 Coding Agent까지 이러한 학습 방법이 어떻게 확장되는지 정리한다.

## 1. LLM Training Pipeline

LLM의 학습 과정은 크게 Pre-training과 Post-training으로 구분할 수 있다.

Pre-training에서는 대규모 텍스트 데이터를 이용해 다음 Token을 예측하는 능력을 학습한다. 이를 통해 언어적 패턴, 지식, 추론 능력 등이 형성된다. 하지만 다음 Token을 잘 예측하는 모델이 반드시 사용자의 의도를 정확하게 이해하거나 특정 Task를 성공적으로 수행하는 것은 아니다.

Post-training은 이러한 Base Model의 행동과 능력을 목표에 맞게 개선하는 과정이다.

| 방법 | 학습 신호 | 목적 |
| --- | --- | --- |
| Supervised Fine-tuning (SFT) | Demonstration | 원하는 행동의 예시 학습 |
| Reinforcement Learning (RL) | Reward | 기대 Reward 최대화 |
| Direct Preference Optimization (DPO) | Preference Pair | 선호 데이터에 기반한 직접 최적화 |

SFT 이후 RL을 적용하는 것이 대표적인 학습 방식이지만, 모든 LLM이 동일한 학습 Pipeline을 사용하는 것은 아니다.

## 2. Supervised Fine-tuning (SFT)

SFT는 입력과 이에 대응하는 Target Response로 구성된 데이터셋을 이용해 모델을 학습하는 방법이다.

### 2.1. Training Dataset

SFT Dataset은 일반적으로 다음과 같이 표현할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="script">D</mi><mo>=</mo><msubsup><mrow><mo>{</mo><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>,</mo><msub><mi>y</mi><mi>i</mi></msub><mo>)</mo><mo>}</mo></mrow><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></msubsup></mrow></math></div>

- xᵢ: Instruction 또는 Prompt
- yᵢ: 원하는 Target Response
- N: 학습 데이터 수

Target Response는 사람이 직접 작성하거나, 더 강력한 Teacher Model을 이용해 생성할 수 있다.

### 2.2. Objective Function

SFT의 목표는 주어진 입력에 대해 Target Response가 생성될 조건부 확률을 최대화하는 것이다. πθ는 파라미터 θ를 가진 모델이 정의하는 확률분포이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><munder><mi mathvariant="normal">max</mi><mi>θ</mi></munder><msub><mi mathvariant="double-struck">E</mi><mrow><mo>(</mo><mi>x</mi><mo>,</mo><mi>y</mi><mo>)</mo><mo>∼</mo><mi mathvariant="script">D</mi></mrow></msub><mo>[</mo><mi mathvariant="normal">log</mi><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><mi>y</mi><mo>∣</mo><mi>x</mi><mo>)</mo><mo>]</mo></mrow></math></div>

LLM은 Autoregressive Model이므로 Sequence의 확률을 개별 Token의 조건부 확률로 분해할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><mi>y</mi><mo>∣</mo><mi>x</mi><mo>)</mo><mo>=</mo><munderover><mo>∏</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>T</mi></munderover><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo></mrow></math></div>

여기서 T는 Target Response의 Token 수, yₜ는 t번째 Token, `y_{<t}`는 이전 Target Token의 Sequence이다.

따라서 SFT Loss는 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi mathvariant="script">L</mi><mi mathvariant="normal">SFT</mi></msub><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><mo>−</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mo>(</mo><mi>x</mi><mo>,</mo><mi>y</mi><mo>)</mo><mo>∼</mo><mi mathvariant="script">D</mi></mrow></msub><mo>[</mo><munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><mi>T</mi></munderover><mi mathvariant="normal">log</mi><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo><mo>]</mo></mrow></math></div>

이는 통계학의 Maximum Likelihood Estimation 관점에서 해석할 수 있다. 관측된 Target Sequence의 Likelihood를 최대화하도록 모델 파라미터를 추정하는 것이다. 위 식은 Sequence별 Negative Log-likelihood의 합을 평균하는 형태로 표현했다.

실제 구현에서는 일반적으로 Token 단위의 Cross-entropy Loss를 계산하고, 학습 대상으로 지정된 Token에 대해서만 Loss를 적용한다. 유효 Token 수를 기준으로 정규화하는 구현도 널리 사용된다.

### 2.3. Teacher Forcing

SFT에서는 현재 Token을 예측할 때 이전에 모델이 예측한 Token이 아니라, 학습 데이터에 포함된 실제 이전 Token을 입력으로 사용한다.

이를 Teacher Forcing이라고 한다.

| 예측할 Token | 이전 Context |
| --- | --- |
| A | Prompt |
| B | Prompt → A |
| C | Prompt → A → B |

Target Sequence가 A → B → C라면, 모델은 B를 예측할 때 실제 Token A를 입력받고, C를 예측할 때 실제 Token A와 B를 입력받는다.

Causal Attention과 Teacher Forcing을 이용하면 학습 단계에서는 각 위치의 다음 Token에 대한 예측을 병렬로 계산할 수 있다.

### 2.4. Loss Masking

Instruction-tuning에서는 일반적으로 User Prompt가 아닌 Assistant Response를 학습 대상으로 설정한다.

Agent Trajectory를 학습하는 경우에도 Tool이 반환한 Observation은 모델에 제공되는 Context로 사용하되, 모델이 직접 생성해야 하는 Assistant Response와 Tool Call을 중심으로 Loss를 계산하는 방식이 사용된다.

| Message | Context에 포함 | Loss 계산 예시 |
| --- | --- | --- |
| System / User | O | X |
| Assistant (Tool Call) | O | O |
| Tool (Observation) | O | X |
| Assistant (Response) | O | O |

구체적인 Masking 범위는 학습 목적과 Chat Template에 따라 달라질 수 있다.

## 3. Limitations of SFT

SFT는 원하는 행동을 모델에 학습시키는 효과적인 방법이지만, 다음과 같은 한계가 존재한다.

### 3.1. Objective Mismatch

SFT가 직접 최적화하는 대상은 Target Token의 Likelihood이다.

그러나 모델을 사용하는 실제 목적은 정답 Sequence를 모방하는 것이 아니라 문제를 해결하거나 사용자의 요청을 성공적으로 수행하는 것이다.

Coding Task를 예로 들어 보자. 하나의 코드 오류를 해결하는 방법은 여러 가지가 존재할 수 있다.

- 파일 A를 먼저 확인한 뒤 수정하는 방법
- 테스트를 먼저 실행해 오류의 원인을 찾는 방법
- 관련 함수의 호출 관계를 먼저 분석하는 방법

세 방법 모두 Task를 성공적으로 해결할 수 있다. 하지만 특정 Trajectory만 SFT 데이터로 제공한다면, 학습 신호는 해당 Trajectory를 모방하는 방향으로 주어진다.

즉, Target Sequence의 Likelihood와 실제 Task Success Rate는 동일한 Objective가 아니다.

### 3.2. Exposure Bias

Teacher Forcing을 사용하는 학습 과정에서 모델은 실제 Target Token을 이전 Context로 제공받는다. 반면 Inference에서는 모델이 스스로 생성한 Token을 다음 예측의 Context로 사용한다.

이러한 학습 환경과 생성 환경의 불일치에 따라 모델이 학습 중 충분히 접하지 못한 Context에 노출되는 문제를 Exposure Bias라고 한다.

특히 Multi-turn Agent에서는 모델이 학습 데이터와 다른 Action을 선택하면, Environment에서 반환되는 Observation도 달라질 수 있다. 이후 모델은 기존 Demonstration에서 관찰하지 못했던 상태에서 다음 Action을 결정해야 한다.

따라서 Demonstration을 잘 모방하는 능력이 새로운 상태에서도 적절하게 행동하는 능력을 반드시 보장하지는 않는다.

### 3.3. Dependency on Data Quality

SFT의 성능은 학습 데이터의 품질, 다양성, 난이도에 영향을 받는다.

Agent Trajectory의 경우 Task를 성공적으로 해결했다는 사실만으로 해당 Trajectory가 반드시 좋은 학습 데이터라고 판단하기는 어렵다.

불필요한 Tool Call, 반복적인 실패, 비효율적인 탐색 과정 등이 포함되어 있을 수 있기 때문이다. 반대로 실패에서 회복하는 과정이 유용한 학습 신호가 될 수도 있다.

따라서 Synthetic Data Generation뿐만 아니라 Data Selection과 Trajectory Curation 역시 중요한 연구 주제가 된다.

## 4. Reinforcement Learning (RL)

Reinforcement Learning은 행동의 결과에 대한 평가 신호를 기반으로 Policy를 최적화하는 학습 방법이다.

LLM에서는 다음 Token 또는 다음 Action의 확률분포를 정의하는 모델 자체를 Policy로 볼 수 있다.

SFT가 주어진 Target Response의 생성 확률을 최대화한다면, RL은 Policy가 생성한 결과에 대한 기대 Reward를 최대화하는 것을 목표로 한다.

단일 Response를 생성하는 경우의 기본 Objective를 다음과 같이 표현할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mi>x</mi><mo>∼</mo><mi mathvariant="script">D</mi><mo>,</mo><mi>y</mi><mo>∼</mo><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><mo>·</mo><mo>∣</mo><mi>x</mi><mo>)</mo></mrow></msub><mo>[</mo><mi>R</mi><mo>(</mo><mi>x</mi><mo>,</mo><mi>y</mi><mo>)</mo><mo>]</mo></mrow></math></div>

여기서 R(x, y)는 입력 x와 모델이 생성한 결과 y에 대한 Reward이다. 기댓값은 입력 분포와 Policy의 출력 분포에 대해 계산한다.

위 수식은 기본적인 RL Objective를 단순화한 것이다. 실제 LLM Post-training에서는 Reference Policy와의 KL Divergence를 제한하는 등의 추가 항이 사용되기도 한다.

### 4.1. RL Training Loop

일반적인 Online RL 학습 과정은 다음과 같다.

1. Policy Model에 Prompt 또는 Task를 입력한다.
2. Policy로부터 Response 또는 Trajectory를 Sampling한다.
3. 생성된 결과의 Reward를 계산한다.
4. 기대 Reward가 높아지도록 Policy를 업데이트한다.
5. 업데이트된 Policy를 이용해 다시 Sampling한다.

SFT에서는 미리 제공된 Demonstration이 학습의 중심이 되는 반면, Online RL에서는 학습 과정에서 모델이 생성한 결과와 그에 대한 평가가 활용된다.

## 5. RLHF and RLVR

LLM이 생성하는 결과에 어떤 방식으로 Reward를 부여할 것인가는 Post-training의 핵심 문제 중 하나이다.

### 5.1. Reinforcement Learning from Human Feedback

RLHF는 사람의 선호 또는 평가를 학습 신호로 활용하는 방법이다.

대표적인 Reward Model 기반 RLHF Pipeline은 다음과 같다.

1. 동일한 Prompt에 대해 여러 Response를 생성한다.
2. 사람이 Response 사이의 선호 관계를 평가한다.
3. Preference Data를 이용해 Reward Model을 학습한다.
4. Reward Model을 이용해 Policy를 Reinforcement Learning으로 최적화한다.

InstructGPT는 SFT, Reward Modeling, PPO를 결합한 대표적인 사례이다. [1]

### 5.2. Reinforcement Learning with Verifiable Rewards

RLVR은 모델의 결과를 검증 가능한 기준으로 평가하는 방법이다.

대표적인 예시는 다음과 같다.

- 수학 문제의 최종 정답 일치 여부
- 생성된 코드의 Unit Test 통과 여부
- Software Engineering Task의 Bug 수정 성공 여부
- Terminal Task의 채점 기준 충족 여부

예를 들어 Coding Task에 대해 다음과 같은 Reward Function을 정의할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>(</mo><mi>x</mi><mo>,</mo><mi>y</mi><mo>)</mo><mo>=</mo><mo>{</mo><mtable columnalign="left left"><mtr><mtd><mn>1</mn></mtd><mtd><mtext>if all required tests pass</mtext></mtd></mtr><mtr><mtd><mn>0</mn></mtd><mtd><mtext>otherwise</mtext></mtd></mtr></mtable></mrow></math></div>

모델의 출력이 미리 지정된 정답 코드와 일치하지 않더라도 실제 테스트를 통과한다면 Reward를 받을 수 있다.

이는 여러 해결 경로가 존재하는 Task에서 특히 유용하다. 다만 Unit Test의 커버리지와 Verifier의 정확성이 충분하지 않다면, 높은 Reward가 실제 문제 해결을 보장하지 않을 수 있다.

### 5.3. Reward Signal vs. Optimization Algorithm

RLHF와 RLVR은 Reward를 어떤 방식으로 얻는지에 관한 개념이다.

반면 PPO(Proximal Policy Optimization)와 GRPO(Group Relative Policy Optimization)는 이러한 Reward를 기반으로 Policy를 어떻게 업데이트할 것인지에 관한 최적화 알고리즘이다. GRPO는 DeepSeekMath에서 제안되었다. [2]

- **Learning Signal:** Human Preference, Reward Model, Verifiable Reward
- **Optimization Algorithm:** PPO, GRPO 등

DPO는 별도의 Online RL 단계 없이 Preference Data를 이용해 Policy를 직접 최적화하는 대표적인 대안이다. [3]

## 6. SFT vs. Reinforcement Learning

| 비교 항목 | SFT | Online RL |
| --- | --- | --- |
| 학습 신호 | Target Token | Reward |
| Objective | Likelihood 최대화 | Expected Reward 최대화 |
| 데이터 | Demonstration | Policy가 생성한 결과 |
| 학습 중 Sampling | 필수 아님 | 일반적으로 필요 |
| Tool 및 Environment 상호작용 | 학습 중 필수 아님 | Agent RL에서 필요 |
| 주요 추가 비용 | 데이터 생성 및 선별 | Rollout 및 Reward 계산 |

두 방법은 상호 배타적이지 않다.

SFT를 이용해 원하는 행동과 출력 형식을 학습한 뒤, RL을 이용해 Task 수행 능력을 추가로 최적화할 수 있다.

또한 RL이라고 해서 반드시 학습 중 최신 Policy로 데이터를 생성해야 하는 것은 아니다. 학습에 사용되는 데이터를 어떤 Policy가 생성했는지에 따라 On-policy와 Off-policy 접근을 구분할 수 있다. 이 개념은 이후 별도의 글에서 다룬다.

## 7. Agentic Post-training

일반적인 단일 응답 Task에서는 하나의 Response를 생성하고 평가한다. 반면 Agentic Task에서는 모델이 여러 차례 Tool을 호출하고 Environment와 상호작용하면서 Task를 수행한다.

하나의 Trajectory는 Task, 모델이 생성한 Action, Environment가 반환한 Observation 등의 일련의 상호작용 기록으로 구성된다. [Agent Harness와 Orchestration에 관한 글](/blog/articles/agentic-ai-02/)에서 이러한 실행 구조를 더 자세히 살펴볼 수 있다.

### 7.1. Agentic SFT

1. Teacher Model을 이용해 Trajectory 생성
2. Trajectory Filtering 및 Verification
3. 선별된 Trajectory를 이용해 Student Model 학습

### 7.2. Agentic RL

1. Policy Model을 이용해 Rollout 생성
2. Tool 실행 및 Environment 상호작용
3. Task 수행 결과를 기반으로 Reward 계산
4. Policy Update

Agentic RL에서는 하나의 Rollout을 생성하기 위해 여러 번의 LLM Inference와 Tool Execution이 필요할 수 있다.

따라서 모델을 어떻게 최적화할 것인지뿐만 아니라 Rollout 생성과 Training을 어떻게 효율적으로 구성할 것인지도 중요한 문제가 된다.

이는 Synchronous RL, Asynchronous RL 등의 학습 시스템 연구로 이어진다.

## Summary

SFT와 RL의 가장 근본적인 차이는 학습 Objective에 있다.

SFT는 원하는 행동의 예시를 모방하도록 학습하는 방법이며, RL은 행동의 결과에 대한 Reward를 기반으로 Policy를 최적화하는 방법이다.

특히 Coding Agent와 같이 여러 해결 경로가 존재하고 결과를 검증할 수 있는 Task에서는 RL이 실제 Task 수행 능력을 개선하기 위한 유용한 학습 방법이 될 수 있다.

다음 글에서는 RL을 이해하기 위한 기본 구성 요소인 State, Action, Reward, Policy, Trajectory, Rollout을 살펴본다.

## References

1. Ouyang et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).
2. Shao et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
3. Rafailov et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
