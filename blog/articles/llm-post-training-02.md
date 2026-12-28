---
layout: tech-note
blog_post: true
title: "LLM Post-training (2): Policy, Action & Rollout"
description: "State, Observation, Action, Policy, Reward, Return, Trajectory와 Rollout의 의미를 MDP와 LLM Agent의 실행 구조를 통해 살펴본다."
category: post-training
category_label: Post-training
tags: [LLM, Reinforcement Learning, MDP, Policy, Reward, Rollout, Agentic RL]
date: 2026-12-28
published_at: "2026-12-28T22:46:59+09:00"
status: Note
permalink: /blog/articles/llm-post-training-02/
---

앞선 글에서는 [Supervised Fine-tuning(SFT)과 Reinforcement Learning(RL)](/blog/articles/llm-post-training-01/)의 학습 목표가 어떻게 다른지 살펴봤다.

이번 글에서는 RL의 학습 과정에서 등장하는 State, Action, Reward, Policy, Trajectory, Rollout을 살펴본다. 일반적인 강화학습의 개념을 LLM의 Token 생성 및 Coding Agent의 Tool 실행 과정에 연결해 이해하는 것이 목표다.

## 1. Reinforcement Learning Framework

RL의 기본 구조는 Agent와 Environment 사이의 반복적인 상호작용으로 이루어진다.

1. Agent가 현재 상태에 대한 정보를 받는다.
2. Agent가 Action을 선택한다.
3. Environment가 Action에 따라 변화한다.
4. Agent가 다음 상태에 대한 정보와 Reward를 받는다.
5. 이 과정을 반복한다.

Agent는 이러한 경험을 바탕으로 장기적으로 더 높은 Reward를 얻을 수 있도록 학습한다.

## 2. Markov Decision Process (MDP)

Reinforcement Learning 문제는 일반적으로 Markov Decision Process(MDP)를 이용해 수학적으로 표현할 수 있다. [1]

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="script">M</mi><mo>=</mo><mo>(</mo><mi mathvariant="script">S</mi><mo>,</mo><mi mathvariant="script">A</mi><mo>,</mo><mi>P</mi><mo>,</mo><mi>R</mi><mo>,</mo><mi>γ</mi><mo>)</mo></mrow></math></div>

| 구성 요소 | 의미 |
| --- | --- |
| State Space (S) | Environment가 가질 수 있는 상태의 집합 |
| Action Space (A) | Agent가 선택할 수 있는 행동의 집합 |
| Transition Probability (P) | Action에 따라 다음 State로 이동할 확률 |
| Reward Function (R) | 행동 또는 상태 변화에 대한 평가 |
| Discount Factor (γ) | 미래 Reward에 부여하는 가중치 |

MDP에서 중요한 것은 Markov Property이다. 다음 State에 대한 Markov Property는 다음과 같이 나타낼 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>(</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>∣</mo><msub><mi>s</mi><mn>0</mn></msub><mo>,</mo><msub><mi>a</mi><mn>0</mn></msub><mo>,</mo><mo>…</mo><mo>,</mo><msub><mi>s</mi><mi>t</mi></msub><mo>,</mo><msub><mi>a</mi><mi>t</mi></msub><mo>)</mo><mo>=</mo><mi>P</mi><mo>(</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>,</mo><msub><mi>a</mi><mi>t</mi></msub><mo>)</mo></mrow></math></div>

현재 State와 Action이 주어지면, 다음 State의 확률분포를 결정하는 데 이전 History가 추가로 필요하지 않다는 의미이다. 일반적인 MDP에서는 Reward의 분포에도 같은 성질이 성립한다.

여기서 State는 단순히 현재 관찰한 정보가 아니라, 미래 상태와 Reward를 예측하는 데 필요한 정보를 충분히 포함해야 한다.

## 3. State & Observation

### 3.1. State

State는 특정 시점에서의 Environment의 상태를 의미한다.

예를 들어 Coding Agent의 Environment가 Docker Container라면 다음과 같은 정보가 State를 구성할 수 있다.

- 파일 시스템의 현재 상태
- 소스 코드 및 수정된 파일
- 설치된 패키지
- 실행 중인 Process
- 테스트 환경 및 설정

Task, 에이전트의 실행 이력, 남은 Step Budget 등 미래 상태 변화에 영향을 주는 정보도 문제의 정의에 따라 State에 포함될 수 있다.

그러나 LLM이 이러한 모든 정보를 직접 알고 있는 것은 아니다.

### 3.2. Observation

Observation은 Agent가 Environment로부터 실제로 전달받은 정보이다.

Coding Agent가 `cat train.py`라는 명령어를 실행하면, Environment 전체의 상태가 아니라 해당 파일의 내용만 반환된다.

이때 파일 시스템 전체의 상태와 반환된 파일 내용을 구분할 필요가 있다.

| | State | Observation |
| --- | --- | --- |
| 의미 | Environment의 상태 | Agent가 관찰할 수 있는 정보 |
| Terminal Agent 예시 | Docker Container의 전체 상태 | Bash 명령어의 실행 결과 |
| LLM의 접근 | 직접 접근할 수 없을 수 있음 | Context를 통해 제공 |

Agent가 Environment의 전체 State를 관찰할 수 없는 경우, 해당 문제를 Partially Observable Markov Decision Process(POMDP)로 모델링할 수 있다.

이러한 환경에서는 이전 Action과 Observation의 History가 다음 Action을 결정하는 데 중요한 역할을 한다.

### 3.3. State, Observation & Context

LLM Agent에서 Context는 모델이 Action을 결정할 때 실제로 제공받는 정보이다.

일반적으로 다음과 같은 요소가 포함된다.

- System Prompt
- User Task
- 이전 Assistant Response
- 이전 Tool Call
- Tool Execution Result

즉, Environment의 State, Tool의 Observation, LLM의 Context는 서로 다른 개념이다.

Context에는 관찰된 환경 정보뿐만 아니라 지시와 모델 자신의 이전 출력도 포함된다. Context가 전체 State를 완전히 표현하거나 Markov Property를 만족한다고 보장할 수는 없다.

Context Engineering은 이러한 Context를 어떤 방식으로 구성하고 관리할 것인지에 관한 문제이다.

## 4. Action

Action은 Agent가 선택하는 행동이다. LLM에서는 시스템을 모델링하는 단위에 따라 Action을 다르게 정의할 수 있다.

### 4.1. Token-level Action

일반적인 Autoregressive LLM에서는 각 Token을 하나의 Action으로 볼 수 있다.

예를 들어 다음 질문에 답한다고 가정하자.

> What is 2 + 3?

모델이 Response를 생성하는 과정에서 각 시점의 Action은 Vocabulary에서 하나의 Token을 선택하는 것이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>a</mi><mi>t</mi></msub><mo>=</mo><msub><mi>y</mi><mi>t</mi></msub></mrow></math></div>

단일 응답 생성 문제에서 모델의 State를 Prompt와 지금까지 생성된 Token의 Sequence로 표현할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>s</mi><mi>t</mi></msub><mo>=</mo><mo>(</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo></mrow></math></div>

선택된 Token은 다음 State에 추가된다. 이는 외부 환경과 별도로 상호작용하지 않는 단일 응답 생성의 단순한 경우이다.

### 4.2. Tool-level Action

Agent의 실행 구조를 분석할 때는 하나의 Tool Call을 Action으로 정의할 수도 있다.

예를 들어 Terminal Agent의 Action은 다음과 같다.

- `ls`: 파일 목록 확인
- `cat train.py`: 파일 내용 확인
- `pytest`: 테스트 실행
- 코드 수정 명령
- Task 종료

이러한 Action은 LLM이 생성하지만, 실제 실행은 Agent Harness가 담당한다.

Tool-level Action 하나는 모델이 생성한 여러 Token으로 구성된다. 따라서 Agent의 상호작용을 Tool Call 단위로 표현하더라도 모델의 파라미터는 일반적으로 Token 수준의 확률을 이용해 최적화된다.

## 5. Policy

Policy는 특정 State에서 어떤 Action을 선택할 것인지 결정하는 규칙이다.

Stochastic Policy는 다음과 같이 표현된다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>π</mi><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo><mo>=</mo><mi>P</mi><mo>(</mo><msub><mi>A</mi><mi>t</mi></msub><mo>=</mo><mi>a</mi><mo>∣</mo><msub><mi>S</mi><mi>t</mi></msub><mo>=</mo><mi>s</mi><mo>)</mo></mrow></math></div>

즉, 현재 State에서 각 Action을 선택할 확률을 정의한다.

### 5.1. Policy in LLMs

LLM에서 Policy는 모델이 정의하는 다음 Token의 조건부 확률분포에 해당한다.

단일 Autoregressive Response를 생성하는 경우 다음과 같이 표현할 수 있다. 여기서 θ는 LLM의 파라미터이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo><mo>=</mo><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo></mrow></math></div>

LLM의 마지막 출력 Layer에서 계산된 Logit을 Softmax에 통과시키면 Vocabulary에 대한 확률분포를 얻는다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>=</mo><mi>i</mi><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo><mo>=</mo><mfrac><msup><mi>e</mi><msub><mi>z</mi><mi>i</mi></msub></msup><mrow><munder><mo>∑</mo><mi>j</mi></munder><msup><mi>e</mi><msub><mi>z</mi><mi>j</mi></msub></msup></mrow></mfrac></mrow></math></div>

위 식은 별도의 Temperature Scaling이나 Top-k, Top-p Sampling을 적용하지 않은 기본적인 확률분포이다.

RL 관점에서 LLM의 Weight를 업데이트한다는 것은 결국 이 Policy가 정의하는 Action의 확률분포를 변화시키는 것이다.

실제 Agent가 Environment의 전체 State를 관찰할 수 없다면, Policy는 전체 State가 아닌 현재 모델에 제공된 History 또는 Context에 조건부로 Action을 선택한다.

### 5.2. Policy vs. Model

LLM Post-training에서 Model과 Policy라는 용어는 밀접한 관계가 있다.

- **Model:** 파라미터를 가진 신경망
- **Policy:** 해당 Model과 Action 선택 규칙을 통해 정의되는 행동 확률분포

모델이 같더라도 Temperature나 Sampling 설정에 따라 실제 Action을 선택하는 분포는 달라질 수 있다.

이러한 구분은 이후 On-policy와 Off-policy Learning을 이해하는 데 중요하다.

## 6. Reward & Return

### 6.1. Reward

Reward는 Agent의 행동 또는 행동 결과에 부여되는 평가 신호이다. 결정론적인 Reward Function을 가정하면 다음과 같이 나타낼 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>r</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mi>R</mi><mo>(</mo><msub><mi>s</mi><mi>t</mi></msub><mo>,</mo><msub><mi>a</mi><mi>t</mi></msub><mo>,</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>)</mo></mrow></math></div>

Coding Agent에서는 다음과 같은 방식으로 Reward를 정의할 수 있다.

| 결과 | Reward 예시 |
| --- | ---: |
| 모든 필수 테스트 통과 | 1.0 |
| 일부 테스트 통과 | 0.5 |
| Task 해결 실패 | 0.0 |

이러한 Reward 값은 예시이며, 실제 학습에서는 Task와 Verifier에 따라 Reward Function을 다양하게 설계할 수 있다.

중요한 점은 Reward가 정답 Action 자체를 알려주는 것은 아니라는 것이다.

SFT에서는 특정 State에서 어떤 Token을 생성해야 하는지에 대한 Target이 주어진다. 반면 RL에서는 행동의 결과가 얼마나 좋은지에 대한 평가가 주어진다.

### 6.2. Return

Reward가 특정 시점에서 얻는 평가 신호라면, Return은 해당 시점 이후에 얻는 Reward를 누적한 값이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>G</mi><mi>t</mi></msub><mo>=</mo><munderover><mo>∑</mo><mrow><mi>k</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>T</mi><mo>−</mo><mi>t</mi><mo>−</mo><mn>1</mn></mrow></munderover><msup><mi>γ</mi><mi>k</mi></msup><msub><mi>r</mi><mrow><mi>t</mi><mo>+</mo><mi>k</mi><mo>+</mo><mn>1</mn></mrow></msub></mrow></math></div>

여기서 γ는 Discount Factor, T는 Episode가 종료되는 시점이다.

예를 들어 다음 세 번의 행동에서 Reward를 얻었다고 가정하자.

| Action | Reward |
| --- | ---: |
| 파일 탐색 | 0 |
| 코드 수정 | 0 |
| 테스트 통과 | 1 |

Discount Factor가 1이라면 처음 State에서의 Return은 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>G</mi><mn>0</mn></msub><mo>=</mo><mn>0</mn><mo>+</mo><mn>0</mn><mo>+</mo><mn>1</mn><mo>=</mo><mn>1</mn></mrow></math></div>

반면 Discount Factor가 0.9라면 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>G</mi><mn>0</mn></msub><mo>=</mo><mn>0</mn><mo>+</mo><mn>0.9</mn><mo>×</mo><mn>0</mn><mo>+</mo><msup><mn>0.9</mn><mn>2</mn></msup><mo>×</mo><mn>1</mn><mo>=</mo><mn>0.81</mn></mrow></math></div>

Discount Factor가 작을수록 먼 미래에 얻는 Reward보다 가까운 시점에 얻는 Reward에 더 큰 가중치를 부여한다.

LLM Post-training에서는 하나의 Response 또는 Task가 종료된 후 최종 결과에 Reward를 부여하는 경우가 많다. 이러한 유한한 Episode에서는 Discount Factor를 1로 설정하는 방식도 사용된다.

### 6.3. Sparse Reward & Credit Assignment

Agent가 Task를 완료한 시점에만 Reward를 받는 경우, 이를 Sparse Reward 문제와 연결해 생각할 수 있다.

예를 들어 Agent가 30번의 Tool Call을 수행한 뒤 최종적으로 테스트를 통과했다고 가정하자.

최종 Reward가 1이라는 사실만으로는 30개의 Action 중 어떤 행동이 Task 해결에 얼마나 기여했는지 알기 어렵다.

반대로 Task를 실패했다고 해서 이전의 모든 Action이 잘못된 것은 아니다.

이처럼 최종적으로 얻은 Reward를 이전의 개별 Action과 연결하는 문제를 Credit Assignment라고 한다.

Multi-turn Agentic RL에서 특히 중요한 문제이다.

## 7. Trajectory & Rollout

### 7.1. Trajectory

Trajectory는 Agent가 Environment와 상호작용하며 거친 State, Action, Reward 등의 일련의 기록이다. [2]

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>τ</mi><mo>=</mo><mo>(</mo><msub><mi>s</mi><mn>0</mn></msub><mo>,</mo><msub><mi>a</mi><mn>0</mn></msub><mo>,</mo><msub><mi>r</mi><mn>1</mn></msub><mo>,</mo><msub><mi>s</mi><mn>1</mn></msub><mo>,</mo><msub><mi>a</mi><mn>1</mn></msub><mo>,</mo><msub><mi>r</mi><mn>2</mn></msub><mo>,</mo><mo>…</mo><mo>,</mo><msub><mi>s</mi><mi>T</mi></msub><mo>)</mo></mrow></math></div>

Coding Agent의 Trajectory를 단순화하면 다음과 같다.

| Step | Action | Observation | Reward |
| --- | --- | --- | ---: |
| 1 | 파일 목록 확인 | train.py, config.yaml 발견 | 0 |
| 2 | train.py 확인 | 현재 소스 코드 | 0 |
| 3 | 코드 수정 | 수정 완료 | 0 |
| 4 | 테스트 실행 | 모든 테스트 통과 | 0 |
| 5 | Task 종료 | 종료 및 최종 평가 | 1 |

위 예시는 최종 시점에만 Reward를 부여하는 경우이다. 실제 LLM Agent에서는 전체 State 대신 Action과 Observation 중심으로 Trajectory를 저장하는 경우가 많다.

### 7.2. Rollout

Rollout은 특정 Policy를 이용해 Environment와 상호작용하면서 Trajectory를 생성하는 과정을 의미한다. 생성된 Trajectory 자체를 Rollout이라고 부르기도 한다.

예를 들어 동일한 Coding Task를 하나의 Policy로 다섯 번 실행한다면, 다섯 개의 Rollout을 얻을 수 있다.

| Rollout | Task 결과 | Reward |
| --- | --- | ---: |
| 1 | 성공 | 1 |
| 2 | 실패 | 0 |
| 3 | 성공 | 1 |
| 4 | 실패 | 0 |
| 5 | 성공 | 1 |

이러한 여러 Rollout은 동일한 Task와 Policy를 사용하더라도 Sampling의 확률적 특성에 의해 달라질 수 있다.

RL 학습에서는 이렇게 생성된 Rollout의 Reward를 비교하거나 이용해 Policy를 업데이트한다.

### 7.3. Trajectory Probability

특정 Trajectory가 생성될 확률은 Policy가 각 Action을 선택할 확률뿐만 아니라 Environment의 Transition Probability에도 영향을 받는다.

Fully Observable MDP에서 초기 상태 분포를 ρ₀, 다음 State와 Reward의 결합 Transition Probability를 P라고 정의하면 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>p</mi><mi>θ</mi></msub><mo>(</mo><mi>τ</mi><mo>)</mo><mo>=</mo><msub><mi>ρ</mi><mn>0</mn></msub><mo>(</mo><msub><mi>s</mi><mn>0</mn></msub><mo>)</mo><munderover><mo>∏</mo><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>T</mi><mo>−</mo><mn>1</mn></mrow></munderover><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo><mi>P</mi><mo>(</mo><msub><mi>s</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>,</mo><msub><mi>r</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>,</mo><msub><mi>a</mi><mi>t</mi></msub><mo>)</mo></mrow></math></div>

이때 Policy의 파라미터 θ는 Action 선택 확률에 영향을 미친다. Environment의 Dynamics는 모델의 파라미터에 직접 의존하지 않는다고 가정한다.

LLM Agent의 경우 모델이 선택하는 Action과 Environment의 응답이 결합되어 하나의 Trajectory를 구성한다.

RL은 Trajectory의 기대 Return이 증가하도록 Policy의 파라미터를 최적화하는 과정이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mi>τ</mi><mo>∼</mo><msub><mi>p</mi><mi>θ</mi></msub></mrow></msub><mo>[</mo><msub><mi>G</mi><mn>0</mn></msub><mo>(</mo><mi>τ</mi><mo>)</mo><mo>]</mo></mrow></math></div>

이 Objective가 실제 Gradient 계산으로 어떻게 이어지는지는 Policy Gradient를 다루는 후속 글에서 살펴본다.

## 8. Agentic SFT vs. Agentic RL

앞에서 살펴본 개념을 이용하면 Agentic SFT와 Agentic RL의 차이를 더 명확하게 이해할 수 있다.

### 8.1. Agentic SFT

1. Teacher Model로 Trajectory를 생성한다.
2. Trajectory를 평가하고 선별한다.
3. Student Model이 Teacher Model의 행동을 모방하도록 학습한다.

Trajectory에 포함된 모델의 Action은 Student Model의 학습 Target으로 사용된다. Tool Observation은 Context로 제공하고 일반적으로 Loss 계산 대상에서 제외한다.

### 8.2. Agentic RL

1. Policy Model로 Rollout을 생성한다.
2. Environment와 상호작용하며 Task를 수행한다.
3. 각 Rollout의 Reward를 계산한다.
4. Reward 정보를 이용해 Policy를 업데이트한다.

여기서는 모델이 수행한 행동의 결과가 Policy를 개선하기 위한 학습 신호로 활용된다.

Agentic RL은 Rollout 하나를 생성하기 위해 여러 번의 LLM Inference와 Tool Execution을 필요로 할 수 있다는 점에서 단일 Response 기반 RL과 시스템 비용 측면에서도 차이가 있다.

## 9. Rollout Generation & Policy Update

일반적인 Online RL 학습에서는 Rollout Generation과 Policy Update라는 두 가지 주요 과정이 반복된다.

- **Rollout Generation:** 현재 또는 별도의 Policy를 실행해 학습에 사용할 경험을 수집하는 과정.
- **Policy Update:** 수집된 경험과 Reward를 이용해 모델의 파라미터를 업데이트하는 과정.

여기서 다음과 같은 질문이 발생한다.

- 반드시 현재 학습 중인 Policy로 Rollout을 생성해야 하는가?
- 이전 버전의 Policy가 생성한 Rollout을 재사용할 수 있는가?
- Rollout을 생성하는 모델과 학습하는 모델이 다르면 어떻게 되는가?

이러한 문제를 이해하기 위해서는 Behavior Policy와 Target Policy를 구분해야 한다.

이는 다음 글에서 살펴볼 On-policy Learning과 Off-policy Learning의 핵심 개념이다.

## Summary

| 개념 | LLM Agent에서의 의미 |
| --- | --- |
| State | Environment의 상태 |
| Observation | Agent에게 반환된 환경 정보 |
| Action | 모델이 선택한 Token 또는 Tool Call |
| Policy | Action을 선택하는 확률분포 |
| Reward | 행동 결과에 대한 평가 |
| Return | 미래 Reward의 누적 값 |
| Trajectory | Agent와 Environment의 상호작용 기록 |
| Rollout | Policy를 실행해 Trajectory를 생성하는 과정 또는 그 결과 |

RL은 행동의 경험과 그에 대한 Reward를 기반으로 더 높은 기대 Return을 얻을 수 있도록 Policy를 개선하는 학습 방법이다.

다음 글에서는 Rollout을 생성한 Policy와 실제 학습 대상인 Policy의 관계를 중심으로 On-policy Learning과 Off-policy Learning을 살펴본다.

## References

1. Sutton and Barto (2018). [Reinforcement Learning: An Introduction, 2nd Edition](http://incompleteideas.net/book/the-book-2nd.html).
2. OpenAI. [Spinning Up in Deep RL: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html).
3. [LLM Post-training (1): From SFT to Reinforcement Learning](/blog/articles/llm-post-training-01/).
