---
layout: tech-note
blog_post: true
title: "LLM Post-training (3): On-policy vs. Off-policy Learning"
description: "Behavior Policy와 Target Policy의 관계에서 출발해 Importance Sampling의 수학적 원리, PPO와 GRPO의 Probability Ratio, Asynchronous RL에서의 Policy Staleness를 살펴본다."
category: post-training
category_label: Post-training
tags: [LLM, Reinforcement Learning, On-policy, Off-policy, Importance Sampling, PPO, GRPO, Asynchronous RL]
date: 2026-12-29
published_at: "2026-12-29T22:05:32+09:00"
status: Note
permalink: /blog/articles/llm-post-training-03/
---

앞선 글에서는 [Reinforcement Learning의 기본 구성 요소인 Policy, Action, Reward, Trajectory, Rollout](/blog/articles/llm-post-training-02/)을 살펴봤다.

이번 글에서는 Rollout을 생성하는 Policy와 학습하는 Policy의 관계를 중심으로 On-policy 및 Off-policy Learning을 구분하고, 두 Policy의 분포 차이를 보정하는 Importance Sampling의 원리를 살펴본다.

## 1. Rollout Generation & Policy Update

일반적인 Online RL 학습은 다음 두 과정의 반복으로 이루어진다.

- **Rollout Generation:** Policy를 실행하여 Trajectory를 생성한다.
- **Policy Update:** 생성된 Trajectory와 Reward를 이용해 Policy의 파라미터를 업데이트한다.

여기서 한 가지 중요한 질문이 발생한다.

Rollout을 생성한 Policy와 실제 학습하고자 하는 Policy가 반드시 동일해야 하는가?

LLM Post-training에서는 Rollout 생성 과정에 많은 연산 비용이 발생한다. 따라서 이전에 생성한 Rollout을 재사용하거나, Rollout Generation과 Policy Update를 서로 다른 Worker에서 실행하는 방식을 고려할 수 있다.

그러나 이러한 접근은 Rollout을 생성한 확률분포와 학습 대상의 확률분포 사이에 차이를 발생시킬 수 있다.

이 관계를 이해하기 위해 On-policy와 Off-policy를 구분할 필요가 있다.

## 2. Behavior Policy & Target Policy

Reinforcement Learning에서는 다음 두 종류의 Policy를 구분한다.

### 2.1. Behavior Policy

Behavior Policy는 실제로 Environment와 상호작용하여 학습 데이터를 생성한 Policy를 의미한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>μ</mi><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo></mrow></math></div>

Behavior Policy는 각 State에서 어떤 Action을 선택할지에 대한 확률분포를 정의한다.

따라서 수집된 Trajectory는 Behavior Policy에 의해 유도된 분포에서 Sampling된 데이터이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>τ</mi><mo>∼</mo><msub><mi>p</mi><mi>μ</mi></msub><mo>(</mo><mi>τ</mi><mo>)</mo></mrow></math></div>

### 2.2. Target Policy

Target Policy는 평가하거나 개선하고자 하는 Policy를 의미한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo></mrow></math></div>

LLM Post-training에서 Policy Optimization을 수행하는 경우, 일반적으로 업데이트하려는 LLM이 Target Policy에 해당한다.

| 구분 | Behavior Policy | Target Policy |
| --- | --- | --- |
| 기호 | μ | πθ |
| 역할 | 학습 경험 생성 | 평가 또는 최적화 대상 |
| LLM 학습 예시 | Rollout을 생성한 모델 | Training 중인 모델 |

Behavior Policy와 Target Policy의 관계에 따라 On-policy와 Off-policy Learning을 구분한다.

중요한 점은 **Policy의 구분 기준이 모델의 이름이나 하드웨어가 아니라 Action을 선택하는 확률분포**라는 것이다.

동일한 모델도 파라미터 버전이나 Sampling 설정이 달라지면 서로 다른 Policy로 동작할 수 있다.

## 3. On-policy Learning

On-policy Learning은 학습하거나 평가하려는 Policy와 동일한 Policy를 사용해 경험을 수집하는 접근이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>μ</mi><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo><mo>=</mo><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo></mrow></math></div>

일반적인 On-policy 학습 과정은 다음과 같다.

1. 현재 Policy πθ₀으로 Rollout을 생성한다.
2. 각 Rollout의 Reward를 계산한다.
3. 수집된 데이터를 이용해 Policy를 πθ₁으로 업데이트한다.
4. 업데이트된 Policy πθ₁으로 새로운 Rollout을 생성한다.
5. 위 과정을 반복한다.

| Iteration | Rollout 생성 | Policy Update |
| --- | --- | --- |
| 1 | πθ₀ | θ₀ → θ₁ |
| 2 | πθ₁ | θ₁ → θ₂ |
| 3 | πθ₂ | θ₂ → θ₃ |

On-policy 방식에서는 최적화 대상 Policy의 행동을 직접 관찰할 수 있다.

### 3.1. Advantages

- 데이터 생성 분포와 학습 대상 Policy 사이의 불일치가 작다.
- 현재 Policy의 행동을 기반으로 학습할 수 있다.
- Policy Gradient 기반 학습을 직접 구성하기 용이하다.

### 3.2. Limitations

Policy가 업데이트되면 이전에 생성한 데이터는 더 이상 정확히 현재 Policy에서 Sampling된 데이터가 아니다.

따라서 일반적으로 새로운 Rollout을 지속적으로 생성해야 하며, 오래된 데이터를 반복적으로 재사용하기 어렵다.

특히 LLM Agent에서는 하나의 Rollout을 생성하기 위해 여러 차례의 LLM Inference, Tool Execution, Environment 상호작용이 필요할 수 있다.

이로 인해 Rollout Generation 비용이 전체 학습 시스템에서 중요한 문제가 된다.

## 4. Off-policy Learning

Off-policy Learning은 학습 또는 평가 대상 Policy와 다른 Policy에서 생성된 경험을 활용하는 접근이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>μ</mi><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo><mo>≠</mo><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo></mrow></math></div>

Behavior Policy는 다음과 같이 다양한 형태일 수 있다.

- 이전 버전의 Policy
- 탐색을 위해 별도로 설계된 Policy
- 여러 과거 Policy
- 학습 대상과 다른 모델

예를 들어 Policy πθ₀으로 생성한 Rollout을 저장해 두었다가, 여러 차례 Policy를 업데이트한 이후에도 해당 데이터를 사용한다고 가정하자.

| Iteration | Rollout을 생성한 Policy | 현재 학습 Policy |
| --- | --- | --- |
| 1 | πθ₀ | πθ₀ |
| 2 | πθ₀ | πθ₁ |
| 3 | πθ₀ | πθ₂ |

두 번째 Iteration부터는 Rollout을 생성한 Policy와 학습하는 Policy가 달라진다.

Off-policy Learning에서는 이러한 차이를 고려하여 기존의 경험을 활용한다.

### 4.1. Replay Buffer

Off-policy RL에서는 이전에 수집한 경험을 Replay Buffer에 저장하고, 학습 과정에서 다시 Sampling하는 방식이 널리 사용된다.

Replay Buffer에는 다음과 같은 정보가 저장될 수 있다.

- State 또는 Observation
- Action
- Reward
- Next State
- Action을 선택한 Behavior Policy 관련 정보

이러한 접근은 하나의 경험을 여러 번 학습에 활용할 수 있다는 장점이 있다.

### 4.2. Advantages & Limitations

Off-policy 방식은 데이터를 재사용할 수 있어 새로운 환경 상호작용에 필요한 비용을 줄일 가능성이 있다.

그러나 Behavior Policy와 Target Policy의 차이가 커질수록 수집된 데이터가 현재 Policy의 행동을 적절하게 나타내지 못할 수 있다.

대표적인 문제는 다음과 같다.

- Distribution Mismatch
- 부족한 State 및 Action Coverage
- 추정량의 Bias와 Variance
- 오래된 Policy로 생성한 데이터의 활용 문제

따라서 Off-policy Learning은 단순히 과거 데이터를 재사용하는 것뿐만 아니라, 데이터 생성 분포와 학습 대상 분포 사이의 차이를 적절히 처리하는 것이 중요하다.

## 5. Importance Sampling

### 5.1. Distribution Mismatch

Target Policy π에 대한 기대 Reward를 계산하고 싶다고 가정하자.

단순화를 위해 State가 고정되어 있고 Action이 A와 B 두 종류만 존재한다고 하자.

| Action | Behavior Policy μ | Target Policy π | Reward |
| --- | ---: | ---: | ---: |
| A | 0.2 | 0.8 | 1 |
| B | 0.8 | 0.2 | 0 |

Behavior Policy는 Action A를 20%의 확률로 선택한다. 반면 Target Policy는 Action A를 80%의 확률로 선택한다.

Behavior Policy에서의 기대 Reward는 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi mathvariant="double-struck">E</mi><mrow><mi>a</mi><mo>∼</mo><mi>μ</mi></mrow></msub><mo>[</mo><mi>R</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>]</mo><mo>=</mo><mn>0.2</mn><mo>×</mo><mn>1</mn><mo>+</mo><mn>0.8</mn><mo>×</mo><mn>0</mn><mo>=</mo><mn>0.2</mn></mrow></math></div>

Target Policy의 실제 기대 Reward는 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi mathvariant="double-struck">E</mi><mrow><mi>a</mi><mo>∼</mo><mi>π</mi></mrow></msub><mo>[</mo><mi>R</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>]</mo><mo>=</mo><mn>0.8</mn><mo>×</mo><mn>1</mn><mo>+</mo><mn>0.2</mn><mo>×</mo><mn>0</mn><mo>=</mo><mn>0.8</mn></mrow></math></div>

Behavior Policy로 생성한 데이터의 Reward를 단순 평균하면 0.2에 가까운 값을 얻게 된다.

그러나 우리가 추정하고 싶은 값은 Target Policy의 기대 Reward인 0.8이다.

이처럼 Sampling Distribution과 Target Distribution이 다를 때 Importance Sampling을 활용할 수 있다.

### 5.2. Mathematical Derivation

Target Distribution을 p(x), Sampling Distribution을 q(x)라고 하자. 이산적인 확률변수를 가정한다.

우리가 추정하려는 기댓값은 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi mathvariant="double-struck">E</mi><mrow><mi>x</mi><mo>∼</mo><mi>p</mi></mrow></msub><mo>[</mo><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>]</mo><mo>=</mo><munder><mo>∑</mo><mi>x</mi></munder><mi>p</mi><mo>(</mo><mi>x</mi><mo>)</mo><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow></math></div>

여기에 q(x)를 도입하면 다음과 같이 변형할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable columnalign="right left" columnspacing="0.25em" rowspacing="0.5em"><mtr><mtd><msub><mi mathvariant="double-struck">E</mi><mrow><mi>x</mi><mo>∼</mo><mi>p</mi></mrow></msub><mo>[</mo><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>]</mo></mtd><mtd><mo>=</mo><munder><mo>∑</mo><mi>x</mi></munder><mi>q</mi><mo>(</mo><mi>x</mi><mo>)</mo><mfrac><mrow><mi>p</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mrow><mi>q</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow></mfrac><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo></mtd></mtr><mtr><mtd></mtd><mtd><mo>=</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mi>x</mi><mo>∼</mo><mi>q</mi></mrow></msub><mo>[</mo><mfrac><mrow><mi>p</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mrow><mi>q</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow></mfrac><mi>f</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>]</mo></mtd></mtr></mtable></mrow></math></div>

여기서 다음 비율을 Importance Weight라고 한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>w</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mfrac><mrow><mi>p</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mrow><mi>q</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow></mfrac></mrow></math></div>

즉, q(x)에서 Sampling한 데이터에 가중치를 적용함으로써 p(x)에 대한 기댓값을 추정할 수 있다.

단, p(x)가 양수인 영역에서는 q(x)도 양수여야 한다. Target Distribution에서 발생할 수 있는 사건을 Sampling Distribution에서 전혀 관찰할 수 없다면 해당 데이터를 이용한 일반적인 Importance Sampling은 불가능하다.

### 5.3. Importance Sampling in RL

RL에서는 Sampling Distribution과 Target Distribution을 각각 Behavior Policy와 Target Policy에 대응시킬 수 있다.

고정된 State에서 Action 수준의 Importance Weight는 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>w</mi><mo>(</mo><mi>s</mi><mo>,</mo><mi>a</mi><mo>)</mo><mo>=</mo><mfrac><mrow><mi>π</mi><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo></mrow><mrow><mi>μ</mi><mo>(</mo><mi>a</mi><mo>∣</mo><mi>s</mi><mo>)</mo></mrow></mfrac></mrow></math></div>

앞선 예시의 Importance Weight를 계산하면 다음과 같다.

| Action | μ | π | Importance Weight |
| --- | ---: | ---: | ---: |
| A | 0.2 | 0.8 | 4.0 |
| B | 0.8 | 0.2 | 0.25 |

가중치를 적용한 기대 Reward는 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtable columnalign="right left" columnspacing="0.25em" rowspacing="0.5em"><mtr><mtd><msub><mi mathvariant="double-struck">E</mi><mrow><mi>a</mi><mo>∼</mo><mi>μ</mi></mrow></msub><mo>[</mo><mi>w</mi><mo>(</mo><mi>a</mi><mo>)</mo><mi>R</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>]</mo></mtd><mtd><mo>=</mo><mn>0.2</mn><mo>×</mo><mn>4.0</mn><mo>×</mo><mn>1</mn></mtd></mtr><mtr><mtd></mtd><mtd><mo>+</mo><mn>0.8</mn><mo>×</mo><mn>0.25</mn><mo>×</mo><mn>0</mn></mtd></mtr><mtr><mtd></mtd><mtd><mo>=</mo><mn>0.8</mn></mtd></mtr></mtable></mrow></math></div>

Behavior Policy에서 데이터를 생성했지만, 적절한 가중치를 적용하면 Target Policy의 기대 Reward를 추정할 수 있다.

### 5.4. Trajectory-level Importance Sampling

Agent는 하나의 Action만 수행하는 것이 아니라 여러 Action을 연속적으로 수행한다.

따라서 전체 Trajectory에 대해서는 Trajectory Probability의 비율을 고려할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>w</mi><mo>(</mo><mi>τ</mi><mo>)</mo><mo>=</mo><mfrac><mrow><msub><mi>p</mi><mi>π</mi></msub><mo>(</mo><mi>τ</mi><mo>)</mo></mrow><mrow><msub><mi>p</mi><mi>μ</mi></msub><mo>(</mo><mi>τ</mi><mo>)</mo></mrow></mfrac></mrow></math></div>

Fully Observable MDP에서 두 Policy가 동일한 초기 상태 분포 및 Environment Dynamics를 공유한다고 가정하자. Trajectory Probability를 전개하면 Environment에 해당하는 확률 항들이 상쇄된다. [1]

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>w</mi><mo>(</mo><mi>τ</mi><mo>)</mo><mo>=</mo><munderover><mo>∏</mo><mrow><mi>t</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>T</mi><mo>−</mo><mn>1</mn></mrow></munderover><mfrac><mrow><mi>π</mi><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo></mrow><mrow><mi>μ</mi><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo></mrow></mfrac></mrow></math></div>

따라서 Target Policy의 기대 Return은 다음과 같이 표현할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>J</mi><mo>(</mo><mi>π</mi><mo>)</mo><mo>=</mo><msub><mi mathvariant="double-struck">E</mi><mrow><mi>τ</mi><mo>∼</mo><msub><mi>p</mi><mi>μ</mi></msub></mrow></msub><mo>[</mo><mi>w</mi><mo>(</mo><mi>τ</mi><mo>)</mo><msub><mi>G</mi><mn>0</mn></msub><mo>(</mo><mi>τ</mi><mo>)</mo><mo>]</mo></mrow></math></div>

Action의 확률뿐만 아니라 그 Action에 따라 방문하는 State의 분포 역시 Policy의 영향을 받는다. 충분한 Coverage가 있을 때 전체 Trajectory에 대한 Importance Sampling은 이러한 차이를 함께 반영할 수 있다.

단일 Action Ratio와 전체 Trajectory Ratio를 구분해야 하는 이유이다.

### 5.5. Variance Problem

Importance Sampling은 분포의 차이를 보정할 수 있지만, 실제 학습에서는 높은 Variance가 문제가 될 수 있다.

예를 들어 하나의 Action에 대한 Importance Weight가 1.1이라고 하자.

모든 Action의 Weight가 동일하다고 가정하면 Trajectory 길이에 따라 다음과 같이 증가한다.

| Trajectory 길이 | Importance Weight |
| ---: | ---: |
| 1 | 1.1 |
| 10 | 2.59 |
| 50 | 117.39 |
| 100 | 13,780.61 |

각 Action에서의 작은 확률 차이가 긴 Trajectory에서는 매우 큰 Weight로 이어질 수 있다.

반대로 Ratio가 1보다 작은 경우에는 Weight가 매우 작아질 수 있다.

이러한 문제는 수백 또는 수천 개의 Token으로 구성되는 LLM Response와 여러 차례의 Tool Execution을 포함하는 Agent Trajectory에서 특히 중요하다.

높은 Variance를 완화하기 위해 Weight Normalization, Weight Clipping, Per-decision Importance Sampling 등의 방법을 사용할 수 있다. 방법에 따라 Bias가 발생하거나 최적화하는 Objective가 바뀔 수 있다.

## 6. Importance Ratio in LLM Post-training

LLM에서 하나의 Action은 일반적으로 하나의 Token에 해당한다.

Behavior Policy가 생성한 Token을 대상으로 현재 Policy의 확률과 Behavior Policy의 확률을 비교하면 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>w</mi><mi>t</mi></msub><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><mfrac><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo></mrow><mrow><mi>μ</mi><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo></mrow></mfrac></mrow></math></div>

실제 구현에서는 작은 확률값을 직접 나누기보다 Log Probability의 차이를 이용하는 경우가 많다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>w</mi><mi>t</mi></msub><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><mi mathvariant="normal">exp</mi><mo>(</mo><mi mathvariant="normal">log</mi><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo><mo>−</mo><mi mathvariant="normal">log</mi><mi>μ</mi><mo>(</mo><msub><mi>y</mi><mi>t</mi></msub><mo>∣</mo><mi>x</mi><mo>,</mo><msub><mi>y</mi><mrow><mo>&lt;</mo><mi>t</mi></mrow></msub><mo>)</mo><mo>)</mo></mrow></math></div>

예를 들어 Behavior Policy에서 특정 Token의 생성 확률이 0.1이고 현재 Policy에서 해당 Token의 생성 확률이 0.15라면 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>w</mi><mi>t</mi></msub><mo>=</mo><mfrac><mrow><mn>0.15</mn></mrow><mrow><mn>0.1</mn></mrow></mfrac><mo>=</mo><mn>1.5</mn></mrow></math></div>

이를 해석하면 현재 Policy는 해당 Token을 Behavior Policy보다 1.5배 높은 확률로 생성한다는 의미이다.

이 Ratio는 PPO와 GRPO의 학습 Objective에 등장한다.

다만 Token-level Ratio가 전체 Sequence에 대한 분포 차이를 정확히 보정한다는 의미는 아니다. 알고리즘에 따라 이를 사용하는 방식과 목적이 다르다.

또한 실제 Behavior Policy의 확률을 정확히 사용하려면 Rollout 당시의 모델 버전뿐만 아니라 Temperature, Top-k 및 Top-p 등 실제 Action Sampling에 사용된 분포를 고려해야 한다. Sampling 분포와 학습에서 계산한 Log Probability가 일치하지 않으면 추가적인 Distribution Mismatch가 발생할 수 있다.

## 7. Are PPO and GRPO On-policy Algorithms?

PPO(Proximal Policy Optimization)는 일반적으로 On-policy 알고리즘으로 분류된다. 그러나 실제 학습 Objective에는 현재 Policy와 이전 Policy의 확률 비율이 등장한다. [2]

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>w</mi><mi>t</mi></msub><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><mfrac><mrow><msub><mi>π</mi><mi>θ</mi></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo></mrow><mrow><msub><mi>π</mi><mi mathvariant="normal">old</mi></msub><mo>(</mo><msub><mi>a</mi><mi>t</mi></msub><mo>∣</mo><msub><mi>s</mi><mi>t</mi></msub><mo>)</mo></mrow></mfrac></mrow></math></div>

그렇다면 PPO는 왜 On-policy라고 불리는 것일까?

PPO는 현재 Policy의 Snapshot인 πold를 사용해 Rollout을 생성한 뒤, 해당 데이터로 제한된 횟수의 Gradient Update를 수행한다.

1. 현재 Policy를 πold로 저장한다.
2. πold로 Rollout을 생성한다.
3. 동일한 Rollout Batch에 대해 여러 번의 Minibatch Update를 수행한다.
4. 다음 학습 Iteration에서는 업데이트된 Policy로 새로운 Rollout을 생성한다.

첫 번째 업데이트 이후에는 현재 Policy와 πold가 완전히 동일하지 않다.

PPO는 이러한 변화를 Probability Ratio와 Clipped Surrogate Objective를 이용해 고려한다. Clipping은 지나치게 큰 Policy 변화를 유도하는 최적화 신호를 제한하지만, Policy 변화의 크기를 엄밀하게 보장하는 것은 아니다.

PPO는 최근 Policy에서 수집한 데이터를 제한적으로 사용하는 구조이므로 통상적으로 On-policy 알고리즘으로 분류된다.

GRPO(Group Relative Policy Optimization) 역시 기본적으로 유사한 Rollout 기반 학습 구조를 사용하며, 동일한 Prompt에서 생성한 여러 Response의 Reward를 비교하여 학습 신호를 구성한다. [3]

### 7.1. Old Policy vs. Reference Policy

LLM RL에서는 Policy Model 외에도 Old Policy와 Reference Policy가 등장한다.

| Policy | 역할 |
| --- | --- |
| Current Policy | 현재 업데이트 중인 모델 |
| Old Policy | 일반적인 동기식 PPO/GRPO에서 현재 학습 Batch의 Rollout을 생성한 Policy |
| Reference Policy | 학습 과정에서 비교 기준으로 사용하는 Policy |

Old Policy는 일반적으로 Rollout을 새로 생성하는 학습 Iteration에 따라 갱신된다.

반면 Reference Policy는 SFT Model과 같이 학습 과정에서 기준으로 유지하는 모델인 경우가 많다. KL Divergence 등을 통해 현재 Policy가 기준 모델에서 지나치게 멀어지는 것을 완화하는 데 사용될 수 있다.

따라서 Old Policy와 Reference Policy는 서로 다른 역할을 담당한다.

PPO와 GRPO의 구체적인 Objective는 이후 별도의 글에서 살펴본다.

## 8. Online RL vs. Offline RL

On-policy 및 Off-policy와 별개로 Online RL 및 Offline RL이라는 분류도 존재한다.

두 분류의 기준은 다르다.

- **On-policy / Off-policy:** 경험을 생성한 Policy와 학습 대상 Policy의 관계
- **Online / Offline:** 학습 과정에서 Environment와 새롭게 상호작용하여 데이터를 수집할 수 있는지에 대한 구분

| 방식 | 특징 |
| --- | --- |
| Online On-policy RL | 현재 Policy에서 새로운 경험을 수집하며 학습 |
| Online Off-policy RL | 새로운 경험을 수집하는 동시에 이전 경험도 활용 |
| Offline RL | 사전에 수집된 고정된 Dataset을 이용해 학습 |

Offline RL은 학습 중 Target Policy로 새로운 경험을 생성하기 어려우므로 일반적으로 Off-policy 문제를 포함한다.

### 8.1. Is SFT Off-policy RL?

Teacher Model이 생성한 Trajectory를 이용해 Student Model을 SFT하는 상황을 고려해 보자.

데이터를 생성한 Model과 학습하는 Model이 다르다는 점에서는 Behavior Policy와 Target Policy가 다른 상황과 유사하다.

그러나 일반적인 SFT의 학습 목표는 Demonstration의 Likelihood를 최대화하는 것이지, Reward를 기반으로 Target Policy의 기대 Return을 최적화하는 것은 아니다.

따라서 Teacher Model의 데이터를 학습한다는 이유만으로 SFT를 Off-policy RL이라고 부르는 것은 정확하지 않다.

DPO 또한 고정된 Preference Dataset을 사용할 수 있지만, 이러한 특징만으로 일반적인 Off-policy RL 알고리즘과 동일하게 분류할 수는 없다.

데이터의 출처뿐만 아니라 학습 Objective까지 함께 고려해야 한다.

## 9. On-policy vs. Off-policy in Async RL

### 9.1. Synchronous RL Pipeline

Synchronous RL에서는 일반적으로 같은 학습 Iteration의 Rollout Generation과 Policy Update가 순차적으로 이루어진다.

| 단계 | Rollout Worker | Training Worker |
| --- | --- | --- |
| 1 | Policy v0으로 Rollout 생성 | 대기 |
| 2 | 대기 | Rollout을 이용해 v1 학습 |
| 3 | Policy v1으로 Rollout 생성 | 대기 |
| 4 | 대기 | Rollout을 이용해 v2 학습 |

이는 Rollout과 Training에 별도의 자원을 할당한 시스템을 단순화한 예시이다.

Rollout Generation 과정과 Training 과정이 서로를 기다리게 되면 하드웨어 활용률이 낮아질 수 있다.

특히 Agent Task는 필요한 Tool Call 수와 실행 시간이 서로 달라 Rollout의 완료 시점이 크게 차이 날 수 있다.

### 9.2. Asynchronous RL Pipeline

Asynchronous RL에서는 Rollout Worker와 Training Worker를 분리하고, Rollout Generation과 Policy Update를 중첩하여 실행할 수 있다.

예를 들어 다음과 같은 상황이 발생할 수 있다.

1. Rollout Worker가 Policy v0으로 Task 수행을 시작한다.
2. Training Worker가 다른 Rollout을 이용해 Policy를 v1으로 업데이트한다.
3. Training Worker가 추가 학습을 진행해 Policy를 v2로 업데이트한다.
4. 그 사이 시작했던 v0 Rollout이 완료된다.
5. 해당 데이터를 현재 Policy v2의 학습에 사용한다.

이 경우 Rollout을 생성한 Policy는 v0이지만 학습하는 Policy는 v2이다.

즉, Behavior Policy와 Current Policy가 달라지는 Off-policy 상황이 발생할 수 있다.

### 9.3. Policy Staleness

Policy Staleness는 Rollout을 생성할 때 사용한 Policy와 해당 데이터를 학습에 사용할 때의 Policy 사이에 발생하는 시간적 또는 분포적 차이와 관련된 문제이다.

Policy Version 차이를 이용해 단순화하면 다음과 같이 표현할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>Δ</mi><mi>v</mi><mo>=</mo><msub><mi>v</mi><mi mathvariant="normal">trainer</mi></msub><mo>−</mo><msub><mi>v</mi><mi mathvariant="normal">rollout</mi></msub></mrow></math></div>

앞선 예시에서는 v2와 v0 사이의 Version 차이가 2이다.

다만 Version 차이가 동일하더라도 실제 Action Probability Distribution이 얼마나 달라졌는지는 서로 다를 수 있다.

따라서 Policy Version뿐만 아니라 Probability Ratio나 KL Divergence 등을 함께 고려할 수 있다.

Policy Staleness를 처리하기 위한 접근은 다음과 같다.

- Rollout Worker의 Weight를 주기적으로 동기화
- 지나치게 오래된 Rollout을 Filtering
- 허용 가능한 Policy Lag 제한
- Importance Weighting을 이용한 Off-policy Correction

Actor와 Learner를 분리하고 Off-policy Correction을 적용하는 접근은 IMPALA 등의 기존 분산 강화학습 연구에서도 찾아볼 수 있다. [4]

Asynchronous RL에서는 Hardware Utilization과 학습 안정성 사이의 Trade-off를 고려해야 한다.

## 10. Summary

| 구분 | On-policy | Off-policy |
| --- | --- | --- |
| Behavior Policy | 학습 대상 Policy와 일치 | 학습 대상 Policy와 다를 수 있음 |
| 데이터 활용 | 주로 최근에 수집한 경험 | 이전 또는 다른 Policy의 경험 활용 가능 |
| Sample Efficiency | 상대적으로 낮을 수 있음 | 데이터 재사용을 통해 개선 가능 |
| 주요 문제 | 반복적인 Rollout 생성 비용 | Distribution Mismatch |
| 대표 알고리즘 | REINFORCE, PPO | Q-learning, DQN, SAC |
| LLM 학습 관련 개념 | 최신 Policy 기반 Rollout | Policy Lag, Asynchronous RL |

On-policy와 Off-policy의 핵심 차이는 학습 데이터를 생성한 Policy와 학습 대상 Policy의 관계에 있다.

Importance Sampling은 서로 다른 확률분포에서 생성된 데이터를 이용하여 Target Distribution의 기댓값을 추정하는 방법이다. 그러나 Trajectory가 길거나 두 Policy의 차이가 큰 경우 높은 Variance가 발생할 수 있다.

LLM Post-training에서는 이러한 문제가 Probability Ratio, Rollout Reuse, Policy Staleness와 연결된다.

다음 글에서는 Policy의 기대 Return을 최대화하기 위해 실제로 Gradient를 어떻게 계산하는지 살펴본다.

## References

1. Sutton and Barto (2018). [Reinforcement Learning: An Introduction, 2nd Edition](http://incompleteideas.net/book/the-book-2nd.html). Chapter 5.
2. Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
3. Shao et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300).
4. Espeholt et al. (2018). [IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures](https://arxiv.org/abs/1802.01561).
5. [LLM Post-training (2): Policy, Action & Rollout](/blog/articles/llm-post-training-02/).
