---
layout: tech-note
blog_post: true
training_visuals: true
title: "LLM Training Fundamentals (1): Batch Size, Step, Epoch, Token Budget"
description: "Micro Batch와 Global Batch의 차이부터 gradient 추정, sequence length, token budget, 학습 실험 설계까지."
category: training-fundamentals
category_label: Training Fundamentals
tags: [LLM, training, batch-size, data-parallelism, gradient-accumulation, token-budget, warmup]
date: 2026-12-09
published_at: "2026-12-09T15:54:19+09:00"
status: Note
permalink: /blog/articles/training-fundamentals-01/
---

LLM을 학습시킬 때는 모델과 데이터셋을 선택하는 것 외에도 다양한 학습 하이퍼파라미터를 결정해야 한다.

- Batch size는 클수록 좋은 것일까?
- GPU 메모리가 충분하지 않다면 batch size를 어떻게 설정해야 할까?
- Sequence length가 달라지면 동일한 batch size에서도 학습량이 달라지는가?
- 서로 다른 데이터셋을 비교할 때 epoch와 step 중 무엇을 동일하게 설정해야 할까?
- Batch size를 변경하면 learning rate도 변경해야 할까?

이러한 질문에 답하기 위해서는 먼저 학습량을 정의하는 기본 단위와 학습 설정 간의 관계를 이해해야 한다.

이번 글에서는 일반적인 딥러닝의 학습 원리에서 출발하여 LLM 학습에서 추가로 고려해야 할 요소들을 살펴본다.

## 1. Batch Size란?

딥러닝 모델을 학습시키는 과정은 크게 다음과 같이 구성된다.

1. **Forward Pass:** 입력 데이터를 모델에 전달하여 예측값을 계산한다.
2. **Loss Computation:** 예측값과 학습 목표를 비교하여 loss를 계산한다.
3. **Backward Pass:** 역전파를 통해 각 파라미터에 대한 gradient를 계산한다.
4. **Optimizer Update:** 계산된 gradient를 이용해 모델의 파라미터를 업데이트한다.

전체 학습 데이터에 대한 gradient를 매번 계산하는 것은 많은 연산량과 메모리를 요구한다. 따라서 일반적으로 전체 데이터의 일부를 사용하여 gradient를 추정하고 모델을 업데이트한다.

이때 사용하는 데이터의 묶음을 batch라고 한다.

그러나 대규모 모델을 학습할 때는 한 번의 forward/backward 과정에서 사용하는 데이터의 수와 한 번의 optimizer update에 사용하는 데이터의 수가 반드시 일치하지 않는다.

이를 구분하기 위해 Micro Batch Size와 Global Batch Size라는 개념을 사용한다.

## 2. Micro Batch Size와 Global Batch Size

### 2.1. Micro Batch Size (MBS)

Micro Batch Size는 한 번의 forward/backward 과정에서 하나의 data-parallel replica가 처리하는 sequence의 수이다.

일반적인 Data Parallelism 환경에서 GPU 하나가 모델 복제본 하나를 담당한다고 가정하면, GPU 하나가 한 번에 처리하는 데이터의 수라고 이해할 수 있다.

Micro Batch Size는 주로 다음 요소에 의해 제약된다.

- GPU 메모리 용량
- 모델의 크기
- Sequence length
- Activation memory
- 연산 정밀도
- 메모리 최적화 기법

Micro Batch Size가 커지면 동시에 처리하는 데이터가 증가하므로 일반적으로 activation memory 사용량도 증가한다. 따라서 하드웨어가 감당할 수 있는 범위에서 설정해야 한다.

### 2.2. Global Batch Size (GBS)

Global Batch Size는 한 번의 optimizer update에 사용되는 전체 sequence의 수이다.

즉, 모델 파라미터를 한 번 업데이트할 때 총 몇 개의 sequence에서 계산한 gradient를 반영할 것인지를 의미한다.

| 구분 | Micro Batch Size | Global Batch Size |
|---|---|---|
| 기준 | Forward/Backward | Optimizer Update |
| 의미 | 모델 복제본 하나가 한 번에 처리하는 데이터 수 | 한 번의 파라미터 업데이트에 사용하는 전체 데이터 수 |
| 주요 고려사항 | GPU 메모리 및 연산 효율 | Gradient 추정 및 학습 최적화 |

GPU 한 개를 사용하고 Micro Batch Size가 2라고 가정하자.

GPU가 한 번에 데이터 2개만 처리할 수 있더라도, 반드시 데이터 2개를 처리할 때마다 모델을 업데이트해야 하는 것은 아니다.

여러 번의 forward/backward 과정에서 계산한 gradient를 누적한 뒤 모델을 업데이트할 수도 있다. 이러한 방법을 Gradient Accumulation이라고 한다.

### 2.3. Gradient Accumulation Steps

Gradient Accumulation Steps는 한 번의 optimizer update를 수행하기 전에 몇 번의 micro step에서 계산한 gradient를 누적할 것인지를 의미한다.

예를 들어 Micro Batch Size = 2, Gradient Accumulation Steps = 3, GPU = 1인 설정을 생각해 보자.

| Micro Step | 처리하는 데이터 | Gradient | 파라미터 업데이트 |
|---|---|---|---|
| 1 | Sample 1, 2 | g₁ 계산 | X |
| 2 | Sample 3, 4 | g₂ 누적 | X |
| 3 | Sample 5, 6 | g₃ 누적 | O |

총 3번의 forward/backward 과정에서 6개의 데이터를 처리한 후 한 번의 optimizer update를 수행한다.

각 micro batch의 loss 계산 대상 수가 같고 동일한 가중치를 적용한다면, 세 gradient의 평균을 사용하여 전체 6개 데이터에 대한 평균 gradient를 얻을 수 있다. 따라서 이 경우 Global Batch Size는 6이다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>g</mi><mo>=</mo><mfrac><mrow><msub><mi>g</mi><mn>1</mn></msub><mo>+</mo><msub><mi>g</mi><mn>2</mn></msub><mo>+</mo><msub><mi>g</mi><mn>3</mn></msub></mrow><mn>3</mn></mfrac></mrow></math></div>

여기서 Gradient Accumulation Steps와 Training Steps를 구분할 필요가 있다.

| 용어 | 의미 |
|---|---|
| Micro Step | 한 번의 forward/backward 과정 |
| Optimizer Step | 한 번의 모델 파라미터 업데이트 |
| Gradient Accumulation Steps | Optimizer Step 하나를 구성하는 Micro Step의 수 |
| Training Steps | 이 글에서는 전체 Optimizer Step의 수 |

Gradient Accumulation Steps에 'Steps'라는 단어가 사용되지만, 이는 모델을 몇 번 업데이트하는지를 의미하지 않는다. 한 번의 업데이트를 수행하기까지 몇 번의 gradient 계산을 거치는지를 의미한다.

또한 LLM에서는 micro batch별로 loss 계산에 포함되는 유효 토큰 수가 다를 수 있다. 이 경우 micro batch의 gradient를 단순히 평균하는 것이 전체 batch에 대한 올바른 gradient와 일치하지 않을 수 있다.

**Gradient Accumulation의 구체적인 구현 방법과 loss normalization 문제는 이후 별도의 글에서 다룰 예정이다.** [2]

## 3. Data Parallel Size

여러 GPU를 사용하는 학습 환경에서는 Data Parallel Size도 고려해야 한다.

Data Parallelism(DP)은 동일한 모델의 복제본들이 서로 다른 학습 데이터를 병렬로 처리하고, gradient를 동기화하여 모델을 학습시키는 방법이다.

예를 들어 GPU 4개에 동일한 모델을 각각 배치하고, GPU당 Micro Batch Size를 2로 설정한다고 가정하자.

| GPU | 모델 | 처리하는 데이터 |
|---|---|---|
| GPU 0 | Model Replica 1 | Sample 1, 2 |
| GPU 1 | Model Replica 2 | Sample 3, 4 |
| GPU 2 | Model Replica 3 | Sample 5, 6 |
| GPU 3 | Model Replica 4 | Sample 7, 8 |

각 GPU는 데이터 2개를 처리하지만, 전체 모델 복제본이 한 번에 처리하는 데이터의 수는 8개이다. 이때 Data Parallel Size는 4이다.

### Data Parallel Size와 GPU 개수는 항상 같은가?

그렇지 않다.

대규모 LLM은 모델 전체를 하나의 GPU에 배치하기 어려울 수 있다. 이러한 경우 Tensor Parallelism(TP), Pipeline Parallelism(PP) 등의 기법을 통해 모델의 연산이나 파라미터를 여러 GPU에 분산시킨다.

예를 들어 GPU 8개를 사용하더라도 모델 하나를 처리하기 위해 GPU 4개가 필요하다면, 서로 다른 데이터를 처리하는 모델 그룹은 2개이다.

| Configuration | A | B | C |
|---|---:|---:|---:|
| Total GPUs | 8 | 8 | 8 |
| Tensor Parallel Size | 1 | 2 | 4 |
| Pipeline Parallel Size | 1 | 1 | 1 |
| Data Parallel Size | 8 | 4 | 2 |

기본적인 DP, TP, PP 조합에서는 다음 관계가 성립한다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>N</mi><mtext>GPU</mtext></msub><mo>=</mo><mi>DP</mi><mo>×</mo><mi>TP</mi><mo>×</mo><mi>PP</mi></mrow></math></div>

다른 병렬화 전략을 함께 사용하면 GPU의 구성 관계는 달라질 수 있다.

Data Parallel Size는 물리적인 GPU 개수 자체가 아니라, 서로 다른 데이터를 처리하는 논리적인 모델 복제본의 수로 이해하는 것이 중요하다. [3]

각 병렬화 기법의 상세 원리는 Distributed Training 시리즈에서 다룰 예정이다.

## 4. Global Batch Size 계산

앞서 설명한 세 가지 개념을 이용하면 일정한 micro batch size와 완전한 accumulation window를 가정할 때 Global Batch Size를 계산할 수 있다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>B</mi><mtext>global</mtext></msub><mo>=</mo><msub><mi>B</mi><mtext>micro</mtext></msub><mo>×</mo><msub><mi>D</mi><mtext>DP</mtext></msub><mo>×</mo><mi>A</mi></mrow></math></div>

예를 들어 다음과 같은 학습 환경을 가정하자.

| Parameter | Value |
|---|---:|
| Micro Batch Size | 2 |
| Data Parallel Size | 4 |
| Gradient Accumulation Steps | 3 |
| Global Batch Size | 24 |

| | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| Micro Step 1 | 1, 2 | 3, 4 | 5, 6 | 7, 8 |
| Micro Step 2 | 9, 10 | 11, 12 | 13, 14 | 15, 16 |
| Micro Step 3 | 17, 18 | 19, 20 | 21, 22 | 23, 24 |

각 micro step에서 8개의 sequence를 병렬로 처리하고, 이러한 과정을 3번 반복한다. 결과적으로 24개의 sequence에서 계산된 gradient를 사용하여 모델을 한 번 업데이트한다.

<div class="training-viz" data-viz="batch" data-title="Micro Batch &amp; Global Batch Simulator">MBS 2 × DP 4 × Accumulation 3 = GBS 24. 설정을 조작하려면 JavaScript가 필요하다.</div>

### 동일한 GBS에서도 MBS는 달라질 수 있다

GPU 한 개에서 Global Batch Size를 8로 고정한다면 다음과 같은 학습 설정이 모두 가능하다.

| Micro Batch Size | Accumulation Steps | Global Batch Size |
|---:|---:|---:|
| 1 | 8 | 8 |
| 2 | 4 | 8 |
| 4 | 2 | 8 |
| 8 | 1 | 8 |

동일한 데이터를 사용하고 gradient를 적절히 정규화한다면, 이론적으로 동일한 gradient를 얻을 수 있다. 실제 학습에서는 난수, 연산 정밀도, 모델 구조 등의 영향으로 차이가 발생할 수 있다.

Micro Batch Size가 작을수록 한 번에 저장해야 하는 activation이 줄어들지만, forward/backward 과정을 더 많이 반복해야 한다.

따라서 Gradient Accumulation은 학습에 사용하고 싶은 Global Batch Size와 GPU 메모리가 허용하는 Micro Batch Size를 분리하여 설정할 수 있도록 해주는 기법이다. [2, 3]

## 5. 왜 Global Batch Size가 중요한가?

Global Batch Size는 단순히 한 번에 처리하는 데이터의 양을 의미하는 것을 넘어, 모델을 최적화하는 과정에도 영향을 준다. 이를 통계적인 관점에서 살펴보자.

### 5.1. Gradient Estimation

학습 데이터가 N개 존재한다고 가정하자.

전체 데이터에 대한 평균 loss를 목적함수로 정의하면, 전체 데이터의 gradient를 계산하여 loss를 감소시키는 방향으로 파라미터를 업데이트할 수 있다.

하지만 모든 업데이트마다 전체 데이터에 대한 gradient를 계산하는 것은 비효율적이다. 따라서 전체 데이터의 일부를 사용하여 gradient를 추정한다.

배치 크기가 B이고 샘플별 loss에 동일한 가중치를 적용한다면, batch gradient는 각 샘플에서 계산한 gradient의 평균이다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>g</mi><mi>B</mi></msub><mo>=</mo><mfrac><mn>1</mn><mi>B</mi></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>B</mi></munderover><msub><mi>g</mi><mi>i</mi></msub></mrow></math></div>

여기서 B가 Global Batch Size에 해당한다. 이를 통계학의 표본평균과 연결하여 이해할 수 있다.

독립적이고 동일한 분포에서 추출한 샘플을 가정하면, gradient의 특정 성분에 대한 추정량의 분산은 다음과 같다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>Var</mi><mo>(</mo><msub><mi>g</mi><mi>B</mi></msub><mo>)</mo><mo>=</mo><mfrac><msup><mi>σ</mi><mn>2</mn></msup><mi>B</mi></mfrac></mrow></math></div>

즉, 표본 크기인 B가 증가할수록 gradient 추정량의 분산은 감소한다.

| Batch Size | Gradient 분산 | Gradient 표준편차 |
|---:|---:|---:|
| 1 | σ² | σ |
| 4 | σ² / 4 | σ / 2 |
| 16 | σ² / 16 | σ / 4 |
| 64 | σ² / 64 | σ / 8 |

작은 batch에서는 어떤 데이터가 포함되었는지에 따라 gradient가 크게 달라질 수 있다. 반면 큰 batch에서는 더 많은 데이터를 바탕으로 gradient를 추정하므로 일반적으로 업데이트 방향의 변동성이 감소한다.

다만 실제 LLM 학습에서는 데이터 간 상관관계, 토큰별 loss 가중치, 데이터 길이 등의 영향이 있으므로 위 관계는 단순화된 통계적 설명이다.

<div class="training-viz" data-viz="variance" data-title="Batch Size &amp; Gradient Variance">독립 샘플 가정에서 분산은 σ²/B이다.</div>

### 5.2. Batch Size는 클수록 좋은가?

Gradient 추정의 분산이 작아진다면 batch size를 최대한 크게 설정하는 것이 좋지 않을까?

반드시 그렇지는 않다. 학습 데이터가 1,024개이며 전체 데이터를 한 번씩 학습한다고 가정하자.

| Global Batch Size | Optimizer Updates |
|---:|---:|
| 16 | 64 |
| 32 | 32 |
| 64 | 16 |
| 256 | 4 |
| 1,024 | 1 |

모든 설정이 동일한 양의 데이터를 학습하지만, 모델 파라미터를 업데이트하는 횟수는 다르다.

큰 batch를 사용하면 각 업데이트에서 gradient를 안정적으로 추정할 수 있는 반면, 동일한 데이터 예산에서는 업데이트 횟수가 감소한다.

또한 batch size를 증가시키면 gradient 추정의 정확도가 개선되더라도, 학습에 필요한 데이터나 연산량이 그만큼 효율적으로 감소하는 것은 아니다.

이러한 문제는 Critical Batch Size라는 개념과 관련된다. McCandlish et al. (2018)은 Gradient Noise Scale을 활용해 큰 배치가 유용한 규모를 추정하는 방법을 제시하였다. 이후 Critical Batch Size Revisited (2025)는 언어 모델 학습에서 적절한 배치 규모를 경험적으로 측정하는 방법을 다루었다. [6, 7]

따라서 적절한 Global Batch Size는 모델, 데이터, optimizer, learning rate 및 학습 단계에 따라 달라질 수 있다.

### 5.3. Global Batch Size와 Learning Rate

SGD의 파라미터 업데이트 식을 생각해 보자.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>θ</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mi>θ</mi><mi>t</mi></msub><mo>−</mo><mi>η</mi><msub><mi>g</mi><mi>B</mi></msub></mrow></math></div>

- θ: 모델 파라미터
- η: Learning Rate
- g_B: Batch Gradient

Global Batch Size는 gradient를 얼마나 많은 데이터로 추정하는지 결정한다. Learning Rate는 추정된 gradient 방향으로 파라미터를 얼마나 이동시킬 것인지 결정한다.

배치 크기가 달라지면 gradient의 통계적 특성과 업데이트 횟수가 달라지므로, 기존 learning rate가 새로운 batch size에도 적절하다고 보장할 수 없다.

따라서 Global Batch Size와 Learning Rate는 함께 고려해야 하는 하이퍼파라미터이다.

Batch Size와 Learning Rate의 관계를 다루는 Linear Scaling Rule, Square Root Scaling Rule, Gradient Noise Scale 및 Critical Batch Size는 이후 글에서 자세히 살펴볼 예정이다.

## 6. LLM에서 Sequence Length가 중요한 이유

지금까지는 batch에 포함되는 sequence 수를 기준으로 학습량을 설명했다.

그러나 LLM에서는 sequence의 길이도 중요한 변수이다. 동일한 Global Batch Size를 사용하더라도 각 sequence의 길이에 따라 실제 처리하는 토큰 수가 달라지기 때문이다.

| Configuration | A | B |
|---|---:|---:|
| Global Batch Size | 4 | 4 |
| Sequence Length | 2,048 | 16,384 |
| 최대 토큰 수 | 8,192 | 65,536 |

두 설정의 배치 크기는 동일하지만 B는 A보다 8배 많은 토큰을 처리할 수 있다.

### 6.1. Sequence Length와 GPU Memory

LLM 학습에서 GPU 메모리를 사용하는 주요 요소는 다음과 같다. [5]

| 구성 요소 | 설명 |
|---|---|
| Model Parameters | 모델의 가중치 |
| Gradients | 파라미터에 대해 계산한 gradient |
| Optimizer States | Momentum, variance 등의 optimizer 내부 상태 |
| Activations | 역전파에 필요한 forward 과정의 중간 계산 결과 |
| Temporary Buffers | 연산 과정에서 필요한 임시 메모리 |

Sequence Length가 증가하면 특히 activation memory와 attention 관련 연산 비용이 증가한다.

일반적인 Full Self-Attention의 attention 연산량은 sequence length L에 대해 O(L²)의 복잡도를 가진다.

따라서 Sequence Length가 두 배로 증가하면 Full Attention에 해당하는 연산량은 약 네 배로 증가할 수 있다.

FlashAttention과 같은 기법은 attention matrix 전체를 GPU 메모리에 저장하지 않고 계산할 수 있도록 하여 메모리 사용량과 데이터 이동 비용을 줄인다. 다만 기본적인 Full Attention의 이차 연산 복잡도 자체를 제거하는 것은 아니다. [8]

이러한 이유로 Sequence Length가 증가하면 설정 가능한 Micro Batch Size가 감소할 수 있다.

### 6.2. Max Sequence Length는 어떻게 결정하는가?

모델이 최대 128K 토큰의 context를 지원한다고 해서 학습에도 항상 128K의 maximum sequence length를 사용해야 하는 것은 아니다.

다음과 같은 요소를 함께 고려해야 한다.

- 학습 데이터의 토큰 길이 분포
- Truncation으로 인한 정보 손실
- 모델이 지원하는 context length
- GPU 메모리 용량
- Micro Batch Size
- 학습 처리량
- Padding 및 Sequence Packing 효율

특히 긴 reasoning trace나 agent trajectory를 학습시키는 경우, 지나치게 짧은 maximum sequence length를 설정하면 중요한 중간 reasoning 또는 최종 응답이 잘릴 수 있다.

반대로 필요 이상으로 긴 maximum sequence length를 사용하고 실제로 그 길이까지 padding하거나 처리한다면 불필요한 메모리와 연산 비용이 발생할 수 있다.

따라서 먼저 데이터의 길이 분포를 분석하고, 정보 보존과 학습 비용 사이의 균형을 고려하여 설정해야 한다.

LLM 학습에서 발생하는 메모리 문제는 GPU 용량 부족으로 인한 OOM과 메모리 대역폭에 의한 성능 병목으로도 구분할 수 있다.

Sequence Length와 GPU Memory의 관계는 다음 글에서 더욱 자세히 다룬다.

## 7. Training Step과 Epoch

### 7.1. Training Step

이 글에서 Training Step은 모델의 파라미터를 한 번 업데이트하는 Optimizer Step을 의미한다. Gradient Accumulation을 사용하는 경우 여러 Micro Step이 하나의 Training Step을 구성한다.

### 7.2. Epoch

Epoch는 전체 학습 데이터셋을 한 번 순회하는 것을 의미한다.

학습에 사용하는 sequence 수를 N, Global Batch Size를 B라고 하자. 불완전한 마지막 배치가 없고 모든 데이터를 한 번씩 처리한다면 다음 관계가 성립한다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtext>Steps per epoch</mtext><mo>=</mo><mfrac><mi>N</mi><mi>B</mi></mfrac><mo>,</mo><mspace width="1em"/><msub><mi>S</mi><mtext>total</mtext></msub><mo>=</mo><mfrac><mi>N</mi><mi>B</mi></mfrac><mo>×</mo><mi>E</mi></mrow></math></div>

예를 들어 6,400개의 sequence를 3 Epoch 동안 학습하는 경우를 생각해 보자.

| Global Batch Size | Steps per Epoch | Total Steps |
|---:|---:|---:|
| 16 | 400 | 1,200 |
| 32 | 200 | 600 |
| 64 | 100 | 300 |
| 128 | 50 | 150 |

동일한 Epoch를 사용하더라도 Global Batch Size에 따라 파라미터 업데이트 횟수가 달라진다.

실제 Training Step 수는 마지막 배치 처리 방식, Distributed Sampler, Sequence Packing 및 학습 프레임워크의 설정에도 영향을 받는다. [1]

<div class="training-viz" data-viz="steps" data-title="Training Budget Simulator">6,400 sequences × 3 epochs에서 GBS 32인 경우 600 optimizer steps.</div>

## 8. Tokens per Step과 Token Budget

LLM에서는 한 번의 업데이트에 사용하는 sequence의 수뿐만 아니라 토큰의 수도 중요하다.

모든 sequence가 동일한 길이 L을 가진다고 가정하면,

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>T</mi><mtext>step</mtext></msub><mo>=</mo><msub><mi>B</mi><mtext>global</mtext></msub><mo>×</mo><mi>L</mi><mo>,</mo><mspace width="1em"/><msub><mi>T</mi><mtext>total</mtext></msub><mo>=</mo><msub><mi>T</mi><mtext>step</mtext></msub><mo>×</mo><mi>S</mi></mrow></math></div>

예를 들어 다음과 같은 학습 설정을 가정하자.

| Parameter | Value |
|---|---:|
| Global Batch Size | 32 |
| Sequence Length | 4,096 |
| Training Steps | 500 |
| Tokens per Step | 131,072 |
| Total Token Slots | 65,536,000 |

전체 학습에서 약 65.5M개의 토큰 위치를 처리하는 설정이다. 그러나 실제 모든 sequence가 maximum sequence length까지 채워지는 것은 아니다.

### 8.1. Token Count의 세 가지 기준

| 구분 | 의미 |
|---|---|
| Allocated Token Slots | Padding을 포함한 입력 텐서의 토큰 위치 수 |
| Non-padding Tokens | Padding을 제외한 실제 입력 토큰 수 |
| Supervised Tokens | Loss 계산의 대상이 되는 토큰 수 |

예를 들어 SFT 데이터의 sequence length가 4,096이며 다음과 같이 구성되어 있다고 가정하자.

| 구성 | Tokens |
|---|---:|
| Prompt | 1,000 |
| Completion | 2,000 |
| Padding | 1,096 |

이때 completion에 대해서만 loss를 계산한다면 다음과 같이 구분할 수 있다.

| 기준 | Tokens |
|---|---:|
| Allocated Token Slots | 4,096 |
| Non-padding Tokens | 3,000 |
| Supervised Tokens | 2,000 |

실제 supervised token 수는 causal shifting, label masking 및 데이터 처리 방식에 따라 달라질 수 있다.

Hugging Face TRL에서는 `completion_only_loss` 및 `assistant_only_loss` 등의 설정을 통해 loss 계산 대상 토큰을 제어할 수 있다. [4]

따라서 동일한 Global Batch Size와 Sequence Length로 학습하더라도 실제 gradient 계산에 기여하는 유효 토큰의 수는 다를 수 있다.

## 9. Sequence Packing

길이가 서로 다른 데이터를 모두 maximum sequence length에 맞추어 padding하면 불필요한 토큰 위치가 많아질 수 있다.

Sequence Packing은 여러 개의 짧은 학습 샘플을 하나의 sequence에 배치하여 데이터 처리 효율을 높이는 방법이다.

예를 들어 maximum sequence length가 4,096이며 다음 세 개의 샘플이 있다고 가정하자.

- Sample A: 1,000 tokens
- Sample B: 1,500 tokens
- Sample C: 1,200 tokens

각 샘플을 개별적으로 padding하는 경우 총 12,288개의 토큰 슬롯이 필요하다. 반면 세 샘플을 하나의 sequence에 packing하면 4,096개의 토큰 슬롯에 3,700개의 유효 토큰을 담을 수 있다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtext>Packing efficiency</mtext><mo>=</mo><mfrac><mtext>Non-padding tokens</mtext><mtext>Allocated token slots</mtext></mfrac></mrow></math></div>

| 방식 | Token Slots | Non-padding Tokens | Efficiency |
|---|---:|---:|---:|
| 개별 Padding | 12,288 | 3,700 | 30.1% |
| Sequence Packing | 4,096 | 3,700 | 90.3% |

이 예시는 구분 토큰 등의 추가 비용과 dynamic padding을 제외하고 계산한 것이다.

<div class="training-viz" data-viz="packing" data-title="Padding vs. Sequence Packing">개별 padding 30.1%, packing 90.3% (4,096 slots 기준).</div>

실제 packing 과정에서는 샘플 경계, attention mask, position ID, truncation 및 loss masking을 고려해야 한다. [4]

Packing이 적용된 환경에서는 하나의 학습 sequence에 여러 원본 샘플이 포함될 수 있다. 따라서 다음 개념을 구분할 필요가 있다.

- 원본 데이터셋의 샘플 수
- Packing 이후의 학습 sequence 수
- 실제 입력 토큰 수
- Loss 계산에 포함된 유효 토큰 수

Global Batch Size를 기록할 때 어떤 단위를 사용하는지도 명시하는 것이 중요하다.

## 10. Learning Rate Warmup과 Scheduling

학습 과정에서 Learning Rate는 반드시 일정하게 유지되는 것은 아니다.

Learning Rate Warmup은 학습 초기에는 작은 Learning Rate를 사용하고, 일정 기간 동안 점차 목표 Learning Rate까지 증가시키는 방법이다.

예를 들어 전체 학습을 1,000 Optimizer Step으로 설정하고 처음 100 Step 동안 Warmup을 적용할 수 있다.

Warmup 이후에는 Constant, Linear Decay, Cosine Decay 등의 Learning Rate Schedule을 사용할 수 있다.

<div class="training-viz" data-viz="warmup" data-title="Learning Rate Warmup &amp; Scheduling">1,000 steps 중 100 steps warmup (예시).</div>

Warmup은 학습 초기의 불안정성을 완화하는 데 사용될 수 있다. 다만 모든 상황에서 동일한 warmup 비율이 적절한 것은 아니다.

Global Batch Size가 변경되면 동일한 Epoch에서의 전체 Optimizer Step 수가 달라진다. 따라서 Warmup Steps와 Learning Rate Schedule 역시 함께 고려해야 한다. [1]

Warmup이 학습 안정성에 영향을 미치는 구체적인 원리와 적절한 설정 방법은 Learning Rate Warmup & Scheduling 글에서 다룰 예정이다.

## 11. 서로 다른 데이터셋을 비교할 때 무엇을 통제해야 하는가?

실제 LLM 학습 실험에서는 서로 다른 길이 분포를 가진 데이터셋을 비교하는 경우가 있다.

예를 들어 동일한 수의 질문에 대해 길이가 다른 reasoning trace를 생성하고, 각각의 데이터셋으로 SFT를 수행한다고 가정하자.

| Dataset | A | B |
|---|---:|---:|
| 원본 샘플 수 | 1,000 | 1,000 |
| 평균 토큰 길이 | 1,000 | 2,000 |
| 데이터셋 총 토큰 수 | 1M | 2M |
| Epochs | 3 | 3 |
| 누적 입력 토큰 수 | 3M | 6M |

두 데이터셋은 동일한 수의 샘플로 구성되어 있으며 동일한 횟수의 Epoch 동안 학습한다. 하지만 실제 모델이 처리하는 토큰 수는 두 배 차이가 난다.

이러한 실험에서 무엇을 동일하게 유지해야 공정한 비교가 되는 것일까?

| 통제 기준 | 의미 |
|---|---|
| Sample Budget | 동일한 수의 원본 샘플 |
| Epoch Budget | 동일한 데이터셋 순회 횟수 |
| Step Budget | 동일한 optimizer update 횟수 |
| Token Budget | 동일한 입력 또는 supervised token 수 |
| Compute Budget | 동일한 연산량 또는 학습 자원 |

데이터셋의 길이와 구성이 다르다면 모든 조건을 동시에 동일하게 설정하기 어려울 수 있다.

예를 들어 두 데이터셋의 Epoch와 Optimizer Step을 동일하게 맞추기 위해 서로 다른 Global Batch Size를 사용하면, 한 번의 gradient 추정에 사용되는 데이터의 양이 달라질 수 있다.

반대로 Global Batch Size를 동일하게 유지하더라도 packing 이후의 sequence 수가 다르면 전체 Optimizer Step 수가 달라질 수 있다.

또한 입력 토큰 수를 동일하게 맞추더라도 supervised token 수나 attention 연산량이 같다는 보장은 없다.

따라서 실험의 목적에 따라 우선적으로 통제할 변수를 결정하고, 통제되지 않은 변수의 차이를 명시해야 한다.

## 12. 실제 LLM 학습 설정을 결정하는 과정

앞서 설명한 개념들을 종합하면 다음과 같은 순서로 학습 설정을 검토할 수 있다.

| 단계 | 고려할 요소 |
|---|---|
| 1. Dataset Analysis | 데이터 크기, 길이 분포, 데이터 품질 |
| 2. Sequence Length | Truncation, 정보 손실, 모델의 context length |
| 3. Memory Optimization | Mixed Precision, Gradient Checkpointing, FlashAttention |
| 4. Micro Batch Size | GPU 메모리 제약 및 학습 처리량 |
| 5. Global Batch Size | Gradient 추정 및 학습 최적화 |
| 6. Gradient Accumulation | 목표 GBS를 구현하기 위한 누적 횟수 |
| 7. Training Budget | Epoch, Step, Token Budget |
| 8. Learning Rate | Batch Size와 optimizer에 적합한 LR |
| 9. Scheduling | Warmup, Linear Decay, Cosine Decay |
| 10. Pilot Experiment | Loss, Validation Performance, Gradient Norm, Throughput 확인 |

이 과정은 반드시 순차적으로 한 번만 수행되는 것은 아니다.

예를 들어 학습 데이터의 길이 분포를 고려하여 maximum sequence length를 설정한 뒤, GPU 메모리에 적합한 Micro Batch Size를 탐색할 수 있다.

이후 Gradient Accumulation을 이용하여 원하는 Global Batch Size를 구성하고, Learning Rate와 Global Batch Size의 여러 조합에 대해 소규모 실험을 수행할 수 있다.

실험 결과를 바탕으로 batch size, learning rate, warmup 및 training budget을 반복적으로 조정하는 과정이 필요하다.

**중요한 것은 GPU 메모리에 들어가는 학습 설정을 찾는 것과 모델이 효과적으로 학습되는 설정을 찾는 것이 서로 다른 문제라는 점이다.**

## Conclusion

LLM 학습에서는 크게 두 가지 관점에서 학습 설정을 고려해야 한다.

**Hardware Efficiency**

- Sequence Length
- Micro Batch Size
- GPU Memory
- Data Parallel Size
- Gradient Accumulation
- Sequence Packing

**Optimization & Training Dynamics**

- Global Batch Size
- Gradient Estimation
- Learning Rate
- Training Steps
- Warmup & Scheduling
- Token Budget

이 두 관점은 서로 독립적이지 않으며 실제 학습 과정에서 긴밀하게 연결된다.

Micro Batch Size는 하드웨어가 한 번에 처리할 수 있는 데이터의 양과 관련되고, Global Batch Size는 한 번의 optimizer update에 사용할 데이터의 양과 관련된다.

Gradient Accumulation은 이 두 배치 크기를 분리하여 설정할 수 있도록 한다.

그러나 배치 크기를 늘릴 수 있다는 것이 반드시 늘려야 한다는 의미는 아니다.

적절한 Global Batch Size와 Learning Rate를 함께 결정하고, 학습 데이터의 길이와 유효 토큰 수, 전체 업데이트 횟수 및 학습 안정성을 고려해야 한다.

다음 글에서는 Sequence Length가 LLM의 GPU Memory 사용량에 어떤 영향을 미치는지, 학습 과정에서 메모리를 차지하는 주요 요소는 무엇인지 살펴볼 예정이다.

## References

1. [Hugging Face Transformers — Trainer](https://huggingface.co/docs/transformers/main_classes/trainer)
2. [Hugging Face Transformers — Gradient Accumulation](https://huggingface.co/docs/transformers/grad_accumulation)
3. [NVIDIA Megatron Core — Training Examples](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/training-examples.html)
4. [Hugging Face TRL — SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)
5. [Hugging Face — GPU Memory Usage](https://huggingface.co/docs/transformers/main/en/model_memory_anatomy)
6. [McCandlish et al. (2018). An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162)
7. [Critical Batch Size Revisited](https://arxiv.org/abs/2505.23971)
8. [Dao et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
