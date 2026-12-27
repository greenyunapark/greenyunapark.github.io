---
layout: tech-note
blog_post: true
title: "LLM Architecture (3): FFN & Mixture of Experts"
description: "Dense FFN에서 SwiGLU, Mixture of Experts로 이어지는 구조적 변화와 Router, Load Balancing을 통해 모델 용량과 연산 효율성을 어떻게 제어하는지 살펴본다."
category: architecture
category_label: LLM Architecture
tags: [Transformer, FFN, SwiGLU, MoE, Router, Load Balancing, Expert Parallelism]
date: 2026-12-27
published_at: "2026-12-27T09:25:00+09:00"
status: Note
thumbnail: "/blog/images/architecture-03/architecture-03-cover.png"
thumbnail_alt: "Router가 네 개의 Expert 중 두 개를 선택하는 Sparse Mixture of Experts 구조"
permalink: /blog/articles/llm-architecture-03/
---

앞선 두 글에서는 Transformer의 학습을 안정화하는 [Residual Stream과 Normalization](/blog/articles/llm-architecture-01/), 그리고 토큰 간 정보 교환과 추론 효율성을 담당하는 [Attention](/blog/articles/llm-architecture-02/)을 살펴봤다.

이번 글에서는 Transformer Block의 또 다른 핵심 구성 요소인 Feed-Forward Network(FFN)를 살펴본다. 기존 Dense FFN에서 SwiGLU, 그리고 Mixture of Experts(MoE)로 이어지는 구조적 변화와 그 설계 배경을 이해하는 것이 목표다.

## 1. Attention과 FFN의 역할

Transformer Block은 크게 Attention과 FFN이라는 두 가지 연산으로 구성된다.

Attention은 서로 다른 토큰 간의 정보를 교환하는 반면, FFN은 각 토큰의 표현을 독립적으로 변환한다.

| 구성 요소 | 역할 |
| --- | --- |
| Attention | Token Mixing |
| FFN | Feature Transformation |

예를 들어 입력 문장이 100개의 토큰으로 구성되어 있다면, Attention은 각 토큰이 다른 토큰의 정보를 참조할 수 있도록 한다. 반면 Dense FFN은 Attention을 거쳐 형성된 각 토큰의 표현에 동일한 신경망을 독립적으로 적용한다.

FFN 자체는 토큰 간 정보를 교환하지 않지만, 이미 Attention을 통해 문맥 정보가 반영된 표현을 입력으로 받는다.

즉, Attention이 문맥 정보를 모으는 과정이라면, FFN은 그 정보를 바탕으로 표현을 비선형적으로 변환하는 과정이라고 볼 수 있다.

## 2. Dense Feed-Forward Network

2017년 Transformer에서 사용된 FFN은 두 개의 Linear Layer와 하나의 ReLU 활성화 함수로 구성된다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="normal">FFN</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi mathvariant="normal">ReLU</mi><mo>(</mo><mi>x</mi><msub><mi>W</mi><mn>1</mn></msub><mo>+</mo><msub><mi>b</mi><mn>1</mn></msub><mo>)</mo><msub><mi>W</mi><mn>2</mn></msub><mo>+</mo><msub><mi>b</mi><mn>2</mn></msub></mrow></math></div>

첫 번째 Linear Layer는 입력 벡터를 더 높은 차원으로 확장하고, 두 번째 Linear Layer는 이를 다시 원래 차원으로 축소한다.

예를 들어 모델의 hidden dimension이 4,096이고 FFN의 intermediate dimension이 16,384라면 다음과 같은 차원 변화가 발생한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mn>4,096</mn><mo>→</mo><mn>16,384</mn><mo>→</mo><mn>4,096</mn></mrow></math></div>

중간 차원을 확장하는 이유는 더 많은 특징을 조합하고 비선형적인 표현을 학습할 수 있는 공간을 확보하기 위해서다.

그러나 intermediate dimension이 커질수록 파라미터 수와 연산량도 증가한다. Bias를 제외하면 Dense FFN의 파라미터 수는 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>=</mo><mn>2</mn><mo>×</mo><msub><mi>d</mi><mi mathvariant="normal">model</mi></msub><mo>×</mo><msub><mi>d</mi><mi mathvariant="normal">ff</mi></msub></mrow></math></div>

위의 예시에서는 하나의 FFN에 약 1억 3,422만 개(134,217,728개)의 파라미터가 필요하다.

모든 토큰에 대해 동일한 FFN을 실행하기 때문에 모델의 용량을 늘리는 것이 곧 토큰당 연산량을 증가시키는 결과로 이어진다.

## 3. From ReLU to SwiGLU

최근 LLM에서는 기존 ReLU 기반 FFN 대신 SwiGLU를 사용하는 경우가 많다.

SwiGLU를 이해하기 위해서는 먼저 Swish와 Gated Linear Unit(GLU)을 살펴볼 필요가 있다.

### 3.1. Swish

Swish는 입력값과 Sigmoid 함수의 출력을 곱하는 활성화 함수다. 여기서는 β = 1인 Swish(SiLU)를 사용한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="normal">Swish</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi>x</mi><mo>·</mo><mi>σ</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow></math></div>

ReLU는 음수 입력을 모두 0으로 변환하지만, Swish는 일부 음수 영역에서도 연속적인 출력을 유지한다.

이러한 특성은 ReLU와 다른 비선형 변환을 제공한다.

### 3.2. Gated Linear Unit

GLU는 입력을 두 개의 경로로 변환한 후, 한 경로의 출력을 다른 경로의 게이트로 사용한다.

일반적인 FFN이 하나의 중간 표현에 활성화 함수를 적용하는 방식이라면, GLU 계열 구조는 두 표현 간의 원소별 곱셈을 통해 특징을 조절한다.

어떤 특징을 강화하거나 억제할 것인지 입력에 따라 학습할 수 있는 구조다.

### 3.3. SwiGLU

SwiGLU는 GLU 구조에 Swish 활성화 함수를 결합한 형태다. Bias를 생략하면 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="normal">FFN</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mo>(</mo><mi mathvariant="normal">Swish</mi><mo>(</mo><mi>x</mi><msub><mi>W</mi><mi mathvariant="normal">gate</mi></msub><mo>)</mo><mo>⊙</mo><mi>x</mi><msub><mi>W</mi><mi mathvariant="normal">up</mi></msub><mo>)</mo><msub><mi>W</mi><mi mathvariant="normal">down</mi></msub></mrow></math></div>

SwiGLU 기반 FFN은 세 개의 Projection으로 구성된다.

| Projection | 역할 |
| --- | --- |
| Gate Projection | 특징을 조절하는 게이트 생성 |
| Up Projection | 입력을 높은 차원의 표현으로 변환 |
| Down Projection | 결합된 표현을 원래 차원으로 축소 |

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-03/dense-swiglu.png' | relative_url }}" alt="Dense FFN은 Up Projection, ReLU, Down Projection 순서로 진행하며, SwiGLU는 Gate Projection과 Swish 경로 및 Up Projection 경로를 원소별로 곱한 뒤 Down Projection을 수행한다." width="1120" height="650" loading="lazy" decoding="async"><figcaption>Figure 1. Dense FFN과 SwiGLU FFN의 구조 비교. SwiGLU는 두 개의 중간 표현을 원소별로 곱한다.</figcaption></figure>

기존 FFN은 두 개의 가중치 행렬을 사용하지만, SwiGLU는 세 개의 가중치 행렬을 사용한다.

따라서 intermediate dimension을 동일하게 유지하면 파라미터 수가 1.5배 증가한다. 기존 FFN과 유사한 파라미터 예산을 유지하기 위해 intermediate dimension을 기존의 약 2/3 수준으로 조정할 수 있다.

SwiGLU는 LLaMA, Mistral, DeepSeek 등 여러 현대 LLM에서 사용되는 FFN 구조다.

## 4. Scaling Model Capacity

Dense FFN에서는 모델의 표현 용량을 확장하기 위해 hidden dimension이나 intermediate dimension을 증가시킬 수 있다.

그러나 이러한 방식은 파라미터 수뿐 아니라 모든 토큰을 처리하는 데 필요한 연산량도 증가시킨다.

여기서 다음과 같은 질문이 등장한다.

**모델이 더 많은 파라미터를 보유하면서도, 각 토큰을 처리할 때는 그중 일부만 사용할 수 없을까?**

이러한 접근이 Mixture of Experts의 핵심 아이디어다.

## 5. Mixture of Experts (MoE)

Mixture of Experts는 하나의 Dense FFN을 여러 개의 Expert Network로 대체하는 구조다.

각 Expert는 일반적으로 독립적인 FFN이며, Router는 입력 토큰에 대해 어떤 Expert를 사용할지 결정한다.

예를 들어 8개의 Expert가 존재하고 각 토큰이 2개의 Expert만 사용하도록 설계할 수 있다.

이 경우 모델은 8개의 Expert에 해당하는 파라미터를 보유하지만, 개별 토큰을 처리할 때는 선택된 2개의 Expert만 실행한다.

이를 **Sparse Activation**이라고 한다.

### 5.1. Total Parameters vs. Active Parameters

MoE 모델을 이해할 때는 전체 파라미터 수와 활성 파라미터 수를 구분해야 한다.

- Total Parameters: 모델이 보유한 전체 파라미터
- Active Parameters: 특정 토큰을 처리할 때 사용되는 파라미터

각 Expert의 파라미터 수가 1억 개이고 총 8개의 Expert가 존재한다고 가정하자.

Top-2 Routing을 사용하면 전체 Expert 파라미터는 8억 개이지만, 토큰당 활성 Expert 파라미터는 2억 개가 된다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-03/sparse-activation.png' | relative_url }}" alt="Expert 8개가 각각 1억 개의 파라미터를 가진 예시에서 E2와 E6만 활성화되어 전체 8억 개 중 토큰당 2억 개의 Expert 파라미터가 사용된다." width="1120" height="480" loading="lazy" decoding="async"><figcaption>Figure 2. Sparse Expert Activation. 동일한 크기의 Expert 8개 중 한 토큰은 2개만 활성화한다. 서로 다른 토큰은 다른 Expert 조합을 사용할 수 있다.</figcaption></figure>

단, 이는 Expert 부분만 고려한 계산이다. 실제 모델에서는 Attention, Router, Shared Expert 등의 파라미터도 고려해야 한다.

MoE의 핵심은 **전체 모델 용량과 토큰당 연산량을 어느 정도 분리할 수 있다**는 점이다.

## 6. Router

Router는 각 토큰을 어떤 Expert에 전달할지 결정하는 신경망이다.

일반적인 Router는 입력 토큰의 hidden state를 Linear Layer에 통과시켜 Expert별 점수를 계산한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>s</mi><mo>=</mo><mi>x</mi><msub><mi>W</mi><mi mathvariant="normal">router</mi></msub></mrow></math></div>

이 점수를 기반으로 Expert에 대한 선택 가중치를 계산하고, 상위 k개의 Expert를 선택한다.

이를 Top-k Routing이라고 한다.

최종 출력은 선택된 Expert의 출력을 가중합하여 계산한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>y</mi><mo>=</mo><munder><mo>∑</mo><mrow><mi>i</mi><mo>∈</mo><mi mathvariant="normal">TopK</mi><mo>(</mo><mi>s</mi><mo>)</mo></mrow></munder><msub><mi>g</mi><mi>i</mi></msub><mo>(</mo><mi>x</mi><mo>)</mo><msub><mi>E</mi><mi>i</mi></msub><mo>(</mo><mi>x</mi><mo>)</mo></mrow></math></div>

여기서 Eᵢ는 i번째 Expert이고, gᵢ(x)는 해당 Expert에 대한 Routing Weight다. 합산은 선택된 Expert에 대해서만 수행한다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-03/top-k-routing.png' | relative_url }}" alt="Router의 예시 점수 0.1, 0.5, 0.3, 0.1 중 상위 두 개 Expert E2와 E3가 선택되며, 선택된 Expert의 출력은 정규화된 가중치 0.625와 0.375로 결합된다." width="1120" height="610" loading="lazy" decoding="async"><figcaption>Figure 3. Router와 Top-2 Selection. 예시 점수에서 E2, E3가 선택된다. 선택된 점수를 다시 정규화하는 방식이라면 각각의 가중치는 0.625와 0.375가 된다.</figcaption></figure>

Router의 선택 방식은 모델마다 다르며, Softmax 또는 Sigmoid 기반 점수 계산 등을 사용할 수 있다. 선택된 점수의 재정규화 여부 역시 구현에 따라 다르다.

### 6.1. Expert는 특정 분야를 담당할까?

MoE의 Expert라는 이름 때문에 각각의 Expert가 수학, 코딩, 언어와 같은 특정 분야를 담당한다고 생각하기 쉽다.

하지만 일반적인 MoE에서는 이러한 역할을 사전에 지정하지 않는다.

Expert와 Router는 모델 학습 과정에서 함께 최적화된다. 학습 이후 특정 Expert가 특정 언어, 문법적 패턴 또는 토큰 유형에 더 자주 활성화되는 현상이 나타날 수 있지만, 반드시 명확한 의미적 전문성이 형성되는 것은 아니다.

## 7. Load Balancing

MoE 학습에서 발생하는 대표적인 문제 중 하나는 Expert 간 부하 불균형이다.

Router가 특정 Expert를 지나치게 자주 선택하면 일부 Expert에 토큰이 집중되고, 다른 Expert는 충분히 학습되지 않을 수 있다.

이는 두 가지 문제로 이어진다.

첫째, 모델이 보유한 전체 Expert 용량을 충분히 활용하지 못한다.

둘째, Expert가 여러 GPU에 분산되어 있다면 특정 GPU에 연산이 집중되어 전체 처리 속도가 저하될 수 있다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-03/load-balancing.png' | relative_url }}" alt="동일한 160건의 토큰 할당이 네 Expert에 각각 90, 36, 18, 16건 집중된 경우와 42, 38, 41, 39건으로 고르게 분포한 경우의 막대그래프 비교." width="1120" height="570" loading="lazy" decoding="async"><figcaption>Figure 4. Expert Load Balancing. 같은 160건의 토큰 할당을 기준으로 불균형한 분배와 상대적으로 균형 잡힌 분배를 비교한다. 수치는 설명을 위한 예시다.</figcaption></figure>

이를 해결하기 위해 다양한 Load Balancing 기법이 사용된다.

### 7.1. Auxiliary Load Balancing Loss

대표적인 방법은 Expert 간 토큰 분배가 균형을 이루도록 별도의 손실 함수를 추가하는 것이다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mi mathvariant="normal">total</mi></msub><mo>=</mo><msub><mi>L</mi><mi mathvariant="normal">language modeling</mi></msub><mo>+</mo><mi>α</mi><msub><mi>L</mi><mi mathvariant="normal">balance</mi></msub></mrow></math></div>

Language Modeling Loss는 모델의 예측 성능을 최적화하고, Load Balancing Loss는 Expert 사용이 특정 Expert에 지나치게 집중되는 것을 완화한다.

다만 Load Balancing Loss의 영향이 지나치게 크면 언어 모델링이라는 본래 학습 목표와 충돌할 수 있다.

### 7.2. Auxiliary-Loss-Free Load Balancing

DeepSeek-V3에서는 별도의 Load Balancing Loss에 대한 의존도를 줄이기 위해 Expert별 Routing Bias를 조정하는 방식을 사용한다.

사용량이 높은 Expert의 Bias는 감소시키고, 사용량이 낮은 Expert의 Bias는 증가시켜 토큰 분배를 조절한다. 이 Bias는 Expert 선택에 적용되며, 선택된 Expert의 출력에 곱할 가중치는 원래 affinity score를 이용한다.

이는 모델의 주요 학습 목적에 별도의 전역 부하 균형 손실을 크게 추가하지 않고도 부하 균형을 개선하기 위한 접근이다.

DeepSeek-V3는 이와 함께 시퀀스 단위의 균형을 위한 작은 보조 손실도 사용한다.

## 8. MoE의 실제 연산 효율성

MoE는 토큰당 실행되는 Expert의 수를 제한하기 때문에 동일한 전체 파라미터 규모의 Dense 모델보다 FFN 연산량을 줄일 수 있다.

그러나 연산량 감소가 항상 실제 추론 속도 향상으로 이어지는 것은 아니다.

### 8.1. Memory

모델이 보유한 Expert 파라미터는 여전히 저장해야 한다.

활성 파라미터 수가 적더라도 전체 모델의 가중치를 저장하기 위한 메모리 요구량은 클 수 있다.

### 8.2. Communication

Expert Parallelism을 사용하여 여러 GPU에 Expert를 분산하면, 토큰을 해당 Expert가 위치한 GPU로 전달해야 한다.

이 과정에서 All-to-All Communication이 발생할 수 있으며, GPU 간 통신 비용이 전체 실행 시간의 병목이 될 수 있다.

### 8.3. Load Imbalance

Expert별로 처리하는 토큰 수가 다르면 일부 GPU는 먼저 연산을 완료하고 다른 GPU의 작업이 끝나기를 기다려야 할 수 있다.

### 8.4. Batch Size

작은 배치에서는 각 Expert에 전달되는 토큰 수가 적어 GPU 연산 자원을 효율적으로 활용하기 어려울 수 있다.

결국 MoE의 효율성을 평가하기 위해서는 FLOPs뿐 아니라 Memory Bandwidth, GPU Utilization, Communication Overhead를 함께 고려해야 한다.

## 9. MoE in Modern LLMs

DeepSeek-V3는 MoE를 활용한 대표적인 모델이다.

전체 671B 파라미터를 보유하면서 토큰당 약 37B 파라미터를 활성화한다.

| DeepSeek-V3 | 구성 |
| --- | ---: |
| Total Parameters | 671B |
| Active Parameters per Token | 37B |
| Routed Experts per MoE Layer | 256 |
| Selected Routed Experts per Token | 8 |
| Shared Experts per MoE Layer | 1 |

MoE Layer는 256개의 Routed Expert와 1개의 Shared Expert를 사용하며, 각 토큰에 대해 8개의 Routed Expert가 선택된다. 모델의 처음 세 레이어는 Dense FFN을 사용한다.

Shared Expert는 모든 토큰이 공통적으로 사용하는 Expert이고, Routed Expert는 Router의 선택에 따라 활성화되는 Expert다.

이러한 구조는 공통적인 표현 학습과 입력에 따른 조건부 연산을 결합하려는 설계다.

다만 671B와 37B의 비율이 실제 추론 속도의 차이를 그대로 의미하는 것은 아니다. Attention 연산, 메모리 접근, GPU 간 통신 등도 전체 추론 비용에 영향을 미치기 때문이다.

## 10. Summary

Transformer의 FFN은 각 토큰의 표현을 독립적으로 비선형 변환하는 역할을 한다.

기존 Dense FFN에서 SwiGLU로의 변화는 특징을 변환하는 방식의 개선에 해당한다. 반면 Dense FFN에서 MoE로의 변화는 각 토큰에 대해 어떤 파라미터를 사용할지 결정하는 계산 구조의 변화에 해당한다.

MoE와 SwiGLU는 서로 대체하는 개념이 아니다. MoE의 개별 Expert 내부에 SwiGLU 기반 FFN을 사용할 수도 있다.

지금까지 세 편의 글을 통해 현대 LLM Architecture의 주요 설계 변화를 살펴봤다.

| 설계 | 핵심 목적 |
| --- | --- |
| Residual Stream & Normalization | Training Stability |
| Attention & KV Cache | Inference Efficiency |
| FFN & Mixture of Experts | Model Capacity |

현대 LLM의 구조적 발전은 단순히 모델의 크기를 증가시키는 과정이 아니다.

학습을 안정화하고, 제한된 하드웨어 자원을 효율적으로 활용하며, 더 큰 모델 용량을 확보하기 위한 설계 선택들이 결합된 결과라고 볼 수 있다.

## References

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Ramachandran et al. (2017). [Searching for Activation Functions](https://arxiv.org/abs/1710.05941)
- Shazeer (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- Shazeer et al. (2017). [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
- Fedus et al. (2022). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)
- DeepSeek-AI (2024). [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
