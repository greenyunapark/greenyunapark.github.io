---
layout: tech-note
blog_post: true
title: "LLM Architecture (1): Residual Stream & Normalization"
description: "Residual Connection의 등장 배경부터 LayerNorm, RMSNorm, Pre-Norm까지. 깊은 Transformer를 안정적으로 학습하기 위한 아키텍처의 변화를 살펴본다."
category: architecture
category_label: LLM Architecture
tags: [Transformer, Residual Stream, LayerNorm, RMSNorm, Pre-Norm, Deep Learning]
date: 2026-12-23
published_at: "2026-12-23T23:29:38+09:00"
status: Note
thumbnail: "/blog/images/architecture-01/architecture-01-cover.png"
thumbnail_alt: "Pre-Norm Transformer의 Residual Stream과 Attention, FFN 갱신 경로"
permalink: /blog/articles/llm-architecture-01/
---

## 1. From Transformer to Modern LLMs

2017년 *Attention Is All You Need*에서 Transformer가 처음 제안된 이후, 언어 모델의 규모와 성능은 크게 발전했다. 현대 LLM에서도 Transformer의 기본적인 골격은 유지되고 있지만, 각 구성 요소의 세부적인 설계는 초기 Transformer와 상당히 달라졌다.

| 구성 요소 | 2017 Transformer | 현대 LLM의 대표적 설계 |
| --- | --- | --- |
| Architecture | Encoder-Decoder | Decoder-only |
| Normalization | LayerNorm | RMSNorm |
| Norm Position | Post-Norm | Pre-Norm |
| Positional Encoding | Sinusoidal | RoPE |
| Attention | MHA | MHA, GQA, MQA |
| FFN | ReLU | SwiGLU, MoE 등 |

이러한 변화를 크게 세 가지 관점에서 이해할 수 있다.

- **Training Stability:** 더 깊은 모델을 안정적으로 학습하는 것
- **Inference Efficiency:** 추론 과정의 연산량과 메모리 사용량을 줄이는 것
- **Model Capacity:** 연산 비용의 증가를 제한하면서 모델의 표현 능력을 확장하는 것

이번 글에서는 첫 번째 주제인 학습 안정성을 중심으로 살펴본다.

## 2. Residual Connection

### 2.1. Degradation Problem

신경망이 깊어질수록 더 복잡한 함수를 표현할 수 있다고 기대한다. 그러나 ResNet 논문에서는 기존 신경망에 레이어를 추가했을 때 오히려 training error가 증가하는 현상을 관찰했다. 이를 **Degradation Problem**이라고 한다.

중요한 것은 test error뿐 아니라 training error도 증가했다는 점이다. 단순한 과적합이 아니라 최적화 과정 자체의 어려움이다.

20개의 레이어로 구성된 모델과 30개의 레이어로 구성된 모델을 생각해 보자. 추가된 10개의 레이어가 입력을 그대로 출력하는 Identity Mapping을 수행한다면, 30-layer 모델도 적어도 20-layer 모델과 동일한 함수를 표현할 수 있다. 하지만 실제 학습에서는 이와 같은 해를 찾는 것조차 어려울 수 있다.

### 2.2. Learning the Residual

ResNet에서는 원하는 함수 H(x)를 직접 학습하는 대신, 입력과 원하는 출력 사이의 차이를 학습하도록 구조를 변경했다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mi>H</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi>x</mi><mo>+</mo><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo></math></div>

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><mi>H</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>−</mo><mi>x</mi></math></div>

F(x)는 전체 함수가 아니라 기존 입력에 추가해야 하는 변화량, 즉 Residual이다. 추가적인 변환이 필요하지 않다면 F(x)를 0에 가깝게 만드는 것만으로 Identity Mapping을 구현할 수 있다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-01/residual-connection.png' | relative_url }}" alt="일반 레이어는 H(x)를 직접 계산하고, Residual Layer는 F(x)와 입력 x를 합산한다." width="1120" height="500" loading="lazy" decoding="async"><figcaption>Figure 1. 일반 레이어와 Residual Connection. 입력을 그대로 전달하는 Identity Path가 추가된다.</figcaption></figure>

### 2.3. Gradient Flow

Residual Block의 출력을 y = x + F(x)로 정의하자. 입력에 대한 출력의 Jacobian은 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mfrac><mrow><mo>∂</mo><mi>y</mi></mrow><mrow><mo>∂</mo><mi>x</mi></mrow></mfrac><mo>=</mo><mi>I</mi><mo>+</mo><mfrac><mrow><mo>∂</mo><mi>F</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mrow><mo>∂</mo><mi>x</mi></mrow></mfrac></math></div>

일반적인 레이어에서는 gradient가 해당 레이어의 연산을 통과해야 하지만, Residual Connection에서는 Identity Mapping을 통한 직접적인 경로가 추가된다. 이 경로는 깊은 신경망의 최적화에 도움을 준다. 다만 gradient vanishing이나 exploding 문제를 완전히 제거하는 것은 아니다.

## 3. Residual Stream

Transformer Block의 주요 연산은 Attention과 FFN(Feed-Forward Network)으로 구성된다. 두 연산의 역할은 서로 다르다.

| 연산 | 역할 |
| --- | --- |
| Attention | 토큰 간 정보를 교환한다. |
| FFN | 각 토큰의 표현을 독립적으로 변환한다. |

Attention과 FFN은 각각 계산한 결과를 Residual Connection을 통해 기존 hidden state에 더한다. 모델의 입력부터 마지막 레이어까지 이어지는 이 표현의 흐름을 **Residual Stream**이라고 한다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-01/residual-stream.png' | relative_url }}" alt="Pre-Norm block에서 Attention과 FFN은 정규화된 residual stream을 읽고 각각 계산한 갱신값을 stream에 더한다." width="1120" height="485" loading="lazy" decoding="async"><figcaption>Figure 2. Pre-Norm Transformer Block의 Residual Stream. 각 sublayer는 현재 표현을 읽고 계산한 갱신값을 다시 더한다.</figcaption></figure>

각 연산은 기존 표현을 완전히 교체하는 것이 아니라, 현재 Residual Stream을 읽고 필요한 변화를 계산한 뒤 다시 더한다. Pre-Norm 구조에서는 각 블록의 갱신값이 누적되는 과정을 다음과 같이 단순화할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><msub><mi>x</mi><mi>L</mi></msub><mo>=</mo><msub><mi>x</mi><mi>0</mi></msub><mo>+</mo><munderover><mo>∑</mo><mrow><mi>l</mi><mo>=</mo><mn>0</mn></mrow><mrow><mi>L</mi><mo>−</mo><mn>1</mn></mrow></munderover><mo>Δ</mo><msub><mi>x</mi><mi>l</mi></msub></math></div>

레이어가 깊어질수록 여러 연산의 결과가 누적되기 때문에 hidden state의 크기와 통계적 특성이 달라질 수 있다. 이를 관리하기 위해 Normalization을 사용한다.

## 4. Why Normalization?

신경망 내부에서 activation의 크기는 이후 연산에 영향을 미친다. Softmax를 예로 들어보자.

| 입력 | Softmax 출력 (근삿값) |
| --- | --- |
| [1, 2, 3] | [0.0900, 0.2447, 0.6652] |
| [10, 20, 30] | [0.0000, 0.0000454, 0.9999546] |

두 입력은 값의 상대적인 순서가 동일하지만, 입력의 크기가 증가하면서 Softmax 분포는 훨씬 뾰족해진다.

Attention에서도 Query와 Key의 크기가 변하면 attention score의 크기가 달라질 수 있으며, 이는 Attention Weight에 영향을 준다. 따라서 각 레이어가 입력으로 받는 표현의 크기를 안정적으로 관리하는 것이 중요하다.

## 5. LayerNorm → RMSNorm

### 5.1. Layer Normalization

Layer Normalization은 각 토큰의 hidden dimension을 기준으로 평균과 분산을 계산한다. hidden state의 형태가 B × T × d라고 가정하자.

- B: Batch Size
- T: Sequence Length
- d: Hidden Dimension

LayerNorm은 서로 다른 토큰이나 배치의 데이터를 섞어서 평균을 계산하는 것이 아니다. 각 토큰에 대해 마지막 차원 d를 기준으로 독립적으로 정규화한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><msub><mrow><mi mathvariant="normal">LayerNorm</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mi>i</mi></msub><mo>=</mo><msub><mi>γ</mi><mi>i</mi></msub><mfrac><mrow><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi></mrow><mrow><msqrt><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>+</mo><mi>ε</mi></msqrt></mrow></mfrac><mo>+</mo><msub><mi>β</mi><mi>i</mi></msub></math></div>

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mi>μ</mi><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><msub><mi>x</mi><mi>i</mi></msub><mo>,</mo><mrow><msup><mrow><mi>σ</mi></mrow><mn>2</mn></msup><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><msup><mrow><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi><mo>)</mo></mrow><mn>2</mn></msup></mrow></math></div>

여기서 γ와 β는 학습 가능한 파라미터이고, ε은 분모가 0에 가까워지는 것을 방지하기 위한 작은 값이다.

LayerNorm은 크게 두 가지 연산을 수행한다.

- **Re-centering:** 평균을 빼서 값의 중심을 이동시킨다.
- **Re-scaling:** 표준편차를 이용해 값의 크기를 조절한다.

### 5.2. Root Mean Square Normalization

2019년 제안된 RMSNorm은 LayerNorm의 두 가지 연산 중 Re-centering이 반드시 필요한지에 대한 문제의식에서 출발했다.

RMSNorm에서는 평균을 빼지 않고, Root Mean Square를 이용해 값의 크기를 조절한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mi mathvariant="normal">RMS</mi><mo>(</mo><mi>x</mi><mo>)</mo><mo>=</mo><msqrt><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><msup><mrow><msub><mi>x</mi><mi>i</mi></msub></mrow><mn>2</mn></msup></msqrt></math></div>

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><msub><mrow><mi mathvariant="normal">RMSNorm</mi><mo>(</mo><mi>x</mi><mo>)</mo></mrow><mi>i</mi></msub><mo>=</mo><msub><mi>γ</mi><mi>i</mi></msub><mfrac><mrow><msub><mi>x</mi><mi>i</mi></msub></mrow><mrow><msqrt><mfrac><mrow><mn>1</mn></mrow><mrow><mi>d</mi></mrow></mfrac><munderover><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mrow><mi>d</mi></mrow></munderover><msup><mrow><msub><mi>x</mi><mi>j</mi></msub></mrow><mn>2</mn></msup><mo>+</mo><mi>ε</mi></msqrt></mrow></mfrac></math></div>

평균을 제거하고 분산을 계산하는 과정 대신 제곱 평균을 사용하기 때문에 계산 구조가 단순해진다.

### 5.3. Numerical Example

하나의 토큰이 4차원 hidden vector x = [1, 2, 3, 4]로 표현된다고 가정하자. Scale과 bias, ε을 생략하고 두 정규화 방법을 비교해 보자.

| | LayerNorm | RMSNorm |
| --- | --- | --- |
| 정규화 기준 | 표준편차 ≈ 1.118 | RMS ≈ 2.739 |
| 출력 | [-1.342, -0.447, 0.447, 1.342] | [0.365, 0.730, 1.095, 1.461] |
| 출력의 평균 | 0 | 약 0.913 |
| 평균 제거 | O | X |

LayerNorm은 평균을 기준으로 값을 중심화하지만, RMSNorm은 입력의 평균을 강제로 0으로 만들지 않는다. 즉, RMSNorm은 정규화 과정에서 크기 조절에 집중한다.

LLaMA를 비롯한 여러 현대 LLM에서 RMSNorm을 채택하고 있다.

## 6. Post-Norm → Pre-Norm

Normalization의 종류뿐 아니라 Normalization을 어느 위치에 배치하는지도 중요한 설계 요소이다.

### 6.1. Post-Norm

2017년 Transformer에서는 Post-Norm 구조를 사용했다. Attention 또는 FFN의 결과를 기존 입력에 더한 뒤 Normalization을 수행한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><msub><mi>x</mi><mi>l+1</mi></msub><mo>=</mo><mi mathvariant="normal">Norm</mi><mo>(</mo><msub><mi>x</mi><mi>l</mi></msub><mo>+</mo><mi>F</mi><mo>(</mo><msub><mi>x</mi><mi>l</mi></msub><mo>)</mo><mo>)</mo></math></div>

### 6.2. Pre-Norm

Pre-Norm에서는 Attention이나 FFN에 입력을 전달하기 전에 Normalization을 수행한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><msub><mi>x</mi><mi>l+1</mi></msub><mo>=</mo><msub><mi>x</mi><mi>l</mi></msub><mo>+</mo><mi>F</mi><mo>(</mo><mi mathvariant="normal">Norm</mi><mo>(</mo><msub><mi>x</mi><mi>l</mi></msub><mo>)</mo><mo>)</mo></math></div>

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-01/pre-post-norm.png' | relative_url }}" alt="Post-Norm은 residual sum 이후에 정규화하고 Pre-Norm은 sublayer 계산 전에 정규화하여 identity path를 유지한다." width="1120" height="600" loading="lazy" decoding="async"><figcaption>Figure 3. Post-Norm과 Pre-Norm의 비교. Pre-Norm에서는 Identity Path가 정규화 연산을 거치지 않는다.</figcaption></figure>

### 6.3. Why Pre-Norm?

두 구조의 중요한 차이는 gradient가 전달되는 방식에 있다. Post-Norm에서는 Residual Connection을 통해 더해진 결과가 다시 Normalization을 통과한다. 반면 Pre-Norm에서는 Normalization이 연산을 수행하는 분기 내부에 존재하므로 Residual Stream을 따라 직접적인 Identity Path가 유지된다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mfrac><mrow><mo>∂</mo><msub><mi>x</mi><mi>l+1</mi></msub></mrow><mrow><mo>∂</mo><msub><mi>x</mi><mi>l</mi></msub></mrow></mfrac><mo>=</mo><mi>I</mi><mo>+</mo><msub><mi>J</mi><mi>F</mi></msub><msub><mi>J</mi><mi>Norm</mi></msub></math></div>

2020년 발표된 *On Layer Normalization in the Transformer Architecture*는 초기화 시점에서 Post-Norm과 Pre-Norm의 gradient 특성이 다르다는 점을 이론적·실험적으로 분석했다. Pre-Norm은 깊은 Transformer의 학습 안정성을 확보하는 데 유리한 특성을 가진다. 다만 모든 조건에서 Post-Norm보다 높은 최종 성능을 보장하는 것은 아니다.

## 7. Summary

| 기술 | 해결하고자 하는 문제 |
| --- | --- |
| Residual Connection | 깊은 신경망의 최적화 어려움 |
| LayerNorm | Activation 분포와 크기의 변화 |
| RMSNorm | 더 단순하고 효율적인 정규화 |
| Pre-Norm | 깊은 Transformer의 gradient 전달과 학습 안정성 |

현대 Transformer는 Attention과 FFN을 반복하는 기본 구조를 유지하면서, 더 깊고 큰 모델을 안정적으로 학습하기 위해 Residual Connection과 Normalization의 설계를 발전시켜 왔다.

다음 글에서는 Attention의 기본 구조부터 RoPE, KV Cache, MQA, GQA까지 살펴보며 현대 LLM이 추론 효율을 어떻게 개선하는지 알아본다.

## References

- He et al. (2015). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Ba et al. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450)
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Zhang & Sennrich (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- Xiong et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- Touvron et al. (2023). [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
