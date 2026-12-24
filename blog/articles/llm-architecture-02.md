---
layout: tech-note
blog_post: true
title: "LLM Architecture (2): Attention & Inference Efficiency"
description: "Query, Key, Value의 역할부터 RoPE, KV Cache, MHA와 GQA까지. Transformer의 Attention이 문맥을 처리하고 추론 비용을 줄이는 방식을 살펴본다."
category: architecture
category_label: LLM Architecture
tags: [Transformer, Attention, RoPE, KV Cache, GQA, Inference, Memory Bandwidth]
date: 2026-12-24
published_at: "2026-12-24T14:00:00+09:00"
status: Note
thumbnail: "/blog/images/architecture-02/architecture-02-cover.png"
thumbnail_alt: "Grouped-Query Attention에서 여러 Query head가 Key와 Value head를 공유하는 구조"
permalink: /blog/articles/llm-architecture-02/
---

[이전 글](/blog/articles/llm-architecture-01/)에서는 Residual Stream과 Normalization을 중심으로 깊은 Transformer를 안정적으로 학습하기 위한 구조의 변화를 살펴봤다.

이번 글에서는 Transformer Block의 나머지 핵심 연산 중 하나인 **Attention**을 살펴본다. Attention은 토큰 사이의 정보를 교환하기 위한 연산이지만, LLM에서는 이 연산을 얼마나 효율적으로 수행하느냐도 중요한 문제가 된다.

## 1. Self-Attention: 토큰 사이의 정보 교환

### 1.1. Query, Key, Value

문장을 이해하기 위해서는 각 단어가 독립적으로 무엇을 의미하는지뿐 아니라 다른 단어와 어떤 관계를 갖는지도 알아야 한다.

예를 들어 "The cat sat on the mat"에서 마지막 토큰의 표현을 계산할 때, 앞서 등장한 토큰들로부터 필요한 정보를 가져올 수 있어야 한다. 이것이 Self-Attention의 기본 아이디어다.

각 토큰의 hidden state를 세 종류의 벡터로 변환한다.

| 벡터 | 역할 |
| --- | --- |
| Query (Q) | 현재 토큰이 어떤 정보를 찾고 있는가? |
| Key (K) | 각 토큰이 어떤 정보와 관련되어 있는가? |
| Value (V) | 실제로 가져와서 사용할 정보는 무엇인가? |

입력 행렬 X에 학습 가능한 projection matrix를 적용해 Q, K, V를 계산한다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>Q</mi><mo>=</mo><mi>X</mi><msub><mi>W</mi><mi>Q</mi></msub><mo>,</mo><mspace width="1em"/><mi>K</mi><mo>=</mo><mi>X</mi><msub><mi>W</mi><mi>K</mi></msub><mo>,</mo><mspace width="1em"/><mi>V</mi><mo>=</mo><mi>X</mi><msub><mi>W</mi><mi>V</mi></msub></mrow></math></div>

Query와 Key의 내적을 이용해 현재 토큰이 어떤 토큰을 참고할지 결정하고, 그 결과를 이용해 Value의 가중합을 계산한다. Query, Key, Value 각각의 역할은 별도의 projection을 통해 학습되는 표현이라는 점에 유의하자.

### 1.2. Scaled Dot-Product Attention

Attention의 전체 연산은 다음과 같이 표현할 수 있다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="normal">Attention</mi><mo>(</mo><mi>Q</mi><mo>,</mo><mi>K</mi><mo>,</mo><mi>V</mi><mo>)</mo><mo>=</mo><mi mathvariant="normal">softmax</mi><mo>(</mo><mfrac><mrow><mi>Q</mi><msup><mi>K</mi><mo>⊤</mo></msup></mrow><msqrt><msub><mi>d</mi><mi>k</mi></msub></msqrt></mfrac><mo>+</mo><mi>M</mi><mo>)</mo><mi>V</mi></mrow></math></div>

먼저 Q와 K의 내적을 계산한 뒤 Key의 차원 dₖ의 제곱근으로 나눈다. 차원이 커지면서 내적 점수의 크기가 증가해 Softmax가 지나치게 뾰족해지는 것을 완화하기 위한 scaling이다.

M은 attention mask이며, decoder-only LLM의 causal self-attention에서는 미래 토큰에 대응하는 위치에 −∞를 더해 Softmax 이후 가중치가 0이 되도록 한다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-02/causal-attention.png' | relative_url }}" alt="네 개의 토큰에 대해 미래 위치가 차단된 causal attention 행렬. 마지막 토큰은 자신을 포함한 네 위치를 참고한다." width="1120" height="560" loading="lazy" decoding="async"><figcaption>Figure 1. Causal Attention. 각 행은 Query 위치, 각 열은 Key 위치를 나타낸다. 미래 위치는 차단되며 현재 위치는 포함된다.</figcaption></figure>

Softmax는 각 Query에 대해 어떤 Value를 얼마나 가져올지 결정한다. 예를 들어 scaling 및 mask 적용 이후의 점수가 [2, 1, 0]이면 가중치는 약 [0.665, 0.245, 0.090]이 된다.

결과적으로 Attention은 **토큰 사이에서 정보를 섞는 역할**을 한다. 이전 글에서 살펴본 FFN은 이렇게 얻어진 토큰별 표현을 다시 독립적으로 변환한다.

## 2. Positional Encoding → RoPE

Self-Attention의 내용 기반 내적만으로는 두 토큰이 어느 위치에 있고 얼마나 떨어져 있는지 직접 알기 어렵다. Causal Mask는 볼 수 있는 위치의 범위를 제한하지만, 위치 관계를 표현하는 별도의 정보가 여전히 유용하다.

초기 Transformer에서는 토큰 위치에 대응하는 Sinusoidal Positional Encoding을 입력 embedding에 더했다. 위치와 hidden dimension에 따라 서로 다른 주파수의 sine, cosine 값을 사용한다.

현대 LLM에서 널리 사용되는 RoPE(Rotary Position Embedding)는 이와 다른 방식으로 위치 정보를 반영한다.

### 2.1. Rotary Position Embedding

RoPE는 Query와 Key 벡터의 차원을 2개씩 묶고, 각 쌍을 토큰 위치에 따라 회전시킨다. 2차원 공간에서의 회전 행렬은 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>R</mi><mo>(</mo><mi>θ</mi><mo>)</mo><mo>=</mo><mo>[</mo><mtable><mtr><mtd><mi mathvariant="normal">cos</mi><mi>θ</mi></mtd><mtd><mo>−</mo><mi mathvariant="normal">sin</mi><mi>θ</mi></mtd></mtr><mtr><mtd><mi mathvariant="normal">sin</mi><mi>θ</mi></mtd><mtd><mi mathvariant="normal">cos</mi><mi>θ</mi></mtd></mtr></mtable><mo>]</mo></mrow></math></div>

위치 m의 Query와 위치 n의 Key를 각각 mθ, nθ만큼 회전하면 내적은 다음과 같이 정리된다. 설명을 위해 하나의 2차원 쌍만 나타냈다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msup><mrow><mo>(</mo><mi>R</mi><mo>(</mo><mi>m</mi><mi>θ</mi><mo>)</mo><mi>q</mi><mo>)</mo></mrow><mo>⊤</mo></msup><mi>R</mi><mo>(</mo><mi>n</mi><mi>θ</mi><mo>)</mo><mi>k</mi><mo>=</mo><msup><mi>q</mi><mo>⊤</mo></msup><mi>R</mi><mo>(</mo><mo>(</mo><mi>n</mi><mo>−</mo><mi>m</mi><mo>)</mo><mi>θ</mi><mo>)</mo><mi>k</mi></mrow></math></div>

각 벡터의 절대 위치를 이용해 회전했지만, 두 벡터 사이의 내적에는 **상대적인 위치 차이 n−m**이 반영된다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-02/rope.png' | relative_url }}" alt="2차원 예시에서 동일한 기준 벡터를 30도와 90도 회전하면 두 회전 벡터 사이의 각도 차이가 60도가 된다." width="1120" height="570" loading="lazy" decoding="async"><figcaption>Figure 2. RoPE의 회전 원리. 이해를 돕기 위해 동일한 기준 벡터에 θ = 30°, m = 1, n = 3을 적용한 단순화된 예시다.</figcaption></figure>

실제 RoPE는 여러 차원 쌍에 서로 다른 회전 주파수를 적용한다. 기본적인 구현에서는 Query와 Key를 회전시키고 Value는 회전시키지 않는다. 따라서 KV Cache에는 이미 해당 위치 정보가 반영된 Key를 저장할 수 있다.

## 3. Autoregressive Decoding & KV Cache

### 3.1. Prefill과 Decoding

LLM은 이전 토큰을 조건으로 다음 토큰을 하나씩 생성한다. 이를 Autoregressive Generation이라고 한다.

추론 과정을 크게 두 단계로 나눌 수 있다.

| 단계 | 역할 |
| --- | --- |
| Prefill | 입력 프롬프트 전체를 처리하고 각 레이어의 K, V를 저장한다. 마지막 위치의 logit으로 첫 출력 토큰을 선택한다. |
| Decoding | 새로 생성된 토큰을 처리하여 그 다음 토큰을 예측한다. |

프롬프트가 `[The, cat, sat]`이라면 Prefill 동안 이 토큰들의 hidden state와 K, V를 계산한다. 모델이 첫 출력 토큰 `on`을 선택한 뒤, 다음 decoding step에서는 `on`의 Q, K, V를 계산해 이전 토큰들의 정보와 함께 사용할 수 있다.

### 3.2. Why KV Cache?

Cache가 없다면 일반적인 방식에서는 매 생성 단계에 전체 prefix를 다시 처리할 수 있다. 하지만 causal Transformer에서는 새로운 토큰이 추가되어도 기존 토큰의 과거 hidden state와 K, V는 바뀌지 않는다.

따라서 이미 계산한 Key와 Value를 저장해 다음 단계에서 재사용할 수 있다. 이것이 **KV Cache**이다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-02/kv-cache.png' | relative_url }}" alt="Prefill에는 세 토큰의 K,V를 저장하고 Decoding에는 새 토큰의 K,V 한 쌍만 계산하여 추가한다. 새 Query는 저장된 모든 Key와 계산하고 Value를 가중합한다." width="1120" height="570" loading="lazy" decoding="async"><figcaption>Figure 3. KV Cache의 갱신 과정. Prefill에 계산한 K, V를 저장하고 Decoding에서는 새로운 토큰 하나의 K, V를 추가한다.</figcaption></figure>

중요한 점은 KV Cache를 사용해도 새로운 Query와 과거 Key 사이의 attention score 계산이 사라지지는 않는다는 것이다. Cache는 이전 토큰 전체를 반복해서 처리하는 중복 연산을 줄여준다.

Query는 해당 위치에서 출력 표현을 계산한 후 미래 토큰이 직접 참조할 필요가 없기 때문에 저장하지 않는다. 반면 Key와 Value는 이후 토큰들이 지속적으로 참고해야 하므로 저장한다.

### 3.3. Computation vs. Memory

KV Cache는 계산을 줄이는 대신 메모리를 지속적으로 사용한다. 일반적인 full attention에서 한 attention head의 score 계산만 비교하면 다음과 같다. Hidden dimension과 head 수 등은 고정했다고 가정한다.

| 과정 | Attention 계산량 |
| --- | --- |
| 길이 T의 Prefill | O(T²) |
| 길이 T의 KV Cache를 읽는 한 번의 Decoding | O(T) |

Prefill에서는 많은 토큰을 함께 처리할 수 있지만, Decoding은 새로운 토큰을 순차적으로 처리하며 모델 가중치와 KV Cache를 GPU 메모리에서 반복적으로 읽어야 한다. 실제 병목은 배치 크기, 모델과 context 길이, 하드웨어 및 구현에 따라 달라지지만, 특히 작은 배치의 Decoding은 memory bandwidth의 영향을 크게 받을 수 있다.

KV Cache의 메모리 사용량을 줄이는 것이 중요한 이유다.

## 4. MHA → MQA → GQA

### 4.1. Multi-Head Attention

Original Transformer는 여러 개의 Attention Head를 통해 서로 다른 표현 공간을 학습하도록 Multi-Head Attention(MHA)을 사용했다.

MHA에서는 각 Query Head가 별도의 Key Head와 Value Head를 가진다. 예를 들어 Query Head가 32개라면 KV Head 역시 32개이다.

문제는 KV Cache도 모든 KV Head에 대해 저장해야 한다는 점이다.

### 4.2. Multi-Query Attention과 Grouped-Query Attention

Multi-Query Attention(MQA)은 여러 Query Head가 하나의 Key와 Value Head를 공유한다.

Grouped-Query Attention(GQA)은 MHA와 MQA 사이의 구조이다. Query Head를 여러 그룹으로 나누고, 각 그룹이 하나의 KV Head를 공유한다.

<figure class="architecture-figure"><img src="{{ '/blog/images/architecture-02/gqa.png' | relative_url }}" alt="Query head 네 개를 기준으로 MHA는 KV head 네 개, GQA는 두 개, MQA는 한 개를 사용한다." width="1120" height="620" loading="lazy" decoding="async"><figcaption>Figure 4. MHA, GQA, MQA의 구조적 차이. 예시에서는 Query Head가 4개로 고정되고 KV Head 수만 달라진다.</figcaption></figure>

| 구조 | Query Head | KV Head | 특징 |
| --- | --- | --- | --- |
| MHA | 32 | 32 | Head마다 독립적인 K, V |
| GQA | 32 | 8 | Query Head 4개가 하나의 KV Head를 공유 |
| MQA | 32 | 1 | 모든 Query Head가 K, V를 공유 |

GQA는 여러 Query Head의 표현을 유지하면서 Key와 Value의 저장량 및 메모리 읽기를 줄이기 위한 설계다. MQA에 비해 더 많은 KV Head를 유지하므로 모델 품질과 추론 효율 사이의 절충점을 제공한다. 다만 실제 성능과 속도는 모델의 학습 및 추론 구현에 따라 다르다.

## 5. How Large Is the KV Cache?

일반적인 비압축 full-attention KV Cache는 토큰마다 각 레이어의 Key와 Value를 각각 저장한다. 따라서 고정된 head dimension을 가정할 때 총 KV Cache 용량은 다음과 같다.

<div class="architecture-equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi mathvariant="normal">Bytes</mi><mo>=</mo><mn>2</mn><mo>×</mo><mi>B</mi><mo>×</mo><mi>L</mi><mo>×</mo><mi>T</mi><mo>×</mo><msub><mi>H</mi><mi mathvariant="normal">KV</mi></msub><mo>×</mo><msub><mi>d</mi><mi mathvariant="normal">head</mi></msub><mo>×</mo><mi>s</mi></mrow></math></div>

- B: Batch Size
- L: Transformer 레이어 수
- T: 저장한 토큰 수
- H_KV: KV Head 수
- d_head: Head Dimension
- s: 하나의 값이 차지하는 바이트 수 (예: BF16은 2 bytes)
- 앞의 2: Key와 Value를 각각 저장하기 때문

32개 레이어, context length 4,096, head dimension 128, Query Head 32개, batch size 1, BF16 Cache를 가정해 보자.

| Attention 구조 | KV Head | KV Cache 용량 | MHA 대비 |
| --- | ---: | ---: | ---: |
| MHA | 32 | 2 GiB | 100% |
| GQA | 8 | 512 MiB | 25% |
| MQA | 1 | 64 MiB | 3.125% |

GQA에서는 Query Head 수를 유지하면서 KV Head 수를 32개에서 8개로 줄여, 이 예시의 KV Cache 용량을 1/4로 감소시킨다.

여기서 GiB와 MiB는 2의 거듭제곱을 기준으로 한 단위다. 1 GiB = 2³⁰ bytes, 1 MiB = 2²⁰ bytes이다. 이 계산은 KV Cache 자체의 이론적 크기만을 나타내며 모델 가중치, allocator overhead, 다른 activation 및 cache 관리 비용은 포함하지 않는다.

## 6. Summary

| 기술 | 해결하고자 하는 문제 |
| --- | --- |
| Scaled Dot-Product Attention | 토큰 간 정보 교환 |
| RoPE | 토큰의 위치와 상대적 위치 관계 반영 |
| KV Cache | Autoregressive Decoding의 중복 연산 감소 |
| MQA / GQA | KV Cache의 메모리 및 memory traffic 감소 |

현대 LLM의 Attention 구조는 단순히 새로운 기능을 추가하는 방향으로 발전한 것이 아니다. 필요한 정보를 교환하고, 위치 정보를 표현하면서도 실제 추론 비용을 관리하기 위한 다양한 설계가 결합된 결과이다.

다음 글에서는 Transformer Block의 FFN을 중심으로 SwiGLU, Mixture of Experts, Router와 Load Balancing을 살펴본다.

## References

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
- Su et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- Hugging Face Transformers. [How caching works](https://huggingface.co/docs/transformers/main/en/cache_explanation)
