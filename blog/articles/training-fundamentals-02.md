---
layout: tech-note
blog_post: true
training_visuals: true
title: "LLM Training Fundamentals (2): Sequence Length & GPU Memory"
description: "GPU 메모리와 대역폭, 학습 메모리 구성, attention의 계산 복잡도, max sequence length 및 micro batch size 설정."
category: training-fundamentals
category_label: Training Fundamentals
tags: [LLM, training, GPU, memory, sequence-length, attention, BF16, bandwidth]
date: 2026-12-09
published_at: "2026-12-09T23:33:47+09:00"
status: Note
permalink: /blog/articles/training-fundamentals-02/
---

[이전 글 — Batch Size, Step, Epoch, Token Budget](/blog/articles/training-fundamentals-01/)에서는 Micro Batch Size와 Global Batch Size의 차이, 그리고 LLM 학습량을 정의하는 기본 단위를 살펴보았다.

Micro Batch Size는 GPU 메모리 제약에 영향을 받는다. 그렇다면 LLM 학습에서 GPU 메모리를 차지하는 요소는 무엇이며, Sequence Length는 왜 중요한 것일까?

이번 글에서는 다음 질문을 중심으로 살펴본다.

- GPU Memory와 Memory Bandwidth는 무엇인가?
- Memory-bound와 Compute-bound의 차이는 무엇인가?
- 모델을 GPU에 로드할 수 있다면 학습도 가능할까?
- Sequence Length가 증가하면 메모리와 연산량은 얼마나 증가할까?
- Max Sequence Length와 Micro Batch Size는 어떻게 결정해야 할까?

## 1. GPU Memory란?

GPU에는 실제 연산을 수행하는 연산 장치와 연산에 필요한 데이터를 저장하는 메모리가 존재한다.

GPU Memory는 SSD와 같이 데이터를 장기간 보관하는 저장 공간이라기보다는, GPU가 연산을 수행하는 동안 필요한 데이터를 저장하는 작업 공간에 가깝다.

| 구성 요소 | 역할 | 비유 |
|---|---|---|
| SSD | 데이터의 장기 저장 | 창고 |
| CPU RAM | CPU가 사용하는 작업 공간 | 작업대 |
| GPU VRAM | GPU가 사용하는 작업 공간 | GPU 전용 작업대 |
| Compute Unit | 실제 수학적 연산 수행 | 작업자 |

LLM을 학습할 때는 모델 가중치, 입력 데이터, 중간 계산 결과 및 gradient 등이 GPU 메모리에 저장된다. GPU의 연산 장치는 필요한 데이터를 읽어 연산하고, 그 결과를 다시 메모리에 저장한다.

실제 GPU는 여러 단계의 메모리 계층을 가진다. [1]

| Memory | 특징 |
|---|---|
| Registers | 연산 장치에 매우 가까운 작은 저장 공간 |
| Shared Memory / Cache | 데이터의 빠른 접근 및 재사용 |
| Global Memory (HBM, GDDR 등) | 상대적으로 큰 용량을 제공하는 GPU 메모리 |

연산 장치에 가까운 메모리는 일반적으로 접근 속도가 빠르지만 용량이 작다. HBM과 같은 GPU 메모리는 상대적으로 큰 용량을 제공하지만, 연산 장치 내부의 메모리보다는 접근 비용이 크다.

따라서 효율적인 GPU 연산을 위해서는 메모리 용량뿐만 아니라 데이터의 이동 및 재사용 방식도 고려해야 한다.

## 2. Memory Capacity, Bandwidth, Latency

| 개념 | 의미 | 단위 |
|---|---|---|
| Memory Capacity | 저장할 수 있는 데이터의 최대 용량 | GB, GiB |
| Memory Bandwidth | 단위 시간당 이동시킬 수 있는 데이터의 양 | GB/s, TB/s |
| Memory Latency | 메모리 접근 요청 후 응답까지의 지연 | ns 등 |

### 2.1. Memory Capacity

GPU가 저장할 수 있는 데이터의 최대 용량을 의미한다. 학습에 필요한 데이터와 텐서를 GPU 메모리에 할당하지 못하면 Out of Memory(OOM)가 발생할 수 있다.

### 2.2. Memory Bandwidth

Memory Bandwidth(메모리 대역폭)는 단위 시간당 메모리에서 읽거나 쓸 수 있는 데이터의 양이다.

수도관에 비유하면 Memory Capacity는 물탱크의 크기이고, Memory Bandwidth는 초당 수도관을 통과할 수 있는 물의 양이다.

예를 들어 Memory Capacity가 80 GB이고 Memory Bandwidth가 3 TB/s인 GPU를 가정하자. 이 GPU는 최대 80GB의 데이터를 저장할 수 있으며 이론적으로 초당 3,000GB의 데이터를 메모리에서 이동시킬 수 있다.

메모리 용량보다 큰 데이터가 초당 이동할 수 있는 이유는 메모리에 저장된 데이터를 반복해서 읽고 쓸 수 있기 때문이다.

100GB의 누적 데이터를 이동시키는 작업에서 Memory Bandwidth가 2TB/s라면 이상적인 최소 전송 시간은 다음과 같다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>t</mi><mo>=</mo><mfrac><mtext>Data size</mtext><mtext>Bandwidth</mtext></mfrac><mo>=</mo><mfrac><mtext>100 GB</mtext><mtext>2000 GB/s</mtext></mfrac><mo>=</mo><mtext>50 ms</mtext></mrow></math></div>

실제 전송 시간은 접근 패턴, cache 활용률, 메모리 경합 및 하드웨어 특성에 따라 달라진다.

### 2.3. Memory Latency

Memory Latency는 메모리에 접근을 요청하고 응답을 받기까지 걸리는 시간을 의미한다.

Bandwidth가 일정 시간 동안 얼마나 많은 데이터를 이동시킬 수 있는지를 나타낸다면, Latency는 개별 접근 요청에 대한 응답 속도를 나타낸다. 따라서 Bandwidth가 높다고 해서 개별 메모리 접근의 Latency도 반드시 낮은 것은 아니다.

## 3. Memory-bound와 Compute-bound

GPU 연산의 수행 속도는 데이터를 얼마나 빠르게 공급할 수 있는지와 공급된 데이터를 얼마나 빠르게 계산할 수 있는지에 따라 달라진다.

### 3.1. Memory-bound

연산 장치의 계산 능력보다 메모리 접근 성능이 전체 처리 속도를 제한하는 상태이다. 연산 장치가 충분히 빠르더라도 필요한 데이터가 늦게 공급되면 전체 작업을 빠르게 수행할 수 없다.

예를 들어 메모리 전송에 100 ms, 연산에 20 ms가 필요한 상황에서는 계산 자체를 더욱 빠르게 수행하도록 최적화하더라도 전체 처리 시간의 개선 효과가 제한적일 수 있다. 데이터 이동량을 줄이거나 메모리 접근 방식을 개선하는 것이 더 효과적일 수 있다.

### 3.2. Compute-bound

메모리에서 데이터를 충분히 빠르게 공급할 수 있지만 연산 장치의 계산 성능이 전체 처리 속도를 제한하는 상태이다.

예를 들어 메모리 전송에 20 ms, 연산에 100 ms가 필요한 상황에서는 메모리 대역폭을 높이기보다는 연산량을 줄이거나 연산 장치의 활용률을 높이는 것이 더 효과적일 수 있다.

이 두 예시는 각 작업의 소요 시간을 단순화한 것이다. 실제 실행에서 전송과 연산의 중첩 정도에 따라 전체 시간은 달라진다.

### 3.3. OOM과 Memory-bound는 다른 문제이다

| 문제 | 주요 원인 | 해결 방향 |
|---|---|---|
| OOM | 메모리 용량 부족 등으로 할당 실패 | 메모리 사용량 감소 |
| Memory-bound | 메모리 접근 성능의 한계 | 데이터 이동 감소 및 재사용 증가 |
| Compute-bound | 연산 성능의 한계 | 연산량 감소 및 연산 효율 개선 |

OOM은 메모리 공간을 충분히 확보하지 못하여 작업을 실행하지 못하는 문제이다. 반면 Memory-bound는 작업을 실행할 수는 있지만 메모리 접근이 수행 속도의 병목이 되는 문제이다.

### 3.4. Arithmetic Intensity

어떤 연산이 Memory-bound인지 Compute-bound인지 분석할 때 사용하는 개념 중 하나가 Arithmetic Intensity이다. 이동하는 데이터의 양에 비해 얼마나 많은 연산을 수행하는지를 나타낸다. 단위는 FLOPs/Byte이다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>I</mi><mo>=</mo><mfrac><mtext>FLOPs</mtext><mtext>Bytes transferred</mtext></mfrac></mrow></math></div>

GPU의 최대 연산 성능과 메모리 대역폭을 이용하면 이상적인 연산 성능의 상한을 다음과 같이 표현할 수 있다. [1, 2]

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>P</mi><mo>≤</mo><mi>min</mi><mo>(</mo><msub><mi>P</mi><mtext>peak</mtext></msub><mo>,</mo><mi>BW</mi><mo>×</mo><mi>I</mi><mo>)</mo></mrow></math></div>

이러한 관계를 시각화한 모델이 Roofline Model이다. 실제 GPU에서는 메모리 계층, 접근 지연, 병렬성 등도 영향을 주므로 위 식은 이상적인 성능 상한을 나타낸다.

<div class="training-viz" data-viz="roofline" data-title="Roofline Model — Preview">성능 상한 = min(최대 연산 성능, 메모리 대역폭 × arithmetic intensity).</div>

Roofline Model의 구체적인 해석 방법은 이후 별도의 글에서 다룰 예정이다.

## 4. LLM과 GPU에서 사용하는 숫자 단위

### 4.1. K, M, B, T

영어 숫자 단위는 세 자리씩 증가한다.

| 단위 | 의미 | 값 | 한국어 |
|---|---|---:|---|
| K | Thousand | 10³ | 천 |
| M | Million | 10⁶ | 백만 |
| B | Billion | 10⁹ | 십억 |
| T | Trillion | 10¹² | 조 |

K → M → B → T 순서로 각각 1,000배씩 증가한다고 기억하면 된다.

| 표현 | 실제 수량 |
|---|---:|
| 1M Tokens | 100만 토큰 |
| 100M Tokens | 1억 토큰 |
| 7B Parameters | 70억 개의 파라미터 |
| 70B Parameters | 700억 개의 파라미터 |
| 1T Tokens | 1조 토큰 |

단, Context Length에서 사용하는 K는 관례적으로 1,024를 의미하는 경우도 있다. 예를 들어 128K context는 128 × 1,024 = 131,072 tokens를 의미할 수 있다. 정확한 길이는 모델의 설정을 확인해야 한다.

### 4.2. Bit와 Byte

Bit는 0 또는 1을 표현하는 정보의 기본 단위이며, 8 bits는 1 byte이다.

- 32 bits = 4 bytes
- 16 bits = 2 bytes
- 8 bits = 1 byte
- 4 bits = 0.5 bytes (여러 값을 비트 단위로 압축해 저장하는 경우)

모델의 파라미터 수에 파라미터 하나를 저장하는 데 필요한 byte 수를 곱하면 가중치의 저장 크기를 계산할 수 있다.

여기서 모델 크기 7B의 B는 Billion을 의미하고, 메모리 단위 GB의 B는 Byte를 의미한다는 점에 주의해야 한다.

### 4.3. GB와 GiB

| 단위 | 기준 | Bytes |
|---|---:|---:|
| KB | 10³ | 1,000 |
| KiB | 2¹⁰ | 1,024 |
| MB | 10⁶ | 1,000,000 |
| MiB | 2²⁰ | 1,048,576 |
| GB | 10⁹ | 1,000,000,000 |
| GiB | 2³⁰ | 1,073,741,824 |
| TB | 10¹² | 1,000,000,000,000 |

예를 들어 14GB는 약 13.04GiB이다. 이 글에서는 모델 파라미터에 따른 메모리 크기는 GB로, 텐서 크기를 직접 계산하는 일부 예시에서는 GiB로 표시한다.

## 5. 모델을 GPU에 올릴 수 있으면 학습도 가능할까?

7B 모델은 약 70억 개의 파라미터를 가진 모델이다. 모델의 파라미터를 BF16으로 저장하면 파라미터 하나당 2 bytes가 필요하다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtext>Weight memory</mtext><mo>=</mo><mtext>7B</mtext><mo>×</mo><mtext>2 bytes</mtext><mo>=</mo><mtext>14 GB</mtext></mrow></math></div>

그렇다면 GPU 메모리가 24GB라면 7B 모델을 학습시킬 수 있을까? 반드시 그렇지는 않다.

14GB는 모델 가중치 자체를 저장하는 데 필요한 메모리일 뿐이다. 학습 과정에서는 모델 가중치 외에도 Gradients, Optimizer States, Activations 등을 저장해야 한다.

따라서 모델을 GPU에 로드할 수 있다는 것이 해당 GPU에서 Full Fine-tuning을 수행할 수 있다는 의미는 아니다.

<div class="training-viz" data-viz="weights" data-title="Model Weight Memory Calculator">7B × 2 bytes = 14GB (가중치만).</div>

## 6. LLM 학습에서 GPU 메모리를 차지하는 요소

Total Memory ≈ Parameters + Gradients + Optimizer States + Activations + Temporary Buffers + Other Overhead

| 구성 요소 | 의미 | Sequence Length의 영향 |
|---|---|---|
| Parameters | 모델의 가중치 | 직접적인 영향 없음 |
| Gradients | 파라미터별 gradient | 직접적인 영향 없음 |
| Optimizer States | Optimizer가 유지하는 내부 상태 | 직접적인 영향 없음 |
| Activations | Forward 과정의 중간 계산 결과 | 크게 영향받음 |
| Temporary Buffers | 연산에 필요한 임시 텐서 | 구현에 따라 달라짐 |

모델 크기와 optimizer, 파라미터의 저장 정밀도 등이 결정되면 Parameters, Gradients, Optimizer States에 필요한 메모리를 대략적으로 계산할 수 있다. 반면 Activation Memory는 Micro Batch Size, Sequence Length, 모델 구조 및 학습 구현 방식에 따라 달라진다. [3, 4]

### 6.1. Model Parameters와 Data Type

| Data Type | Bits | Bytes |
|---|---:|---:|
| FP32 | 32 | 4 |
| FP16 | 16 | 2 |
| BF16 | 16 | 2 |
| INT8 | 8 | 1 |
| INT4 | 4 | 0.5 |

예를 들어 7B 모델의 가중치만 저장하는 경우 FP32에서는 약 28GB, BF16에서는 약 14GB가 필요하다.

INT8 및 INT4의 수치는 순수하게 가중치를 표현하는 데 필요한 저장량이다. 실제 양자화 모델에는 scale 등의 추가 메타데이터가 필요할 수 있다.

### 6.2. BF16과 FP16의 차이

FP32, FP16, BF16은 모두 실수를 표현하기 위한 부동소수점 형식이다. 부동소수점은 크게 부호(Sign), 지수(Exponent), 가수부(Fraction)로 구성된다.

| Format | Sign | Exponent | Fraction | Total |
|---|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | 32 bits |
| FP16 | 1 | 5 | 10 | 16 bits |
| BF16 | 1 | 8 | 7 | 16 bits |

BF16과 FP16은 모두 16 bits를 사용하므로 동일한 저장 공간을 필요로 한다. 하지만 BF16은 FP32와 동일한 수의 exponent bit를 가지고 있어 FP16보다 넓은 표현 범위를 제공한다. 대신 fraction bit가 적으므로 유효숫자의 정밀도는 낮다. [5]

<div class="training-viz" data-viz="formats" data-title="Floating Point Formats">FP32: 1/8/23, FP16: 1/5/10, BF16: 1/8/7 bits.</div>

BF16을 사용하는 것 자체는 일반적으로 LLM에서 말하는 INT8이나 INT4 양자화와 구분한다.

| 개념 | 의미 |
|---|---|
| Reduced Precision | 더 적은 bit를 사용하는 표현 형식 적용 |
| Mixed Precision | 연산에 따라 서로 다른 정밀도 사용 |
| Quantization | 값을 제한된 표현 집합으로 매핑 |

부동소수점의 숫자 표현 방식, BF16과 FP16의 학습 안정성, Mixed Precision 및 Quantization은 이후 별도의 글에서 다룰 예정이다.

### 6.3. Gradients

Backward Pass를 수행하면 loss에 대한 각 학습 가능한 파라미터의 gradient를 계산한다. Gradient는 optimizer가 모델의 파라미터를 업데이트할 때 사용한다.

모든 파라미터를 학습시키고 gradient를 FP32로 저장한다고 가정하면, 7B 모델의 gradient를 저장하는 데 약 28GB가 필요하다. 실제 gradient의 데이터 타입과 저장 방식은 학습 프레임워크 및 분산학습 설정에 따라 달라질 수 있다.

### 6.4. Optimizer States

Adam과 AdamW는 현재 gradient만을 사용하여 파라미터를 업데이트하지 않는다. 각 파라미터에 대해 다음 두 가지 상태를 유지한다.

- First Moment: Gradient의 지수이동평균
- Second Moment: Gradient 제곱값의 지수이동평균

두 상태를 모두 FP32로 저장한다고 가정하면 파라미터 하나당 8 bytes가 추가로 필요하다.

Optimizer State Memory = 7B × 8 bytes = 56 GB

즉, optimizer states만으로도 모델 가중치보다 더 많은 메모리를 사용할 수 있다. Adam과 AdamW의 업데이트 원리는 이후 Optimizer & Training Stability 글에서 자세히 다룰 예정이다.

### 6.5. 전체 Model State Memory 계산

Hugging Face에서 설명하는 mixed precision AdamW 학습의 한 가지 메모리 구성을 가정하자. [3]

| 구성 요소 | Bytes / Parameter | 7B Model |
|---|---:|---:|
| BF16/FP16 Weights | 2 | 14 GB |
| FP32 Master Weights | 4 | 28 GB |
| FP32 Gradients | 4 | 28 GB |
| FP32 Adam States | 8 | 56 GB |
| Total | 18 | 126 GB |

이 구성에서는 activation과 임시 메모리를 제외하더라도 약 126GB가 필요하다.

다만 18 bytes per parameter는 모든 LLM 학습에 동일하게 적용되는 공식이 아니다. Master weights를 별도로 유지하지 않는 구현, BF16 gradients, 양자화 optimizer, ZeRO 및 FSDP 등을 사용하는 경우 메모리 사용량은 달라진다.

위 계산은 분산되지 않은 특정 mixed precision full-training 구성의 예시이다.

<div class="training-viz" data-viz="states" data-title="Model State Memory Calculator">7B 모델의 예시 model state memory: 126 GB (activation 제외).</div>

## 7. Activation Memory란?

LLM은 여러 개의 Transformer Layer로 구성되어 있다. Forward Pass에서는 입력 데이터가 각 Layer를 통과하면서 중간 계산 결과를 생성한다. 이러한 중간 계산 결과를 activation이라고 한다.

Backward Pass에서는 각 파라미터에 대한 gradient를 계산하기 위해 forward 과정에서 생성된 일부 activation이 다시 필요하다.

예를 들어 y = Wx라는 단순한 연산에서 가중치 W에 대한 gradient를 계산하기 위해서는 입력 x가 필요하다. 이와 같은 이유로 학습 과정에서는 역전파에 필요한 중간 결과를 저장해야 한다.

일반적인 Transformer의 많은 activation tensor는 [Micro Batch Size, Sequence Length, Hidden Dimension] 차원을 가진다.

따라서 여러 Layer에 걸쳐 저장되는 일반적인 hidden activation의 크기는 대략 다음 항에 비례한다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>M</mi><mo>∝</mo><mi>B</mi><mo>×</mo><mi>L</mi><mo>×</mo><mi>H</mi><mo>×</mo><mi>N</mi></mrow></math></div>

- B: Micro Batch Size
- L: Sequence Length
- H: Hidden Dimension
- N: Number of Layers

다만 실제 Activation Memory를 이 식 하나로 정확히 계산할 수는 없다. Attention, FFN, Normalization, Logits 및 Activation Checkpointing 방식에 따라 저장되는 텐서의 종류와 크기가 달라지기 때문이다.

## 8. Sequence Length는 왜 특히 중요한가?

Sequence Length가 증가하면 일반적인 activation의 크기뿐만 아니라 Self-Attention의 연산량도 증가한다.

### 8.1. Self-Attention Matrix

Self-Attention에서는 각 토큰의 Query와 다른 토큰의 Key 사이의 관계를 계산한다.

Q: [L, d_k], K: [L, d_k]라고 가정하면 attention score인 QKᵀ의 크기는 [L, L]이 된다.

즉, Sequence Length가 L인 경우 dense Attention Score Matrix에는 L²개의 원소가 존재한다. Batch와 Attention Head 차원까지 고려하면 전통적인 attention 구현에서 score tensor의 크기는 [B, Number of Attention Heads, L, L]이다.

따라서 Full Self-Attention의 attention 연산량은 다른 조건이 동일할 때 Sequence Length에 대해 O(L²)의 복잡도를 가진다.

### 8.2. Sequence Length가 증가할 때 연산량의 변화

| Sequence Length | 상대적 일반 Hidden Activation 크기 | 상대적 Full Attention 연산량 |
|---:|---:|---:|
| 2,048 | 1× | 1× |
| 4,096 | 2× | 4× |
| 8,192 | 4× | 16× |
| 16,384 | 8× | 64× |
| 32,768 | 16× | 256× |
| 131,072 | 64× | 4,096× |

위 표는 Micro Batch Size, Hidden Dimension, Attention Head 수 등이 동일하다는 가정하에 계산한 상대적 크기이다.

Sequence Length가 증가한다고 Transformer 전체 연산량이 반드시 동일한 비율로 증가하는 것은 아니다. Attention 이외의 FFN 및 projection 연산에는 sequence length에 선형적으로 증가하는 부분도 존재하기 때문이다.

### 8.3. Attention Matrix의 메모리 계산

Micro Batch Size = 1, Attention Heads = 32, BF16을 가정하자. Attention Score Matrix 전체를 메모리에 저장하는 전통적인 구현이라면 단일 Layer의 해당 텐서 크기는 다음과 같이 계산할 수 있다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>M</mi><mtext>score</mtext></msub><mo>=</mo><mi>B</mi><mo>×</mo><mtext>Heads</mtext><mo>×</mo><msup><mi>L</mi><mn>2</mn></msup><mo>×</mo><mtext>Bytes</mtext></mrow></math></div>

| Sequence Length | Dense Attention Score Tensor |
|---:|---:|
| 2,048 | 0.25 GiB |
| 4,096 | 1 GiB |
| 8,192 | 4 GiB |
| 16,384 | 16 GiB |
| 32,768 | 64 GiB |

이는 단일 Layer의 dense attention score tensor 하나만 계산한 값이다. 실제 학습 메모리 전체를 의미하지 않으며, FlashAttention 등의 최적화된 구현은 이러한 전체 텐서를 GPU 메모리에 저장하지 않을 수 있다.

<div class="training-viz" data-viz="attention" data-title="Sequence Length &amp; Attention Matrix">4,096 tokens: hidden activation 2×, attention 연산량 4× (2,048 기준).</div>

## 9. FlashAttention은 무엇을 해결하는가?

기존 Attention 구현에서는 큰 attention matrix를 생성하고, 여러 연산 과정에서 GPU 메모리에 데이터를 읽고 쓰는 작업이 발생할 수 있다.

FlashAttention은 attention 연산을 작은 블록으로 나누어 처리하고, GPU 내부의 빠른 메모리를 활용하여 전체 attention matrix를 HBM에 저장하는 것을 피한다. 이를 통해 중간 텐서 저장량과 메모리 접근 비용을 줄일 수 있다. [6]

| 구분 | Conventional Attention | FlashAttention |
|---|---|---|
| Attention Matrix | 전체 텐서를 저장하는 구현 가능 | 전체 텐서의 HBM 저장 회피 |
| GPU Memory I/O | 상대적으로 많을 수 있음 | 감소 |
| Full Attention 연산 복잡도 | O(L²) | O(L²) |
| Attention 결과 | Exact Attention | Exact Attention, 수치 오차 제외 |

FlashAttention을 사용한다고 Full Attention의 계산복잡도가 O(L)으로 바뀌는 것은 아니다.

FlashAttention은 기존 Attention의 수학적 연산을 근본적으로 다른 연산으로 대체하기보다는, 해당 연산을 메모리 효율적으로 수행하도록 개선한다.

이는 앞서 설명한 Memory Bandwidth 및 Memory-bound 문제와 연결된다. 알고리즘의 연산량뿐만 아니라 메모리 접근량도 실제 수행 속도를 결정하는 중요한 요소이기 때문이다.

FlashAttention의 상세 원리와 Linear Attention과의 차이는 이후 Architecture 시리즈에서 다룰 예정이다.

## 10. Gradient Checkpointing

Forward Pass에서 역전파에 필요한 모든 중간 결과를 계속 저장하는 대신, 일부 activation만 저장하고 나머지는 Backward Pass에서 다시 계산할 수 있다.

이를 Gradient Checkpointing 또는 Activation Checkpointing이라고 한다. [7]

일반 학습: Forward → Activation 저장 → Backward

Gradient Checkpointing: Forward → 일부 Activation 저장 → Backward 과정에서 필요한 Activation 재계산

| 구분 | 일반 학습 | Gradient Checkpointing |
|---|---|---|
| Activation 저장량 | 상대적으로 많음 | 감소 |
| 추가 Forward 재계산 | 없음 | 있음 |
| 연산 비용 | 상대적으로 낮음 | 증가 |
| 메모리 부담 | 상대적으로 높음 | 감소 |

즉, Gradient Checkpointing은 추가적인 연산 비용을 지불하는 대신 GPU 메모리를 절약하는 방법이다.

Gradient Accumulation과 이름이 비슷하지만 서로 다른 문제를 해결한다.

| 방법 | 핵심 원리 |
|---|---|
| Gradient Accumulation | 여러 Micro Batch의 gradient를 누적 |
| Gradient Checkpointing | Activation 저장을 줄이고 필요한 결과를 재계산 |

두 방법을 동시에 사용할 수도 있다.

## 11. Max Sequence Length와 실제 Sequence Length

Max Sequence Length는 학습 과정에서 처리할 sequence 길이의 상한을 의미한다. 그러나 Max Sequence Length를 16,384로 설정했다고 해서 모든 학습 샘플이 실제로 16,384개의 토큰으로 처리되는 것은 아니다. 이는 데이터 전처리 및 batching 방식에 따라 달라진다.

| Sample | Token Length |
|---|---:|
| A | 1,000 |
| B | 2,000 |
| C | 3,000 |

Max Sequence Length가 8,192인 경우에도 실제 배치를 구성하는 방법은 다양하다.

### Static Padding

모든 샘플을 설정된 최대 길이까지 padding한다. 각 샘플은 8,192개의 토큰 위치를 갖게 된다.

### Dynamic Padding

현재 batch에서 가장 긴 샘플의 길이에 맞추어 padding한다. 위 세 샘플이 동일한 batch에 포함된다면 각각 약 3,000개의 토큰 위치를 갖게 된다.

### Sequence Packing

여러 샘플을 하나의 긴 sequence로 구성하여 남는 토큰 공간을 효율적으로 활용한다. 샘플의 경계와 구분 토큰, attention mask 및 loss masking 등을 적절히 처리해야 한다. [9]

### 중요한 차이

GPU 메모리에 직접 영향을 미치는 것은 단순히 설정 파일에 기록된 Max Sequence Length 값이 아니라 실제로 연산에 사용되는 tensor의 크기이다.

Dynamic Padding이나 variable-length attention 등을 사용하면 짧은 sequence를 학습할 때 최대 길이에 해당하는 연산을 항상 수행할 필요는 없다. 다만 긴 샘플이 포함된 batch에서는 순간적으로 필요한 메모리가 증가할 수 있다.

따라서 평균 sequence length만으로 학습 가능 여부를 판단해서는 안 된다.

## 12. Max Sequence Length는 어떻게 결정해야 할까?

먼저 실제 학습 데이터의 토큰 길이 분포를 확인해야 한다. 문자 수나 단어 수가 아니라 모델의 tokenizer를 사용하여 실제 입력 토큰 길이를 계산하는 것이 중요하다. Chat Model의 경우 학습에 사용할 chat template까지 적용한 이후의 길이를 기준으로 분석해야 한다.

다음과 같은 가상의 데이터셋을 가정하자.

| Statistic | Token Length |
|---|---:|
| Mean | 6,800 |
| Median | 3,200 |
| P90 | 12,000 |
| P95 | 24,000 |
| P99 | 60,000 |
| Maximum | 120,000 |

이 경우 Max Sequence Length를 32K로 설정하면 대부분의 샘플을 포함할 수 있지만, 일부 긴 샘플은 잘릴 수 있다.

반면 128K로 설정하면 모든 샘플의 길이를 수용할 수 있지만, 실제로 긴 sequence를 학습하는 데 더 많은 메모리와 연산 비용이 발생한다.

특히 reasoning trace와 agent trajectory를 학습하는 경우에는 단순히 유실되는 토큰 수만 확인해서는 안 된다.

Truncation으로 인해 다음과 같은 정보가 사라질 수 있기 때문이다.

- 최종 답변
- 중요한 reasoning 과정
- Tool Call과 Tool Response의 관계
- 문제 해결의 마지막 단계
- 실제 supervision에 해당하는 assistant 응답

따라서 여러 후보 Sequence Length에 대해 다음 지표를 비교할 필요가 있다.

| 지표 | 의미 |
|---|---|
| Truncated Sample Ratio | 잘리는 샘플의 비율 |
| Lost Token Ratio | 유실되는 전체 토큰의 비율 |
| Lost Supervised Token Ratio | 유실되는 학습 대상 토큰의 비율 |
| Structural Integrity | 중요 응답 및 데이터 구조의 보존 여부 |
| Peak GPU Memory | 최대 GPU 메모리 사용량 |
| Training Throughput | 단위 시간당 처리하는 토큰 수 등 |

단순히 전체 데이터의 95%를 포함할 수 있다는 이유만으로 적절한 Max Sequence Length라고 단정할 수는 없다. 유실되는 데이터가 학습 목표에 얼마나 중요한지도 함께 고려해야 한다.

## 13. Sequence Length와 Micro Batch Size의 관계

Sequence Length와 Micro Batch Size는 일반적으로 함께 고려해야 하는 변수이다.

| Configuration | A | B | C |
|---|---:|---:|---:|
| Micro Batch Size | 4 | 2 | 1 |
| Sequence Length | 4,096 | 8,192 | 16,384 |
| Tokens per Micro Batch | 16,384 | 16,384 | 16,384 |

세 설정은 한 번의 forward/backward 과정에서 동일한 수의 토큰을 처리한다.

그렇다면 GPU 메모리 사용량과 계산 비용도 동일할까? 반드시 그렇지는 않다.

일반적인 hidden activation의 크기는 B × L에 비례하는 부분을 가지지만, Full Attention의 계산 비용은 B × L²에 비례하는 부분을 가지기 때문이다.

| Configuration | B × L | 상대적 B × L² |
|---|---:|---:|
| A | 16,384 | 1× |
| B | 16,384 | 2× |
| C | 16,384 | 4× |

따라서 동일한 토큰 수를 처리하더라도 여러 개의 짧은 sequence를 처리하는 경우와 하나의 긴 sequence를 처리하는 경우의 연산 비용은 다를 수 있다.

<div class="training-viz" data-viz="equalTokens" data-title="Same Tokens, Different Attention Cost">16,384 tokens 고정: MBS와 sequence length의 조합에 따라 attention 비용이 달라진다.</div>

실제로는 packing 방식과 attention mask에 따라 계산하는 attention 범위도 달라질 수 있다. 이러한 차이는 LLM 학습에서 Token Budget만으로 모든 연산 비용을 설명할 수 없는 이유 중 하나이다.

## 14. GPU 메모리가 부족할 때 사용할 수 있는 방법

메모리 부족의 원인에 따라 적용해야 하는 최적화 기법이 달라진다.

| 방법 | 주요 절약 대상 | Trade-off |
|---|---|---|
| Micro Batch Size 감소 | Activations | GPU 활용률이 낮아질 수 있음 |
| Sequence Length 감소 | Activations 및 Attention | 긴 데이터의 정보 손실 가능 |
| Mixed Precision | 가중치, Activations 등 | 수치 정밀도 및 구현 고려 |
| Gradient Checkpointing | Activations | 재계산 비용 |
| FlashAttention | Attention 중간 텐서 및 I/O | 하드웨어 및 커널 지원 조건 |
| LoRA | 학습 가능한 파라미터의 Gradients 및 Optimizer States | Full Fine-tuning과 다른 학습 방식 |
| Quantization | 가중치 및 일부 상태의 저장 공간 | 양자화 오차 및 구현 제약 |
| ZeRO / FSDP | Model States | GPU 간 통신 비용 |
| CPU Offloading | GPU에 상주하는 일부 데이터 | CPU-GPU 데이터 전송 비용 |
| Gradient Accumulation | 큰 GBS를 한 번에 처리할 필요성 | 여러 번의 Forward/Backward |

GPU 메모리 부족을 해결하기 위해 무조건 Sequence Length를 줄이는 것이 최선은 아니다. 긴 sequence가 학습 목표에 중요하다면, 정보 손실을 최소화하면서 다른 메모리 최적화 기법을 적용하는 편이 적절할 수 있다.

또한 메모리를 절약하는 방법이 항상 학습 속도를 높이는 것은 아니다. 예를 들어 CPU Offloading은 GPU 메모리 사용량을 줄이는 대신 데이터 이동 비용을 증가시킬 수 있으며, Gradient Checkpointing은 메모리를 절약하는 대신 재계산 비용을 증가시킨다.

따라서 메모리 용량과 수행 속도를 구분하여 평가해야 한다.

## 15. 실제 GPU Memory 측정 방법

이론적으로 계산한 메모리 사용량은 실제 실행 결과와 다를 수 있다.

PyTorch에서는 다음 함수를 통해 GPU 메모리 사용량을 측정할 수 있다. [8]

| Function | 의미 |
|---|---|
| memory_allocated() | 현재 tensor가 사용하는 GPU 메모리 |
| memory_reserved() | PyTorch caching allocator가 관리하는 메모리 |
| max_memory_allocated() | 측정 구간의 최대 allocated memory |
| max_memory_reserved() | 측정 구간의 최대 reserved memory |

학습 메모리의 peak를 측정하는 코드 예시는 다음과 같다.

```python
import torch

device = torch.device("cuda:0")

torch.cuda.synchronize(device)
torch.cuda.reset_peak_memory_stats(device)

optimizer.zero_grad(set_to_none=True)

outputs = model(**batch)
loss = outputs.loss
loss.backward()
optimizer.step()

torch.cuda.synchronize(device)

peak_allocated = (
    torch.cuda.max_memory_allocated(device) / 1024**3
)

peak_reserved = (
    torch.cuda.max_memory_reserved(device) / 1024**3
)

print(f"Peak allocated: {peak_allocated:.2f} GiB")
print(f"Peak reserved: {peak_reserved:.2f} GiB")
```

위 코드는 model, optimizer, batch가 이미 GPU 학습에 적합하게 준비되어 있다고 가정한 측정 예시이며, 실제 GPU에서 실행한 결과를 제시하는 것은 아니다.

Optimizer States가 첫 optimizer step에서 초기화되는 경우가 있으므로 forward pass만 실행하여 전체 학습 메모리를 판단해서는 안 된다.

실제 실험에서는 전체 gradient accumulation 구간을 포함한 여러 optimizer step을 실행하고, 긴 sequence를 포함한 batch에서도 메모리 사용량을 확인하는 것이 좋다.

또한 PyTorch allocator를 통하지 않는 CUDA 할당은 위 지표에 포함되지 않을 수 있으므로, 필요하면 nvidia-smi 등의 지표를 함께 확인해야 한다.

Memory-bound와 Compute-bound 여부는 메모리 사용량만으로 판단할 수 없다. 이를 분석하려면 NVIDIA Nsight Compute 등의 profiling 도구를 활용할 수 있다. [2]

## 16. 실제 학습 설정을 결정하는 과정

| 단계 | 고려할 요소 |
|---|---|
| 1. Model & Training Method | Full Fine-tuning, LoRA 등 |
| 2. Dataset Analysis | Tokenizer 및 Chat Template 적용 후 길이 분포 분석 |
| 3. Max Sequence Length | Truncation과 정보 손실 |
| 4. Memory Optimization | BF16, FlashAttention, Gradient Checkpointing 등 |
| 5. Micro Batch Size | Peak GPU Memory 및 OOM 여부 |
| 6. Throughput | Tokens/sec, Step Time |
| 7. Global Batch Size | 학습 최적화 관점에서의 적정 배치 |
| 8. Gradient Accumulation | 목표 GBS를 구현하기 위한 누적 횟수 |
| 9. Pilot Experiment | LR, Warmup, 학습 안정성 및 성능 평가 |

이 과정에서 GPU 메모리에 들어가는 최대 Micro Batch Size가 반드시 가장 좋은 설정인 것은 아니다.

GPU 메모리 사용률, 실제 처리량, 데이터 손실, optimizer update 횟수 및 학습 결과를 함께 고려해야 한다.

## Conclusion

LLM 학습에서 GPU 메모리는 단순히 모델 가중치를 저장하는 공간이 아니다. Gradients, Optimizer States, Activations 및 연산 과정에서 필요한 임시 텐서를 모두 고려해야 한다.

또한 GPU 메모리의 용량과 대역폭은 서로 다른 개념이다. 메모리 용량이 부족하면 OOM이 발생할 수 있으며, 메모리 접근 성능이 전체 연산 속도를 제한하면 Memory-bound 상태가 된다.

특히 Sequence Length는 Activation Memory와 Attention 연산량에 직접적으로 영향을 미치는 중요한 변수이다.

따라서 Max Sequence Length는 모델이 지원하는 최대 context length를 기준으로 무조건 크게 설정하는 것이 아니라, 실제 학습 데이터의 길이 분포와 정보 손실, GPU 메모리 및 계산 비용을 고려하여 결정해야 한다. Micro Batch Size 역시 이러한 물리적 제약과 학습 처리량을 고려하여 설정해야 한다.

그렇다면 GPU 메모리상 Micro Batch Size를 1이나 2로 설정할 수밖에 없더라도, 최적화에 적합한 Global Batch Size가 훨씬 크다면 어떻게 해야 할까?

다음 글에서는 [Floating Point Formats & Mixed Precision](/blog/articles/training-fundamentals-03/)을 통해 BF16과 FP16의 숫자 표현 원리, 학습 안정성 및 Mixed Precision을 먼저 살펴본다. 이후 4편 Gradient Accumulation에서는 작은 Micro Batch로 목표 Global Batch Size를 구현하는 원리와 Loss Normalization을 다룬다.

## References

1. [NVIDIA — GPU Performance Background User's Guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/)
2. [NVIDIA — Nsight Compute Profiling Guide: Roofline Analysis](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
3. [Hugging Face Transformers — Model Training Anatomy](https://huggingface.co/docs/transformers/v4.57.0/en/model_memory_anatomy)
4. [Hugging Face Nanotron — The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
5. [Google Cloud — BFloat16: The Secret to High Performance on Cloud TPUs](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus)
6. [Dao et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
7. [PyTorch — Activation Checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)
8. [PyTorch — CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)
9. [Hugging Face TRL — SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)
