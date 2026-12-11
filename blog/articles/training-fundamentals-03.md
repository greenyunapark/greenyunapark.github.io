---
layout: tech-note
blog_post: true
training_visuals: true
title: "LLM Training Fundamentals (3): Floating Point Formats & Mixed Precision"
description: "이진 부동소수점 표현부터 FP32, FP16, BF16, FP8의 차이, Master Weights, Loss Scaling 및 PyTorch AMP까지."
category: training-fundamentals
category_label: Training Fundamentals
tags: [LLM, training, floating-point, BF16, FP16, FP8, mixed-precision, loss-scaling, AMP]
date: 2026-12-11
published_at: "2026-12-11T18:02:46+09:00"
status: Note
permalink: /blog/articles/training-fundamentals-03/
---

[이전 글 — Sequence Length & GPU Memory](/blog/articles/training-fundamentals-02/)에서는 모델 가중치의 데이터 타입에 따라 필요한 GPU 메모리의 크기가 달라진다는 것을 살펴보았다.

LLM 학습에서는 FP32, FP16, BF16 등의 다양한 데이터 타입을 사용한다. FP8과 같은 더 낮은 정밀도를 활용하는 학습 기법도 사용되고 있다.

그렇다면 숫자를 표현하는 데 사용하는 bit 수를 줄여도 모델을 정상적으로 학습시킬 수 있는 이유는 무엇일까?

이번 글에서는 다음 질문을 중심으로 살펴본다.

- 컴퓨터는 정수와 실수를 어떻게 저장하는가?
- Floating Point란 무엇인가?
- FP32, FP16, BF16의 차이는 무엇인가?
- 표현 범위(Range)와 정밀도(Precision)는 어떻게 다른가?
- Overflow와 Underflow는 왜 발생하는가?
- 왜 모든 학습 연산을 BF16으로 수행하지 않는가?
- Mixed Precision Training과 Loss Scaling은 무엇인가?
- FP8과 Quantization은 어떻게 다른가?

## 1. 컴퓨터는 숫자를 어떻게 저장하는가?

컴퓨터는 숫자를 이진수(Binary Number)로 표현한다. Bit는 0 또는 1의 값을 가지는 정보의 기본 단위이다.

n개의 bit를 사용하면 2ⁿ개의 서로 다른 bit pattern을 만들 수 있다.

예를 들어 부호 없는 정수(Unsigned Integer)를 생각해 보자.

| Bits | 표현 가능한 값의 개수 | 표현 범위 |
|---:|---:|---:|
| 2 | 4 | 0 ~ 3 |
| 4 | 16 | 0 ~ 15 |
| 8 | 256 | 0 ~ 255 |
| 16 | 65,536 | 0 ~ 65,535 |

4 bits를 사용하는 경우 다음과 같이 정수를 표현할 수 있다.

| Binary | Decimal |
|---|---:|
| 0000 | 0 |
| 0001 | 1 |
| 0010 | 2 |
| 0101 | 5 |
| 1000 | 8 |
| 1111 | 15 |

그렇다면 0.001, 3.141592 또는 1,000,000과 같이 크기와 소수점 위치가 다양한 숫자는 어떻게 표현할 수 있을까?

## 2. Fixed Point와 Floating Point

### 2.1. Fixed Point

Fixed Point(고정소수점)는 소수점의 위치를 미리 정해 두는 숫자 표현 방식이다.

예를 들어 십진수에서 정수부 세 자리, 소수부 두 자리를 사용한다고 가정하면 001.25, 123.45, 999.99와 같은 숫자를 표현할 수 있다.

표현할 수 있는 숫자 사이의 간격은 일정하다. 하지만 매우 큰 숫자와 매우 작은 숫자를 동시에 표현하기 어렵다.

### 2.2. Floating Point

Floating Point(부동소수점)는 지수를 이용하여 소수점의 위치가 달라질 수 있도록 표현하는 방식이다.

십진수의 과학적 표기법을 생각하면 이해하기 쉽다.

| Number | Scientific Notation |
|---|---|
| 123,000 | 1.23 × 10⁵ |
| 12.3 | 1.23 × 10¹ |
| 0.123 | 1.23 × 10⁻¹ |
| 0.000123 | 1.23 × 10⁻⁴ |

동일한 유효숫자 1.23을 사용하더라도 지수를 변경하면 매우 크거나 작은 숫자를 표현할 수 있다.

컴퓨터의 Floating Point도 이와 유사하지만 일반적으로 밑이 10이 아닌 2인 이진 표현을 사용한다.

## 3. Floating Point의 구조

일반적인 이진 부동소수점 형식은 세 가지 부분으로 구성된다.

| 구성 요소 | 역할 |
|---|---|
| Sign | 숫자의 양수 또는 음수 여부 |
| Exponent | 숫자의 크기 및 표현 범위 |
| Fraction | 유효숫자를 표현하는 정밀도 |

정규화된 부동소수점 수(Normal Number)는 다음과 같이 표현된다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>x</mi><mo>=</mo><msup><mrow><mo>(</mo><mo>−</mo><mn>1</mn><mo>)</mo></mrow><mi>s</mi></msup><mo>×</mo><mo>(</mo><mn>1</mn><mo>+</mo><mi>f</mi><mo>)</mo><mo>×</mo><msup><mn>2</mn><mrow><mi>E</mi><mo>−</mo><mi>b</mi></mrow></msup></mrow></math></div>

- s: Sign bit
- f: Fraction bits가 나타내는 이진 소수
- E: 저장된 Exponent 값
- b: Exponent Bias

Exponent Bias는 음수 지수도 부호 없는 bit pattern으로 저장할 수 있도록 사용되는 값이다.

위 식은 일반적인 IEEE 방식의 정규화된 이진 부동소수점 수에 해당한다. 0, Subnormal Numbers, Infinity, NaN 등은 별도의 표현 규칙을 가진다.

### 3.1. Sign Bit

숫자의 부호를 결정한다.

- Sign = 0: 양수
- Sign = 1: 음수

### 3.2. Exponent Bits

숫자의 표현 범위를 결정하는 주요 요소이다. Exponent bits가 많을수록 일반적으로 더 큰 수와 더 작은 수를 표현할 수 있다.

예를 들어 1.25 × 2³, 1.25 × 2¹⁰, 1.25 × 2⁻¹⁰은 동일한 유효숫자를 사용하지만 지수가 다르므로 서로 다른 크기를 가진다.

### 3.3. Fraction Bits

유효숫자를 얼마나 세밀하게 표현할 수 있는지를 결정한다. Fraction bits가 많을수록 비슷한 크기를 가진 숫자들을 더 세밀하게 구분할 수 있다.

즉, Exponent는 숫자의 크기 범위와 관련되며, Fraction은 그 범위 안에서 숫자를 얼마나 정확하게 구분할 수 있는지와 관련된다.

참고로 Mantissa라는 용어가 자주 사용되지만, 정확히는 정규화된 수의 Significand가 암묵적인 선행 1과 저장된 Fraction으로 구성된다.

## 4. FP32, FP16, BF16, FP8

Floating Point 형식마다 Sign, Exponent, Fraction에 할당하는 bit 수가 다르다.

| Format | Sign | Exponent | Fraction | Total | Bytes |
|---|---:|---:|---:|---:|---:|
| FP32 | 1 | 8 | 23 | 32 | 4 |
| FP16 | 1 | 5 | 10 | 16 | 2 |
| BF16 | 1 | 8 | 7 | 16 | 2 |
| FP8 E4M3 | 1 | 4 | 3 | 8 | 1 |
| FP8 E5M2 | 1 | 5 | 2 | 8 | 1 |

<div class="training-viz" data-viz="floatFormats" data-title="Floating Point Bit Formats">FP32: 1/8/23, FP16: 1/5/10, BF16: 1/8/7, FP8 E4M3: 1/4/3, FP8 E5M2: 1/5/2 bits.</div>

### 4.1. FP32 (Single Precision)

FP32는 32 bits를 사용하는 부동소수점 형식이다. 8개의 Exponent bits와 23개의 Fraction bits를 가지므로 넓은 표현 범위와 비교적 높은 정밀도를 제공한다.

딥러닝 학습에서는 안정적인 파라미터 업데이트, Optimizer States 저장 및 수치적으로 민감한 연산 등에 사용된다.

### 4.2. FP16 (Half Precision)

FP16은 16 bits를 사용하므로 FP32의 절반에 해당하는 저장 공간을 필요로 한다. 하지만 Exponent bits가 5개로 줄어들기 때문에 FP32보다 표현 범위가 좁다.

특히 매우 큰 값이나 매우 작은 gradient를 표현할 때 Overflow와 Underflow 문제가 발생할 수 있다.

### 4.3. BF16 (BFloat16)

BF16은 FP16과 동일하게 16 bits를 사용하지만 bit 배분 방식이 다르다.

FP16은 Exponent에 5 bits, Fraction에 10 bits를 사용한다. 반면 BF16은 Exponent에 8 bits, Fraction에 7 bits를 사용한다.

즉, BF16은 숫자의 정밀도를 일부 희생하는 대신 FP32와 유사한 수준의 지수 범위를 유지하도록 설계된 형식이다. 이러한 특성은 다양한 크기의 값이 발생하는 딥러닝 학습에서 유용하다. [1, 2]

### 4.4. FP8

FP8은 8 bits를 사용하는 부동소수점 형식이다. 대표적인 형식에는 E4M3와 E5M2가 있다.

- E4M3: Exponent 4 bits, Fraction 3 bits
- E5M2: Exponent 5 bits, Fraction 2 bits

E4M3는 상대적으로 정밀도가 높고, E5M2는 상대적으로 표현 범위가 넓다.

FP8 학습에서는 제한된 표현 범위를 효과적으로 활용하기 위해 Scaling 기법을 사용하며, 일반적으로 모든 학습 연산과 상태를 FP8로 처리하지는 않는다. [6]

## 5. Range와 Precision은 어떻게 다른가?

숫자를 표현하는 능력은 크게 두 가지 관점에서 살펴볼 수 있다.

- Range: 얼마나 크거나 작은 수까지 표현할 수 있는가?
- Precision: 비슷한 크기의 수를 얼마나 세밀하게 구분할 수 있는가?

### 5.1. Range

각 부동소수점 형식에서 표현 가능한 양의 정규화된 수의 범위를 비교하면 다음과 같다.

| Format | Minimum Positive Normal | Maximum Finite |
|---|---:|---:|
| FP32 | 약 1.18 × 10⁻³⁸ | 약 3.40 × 10³⁸ |
| FP16 | 약 6.10 × 10⁻⁵ | 65,504 |
| BF16 | 약 1.18 × 10⁻³⁸ | 약 3.39 × 10³⁸ |

FP16은 최대 약 65,504까지 표현할 수 있는 반면, BF16은 약 3.39 × 10³⁸까지 표현할 수 있다. 동일하게 16 bits를 사용하더라도 표현 가능한 수의 범위에는 매우 큰 차이가 존재한다.

위 표의 최솟값은 Normal Number를 기준으로 한다. 일부 형식에서는 Subnormal Number를 통해 더 작은 수를 표현할 수 있다.

<div class="training-viz" data-viz="floatRange" data-title="Floating Point Dynamic Range">FP32와 BF16은 FP16보다 넓은 정규 표현 범위를 갖는다.</div>

### 5.2. Precision

Fraction bits가 많을수록 인접한 숫자 사이의 간격이 작아진다.

1.0 이상 2.0 미만의 구간에서는 다음과 같이 표현 가능한 숫자 사이의 간격을 계산할 수 있다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mtext>Spacing</mtext><mo>=</mo><msup><mn>2</mn><mrow><mo>−</mo><mi>f</mi></mrow></msup></mrow></math></div>

여기서 f는 Fraction bits의 수이다.

| Format | Fraction Bits | Spacing Near 1.0 (위쪽 간격) |
|---|---:|---:|
| FP32 | 23 | 약 0.000000119 |
| FP16 | 10 | 약 0.000976563 |
| BF16 | 7 | 0.0078125 |

BF16에서는 1.0 다음으로 표현할 수 있는 큰 숫자가 1.0078125이다. 그 사이에 존재하는 모든 실수를 정확하게 표현할 수 있는 것은 아니다.

예를 들어 1.001이라는 값을 가장 가까운 표현 가능한 값으로 반올림하면 다음과 같다.

| Format | Stored Value |
|---|---:|
| FP32 | 약 1.001000047 |
| FP16 | 1.0009765625 |
| BF16 | 1.0 |

<div class="training-viz" data-viz="floatRounding" data-title="Floating Point Rounding Simulator">1.001 → FP32 1.001000047, FP16 1.0009765625, BF16 1.0.</div>

BF16은 FP16보다 넓은 표현 범위를 가지지만 숫자를 구분하는 정밀도는 낮다.

또한 부동소수점 수의 간격은 전체 범위에서 일정하지 않다. 정규화된 수에서 지수가 증가하면 표현 가능한 값 사이의 절대적인 간격도 증가한다.

따라서 어떤 데이터 타입이 더 좋은지는 표현 범위와 정밀도 중 무엇이 중요한지에 따라 달라진다.

## 6. Overflow, Underflow, Rounding Error

### 6.1. Overflow

계산 결과가 해당 데이터 타입의 표현 범위를 초과하는 경우이다.

예를 들어 FP16의 최대 유한값은 65,504이다. FP16에서 100,000을 표현하려고 하면 일반적인 반올림 변환에서는 Infinity로 처리될 수 있다.

학습 과정에서 activation이나 gradient가 지나치게 커져 Overflow가 발생하면 Inf 또는 NaN이 생성되고 학습이 불안정해질 수 있다.

### 6.2. Underflow

매우 작은 값이 데이터 타입의 정규 표현 범위보다 작아져 표현 정밀도가 손실될 수 있는 현상이다.

FP16은 약 6.10 × 10⁻⁵보다 작은 양수를 Normal Number로 표현할 수 없다. 다만 Subnormal Number를 이용하면 약 5.96 × 10⁻⁸까지 표현할 수 있다.

그보다 훨씬 작은 값은 반올림 과정에서 0이 될 수 있다. 예를 들어 10⁻⁸ 크기의 gradient는 FP16으로 변환할 때 0으로 반올림될 수 있다.

Gradient가 0으로 사라지면 해당 학습 신호가 파라미터 업데이트에 전달되지 못한다.

실제 Subnormal Number의 처리 방식은 하드웨어와 연산 구현에 따라 달라질 수 있다.

### 6.3. Rounding Error

Overflow와 Underflow가 발생하지 않더라도 모든 실수를 정확하게 표현할 수는 없다.

예를 들어 BF16에서 1.001을 저장하면 1.0으로 반올림될 수 있다. 이처럼 표현 가능한 값의 간격 때문에 발생하는 오차를 Rounding Error라고 한다.

| 문제 | 원인 |
|---|---|
| Overflow | 값이 너무 큼 |
| Underflow | 값이 너무 작아 정규 범위에서 벗어나고 정밀도를 잃을 수 있음 |
| Rounding Error | 표현 가능한 값 사이의 간격에 따른 오차 |

BF16을 사용한다고 모든 수치적 문제가 해결되는 것은 아니다. FP16보다 넓은 표현 범위로 Overflow 및 Underflow 문제를 완화할 수 있지만, 상대적으로 낮은 Fraction 정밀도에서 발생하는 Rounding Error는 여전히 고려해야 한다.

## 7. 왜 LLM 학습에서 BF16을 사용하는가?

### 7.1. GPU Memory 절약

FP32는 파라미터 하나를 저장하는 데 4 bytes가 필요하지만, BF16은 2 bytes가 필요하다.

| Model Size | FP32 Weights | BF16 Weights |
|---|---:|---:|
| 1B | 4 GB | 2 GB |
| 7B | 28 GB | 14 GB |
| 70B | 280 GB | 140 GB |

동일한 수의 가중치나 activation을 BF16으로 저장하면 해당 텐서의 순수 저장량을 절반으로 줄일 수 있다. 다만 학습에 필요한 모든 텐서가 BF16으로 저장되는 것은 아니므로 전체 학습 메모리가 반드시 절반으로 줄어드는 것은 아니다.

### 7.2. 메모리 이동량 감소

BF16은 FP32보다 동일한 개수의 값을 적은 byte로 표현할 수 있다.

따라서 연산 과정에서 이동하는 데이터의 양을 줄일 수 있는 경우가 있다. 이는 이전 글에서 다룬 Memory Bandwidth 및 Memory-bound 문제와 관련된다.

메모리 접근이 성능의 병목인 연산에서는 데이터 이동량을 줄이는 것이 성능 개선으로 이어질 수 있다.

### 7.3. 연산 효율 및 학습 안정성

BF16을 지원하는 GPU와 TPU에서는 저정밀도 행렬 연산을 효율적으로 수행할 수 있다. 또한 BF16은 FP16보다 표현 범위가 넓으므로 FP16 학습에서 발생할 수 있는 Overflow와 Underflow 문제를 완화할 수 있다. [1, 2]

그러나 낮은 정밀도를 사용한다고 항상 동일한 비율로 학습 속도가 향상되는 것은 아니다. 실제 성능은 하드웨어 지원, 연산 커널, 메모리 접근, 모델 구조 및 데이터 타입 변환 비용에 영향을 받는다.

## 8. 모든 연산을 BF16으로 수행하면 안 되는 이유

BF16은 넓은 표현 범위를 제공하지만 FP32보다 정밀도가 낮다. 특히 작은 파라미터 업데이트를 반복적으로 수행하는 학습 과정에서는 이 문제가 중요하다.

현재 파라미터가 1.0이고 한 번의 업데이트에서 0.001만큼 감소해야 한다고 가정하자.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>w</mi><mtext>new</mtext></msub><mo>=</mo><mn>1.0</mn><mo>−</mo><mn>0.001</mn><mo>=</mo><mn>0.999</mn></mrow></math></div>

그러나 BF16으로 결과를 저장하면 가장 가까운 표현 가능한 값이 1.0이 된다.

즉, 수학적으로는 파라미터가 업데이트되었지만 저장 과정에서 반올림되어 이전 값과 동일해지는 것이다. 이러한 현상이 반복되면 작은 업데이트 정보가 손실될 수 있다.

또한 여러 값을 더하는 Reduction 연산에서도 각각의 값이 작더라도 누적 과정에서 정밀도 손실이 발생할 수 있다.

따라서 메모리 및 연산 효율을 위해 낮은 정밀도를 사용하더라도, 정밀도가 중요한 계산에서는 더 높은 정밀도를 사용하는 것이 유리할 수 있다.

이러한 문제를 해결하기 위한 방법이 Mixed Precision Training이다.

## 9. Mixed Precision Training

Mixed Precision Training은 모델의 학습 과정에서 서로 다른 수치 정밀도를 함께 사용하는 방법이다.

모든 연산과 상태를 동일한 데이터 타입으로 처리하는 대신, 연산의 특성에 따라 적절한 정밀도를 선택한다.

대표적인 구성은 다음과 같다.

| 구성 요소 | 사용 가능한 정밀도 | 고려사항 |
|---|---|---|
| Model Weights | FP32 / BF16 | 저장 및 파라미터 업데이트 |
| Forward MatMul | BF16 / FP16 | 연산 효율 |
| Activations | BF16 / FP16 / FP32 | 메모리 절약 |
| Accumulation | FP32 등 | 누적 오차 감소 |
| Gradients | BF16 / FP16 / FP32 | 구현 및 학습 안정성 |
| Optimizer States | FP32 등 | 안정적인 최적화 |
| Loss 및 민감한 Reduction | FP32 등 | 수치 안정성 |

위 표는 가능한 구성의 예시이다. 실제 사용되는 정밀도는 학습 프레임워크, 연산 종류, 하드웨어 및 분산학습 설정에 따라 달라진다.

예를 들어 행렬의 원소를 BF16으로 입력하더라도 내부 곱셈 결과의 누적은 FP32로 수행할 수 있다.

따라서 다음 세 가지를 구분해야 한다.

- Storage Precision: 값을 저장하는 정밀도
- Compute Precision: 연산에 사용하는 정밀도
- Accumulation Precision: 연산 결과를 누적하는 정밀도

모델을 BF16으로 학습한다고 해서 모든 계산 과정과 결과가 BF16이라는 의미는 아니다. [3, 4]

## 10. FP32 Master Weights

초기의 대표적인 Mixed Precision Training 방식에서는 FP16 가중치와 별도로 FP32 가중치를 유지한다. 이 고정밀도 가중치를 FP32 Master Weights라고 한다. [3]

학습 과정은 개념적으로 다음과 같다.

1. FP32 Master Weights로부터 FP16 가중치를 생성한다.
2. 낮은 정밀도로 Forward 및 Backward를 수행한다.
3. Gradient를 이용해 FP32 Master Weights를 업데이트한다.
4. 업데이트된 가중치를 다시 낮은 정밀도로 변환하여 다음 연산에 사용한다.

Master Weights를 사용하는 이유는 작은 업데이트가 낮은 정밀도의 반올림 과정에서 사라지는 것을 줄이기 위해서이다.

예를 들어 파라미터를 매번 0.001씩 감소시키는 경우를 생각해 보자.

| Step | BF16으로 직접 업데이트 | FP32 Master Weights (근사) |
|---:|---:|---:|
| 0 | 1.0 | 1.000 |
| 1 | 1.0 | 0.999 |
| 2 | 1.0 | 0.998 |
| 3 | 1.0 | 0.997 |
| 4 | 1.0 | 0.996 |
| 5 | 1.0 | 0.995 |

<div class="training-viz" data-viz="masterWeights" data-title="FP32 Master Weights Simulator">매 step 0.001 감소: BF16에서는 1.0 유지, FP32에서는 작은 변화가 누적된다.</div>

FP32 Master Weights를 유지하면 작은 업데이트가 누적될 수 있다. FP32 Master Weights를 다시 BF16으로 변환하는 순간에는 여전히 반올림이 발생하지만, 고정밀도 원본에는 누적된 변화가 더 잘 보존된다.

위 표는 고정된 업데이트 값을 적용하는 단순화된 수치 예시이다.

현대의 학습 프레임워크에서 Mixed Precision이 반드시 두 벌의 가중치를 영구적으로 저장한다는 의미는 아니다.

예를 들어 PyTorch의 일반적인 Autocast 학습에서는 모델 파라미터를 FP32로 유지하고, 필요한 연산에서 낮은 정밀도로 변환할 수 있다.

## 11. Loss Scaling

FP16 학습에서는 매우 작은 gradient가 Underflow로 인해 0이 되는 문제가 발생할 수 있다. 이를 완화하기 위한 방법이 Loss Scaling이다.

### 11.1. 기본 원리

원래 Loss를 L이라고 하고 Scaling Factor를 S라고 하자. Scaling된 Loss에 대해 Backward Pass를 수행하면 gradient도 동일한 비율로 커진다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><msub><mi>L</mi><mtext>scaled</mtext></msub><mo>=</mo><mi>S</mi><mi>L</mi><mo>,</mo><mspace width="1em"/><msub><mi>g</mi><mtext>scaled</mtext></msub><mo>=</mo><mi>S</mi><mi>g</mi></mrow></math></div>

예를 들어 원래 gradient가 10⁻⁸이고 Scaling Factor가 8,192라고 가정하자.

Scaled Gradient = 8,192 × 10⁻⁸ = 8.192 × 10⁻⁵

원래 gradient는 FP16에서 0으로 반올림될 수 있지만, Scaling된 gradient는 FP16의 정규 표현 범위에 들어간다.

### 11.2. Optimizer Update 전 Unscaling

Gradient를 크게 만든 상태로 그대로 Optimizer Update를 수행하면 원래 의도한 학습 설정과 달라진다. 따라서 Optimizer Update 전에 Scaling된 gradient를 다시 S로 나누어야 한다.

<div class="training-formula"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><mrow><mi>g</mi><mo>≈</mo><mfrac><msub><mi>g</mi><mtext>scaled</mtext></msub><mi>S</mi></mfrac></mrow></math></div>

이 과정은 작은 gradient를 충분한 정밀도로 유지하는 방식으로 수행되어야 한다.

Loss Scaling의 목적은 Learning Rate를 변경하는 것이 아니라, Backward 과정에서 작은 gradient가 사라지는 것을 방지하는 것이다. 반올림 오차나 이미 발생한 정보 손실까지 제거할 수는 없다.

<div class="training-viz" data-viz="lossScaling" data-title="Loss Scaling Simulator">10⁻⁸ × 8,192 = 8.192 × 10⁻⁵. 고정밀도로 unscale하면 원래 gradient에 가까운 값을 얻는다.</div>

### 11.3. Dynamic Loss Scaling

Scaling Factor가 지나치게 크면 반대로 Overflow가 발생할 수 있다. Dynamic Loss Scaling은 학습 과정에서 Scaling Factor를 조정하는 방법이다.

- Gradient에 Inf 또는 NaN이 발생하면 해당 업데이트를 건너뛰고 Scale을 감소시킨다.
- 일정 기간 문제가 발생하지 않으면 Scale을 증가시킬 수 있다.

PyTorch에서는 GradScaler를 통해 이러한 과정을 자동화할 수 있다. [4, 5]

### 11.4. BF16에서도 Loss Scaling이 필요한가?

BF16은 FP16보다 넓은 표현 범위를 가지므로 FP16에서와 같은 Underflow 문제가 상대적으로 적다.

따라서 일반적인 BF16 Mixed Precision Training에서는 Loss Scaling을 사용하지 않는 경우가 많다. 하지만 BF16을 사용하더라도 모델의 수치적 안정성이 항상 보장되는 것은 아니다.

## 12. Automatic Mixed Precision (AMP)

PyTorch에서는 Automatic Mixed Precision을 통해 연산별로 적절한 정밀도를 적용할 수 있다.

AMP의 주요 구성 요소는 Autocast와 GradScaler이다. [4, 5]

| 구성 요소 | 역할 |
|---|---|
| Autocast | 연산 종류에 따라 적절한 데이터 타입 선택 |
| GradScaler | Gradient Underflow 방지를 위한 Loss Scaling |

### 12.1. BF16 Mixed Precision 예시

```python
import torch

model = model.to("cuda")
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4
)

for batch in dataloader:
    batch = {
        k: v.to("cuda")
        for k, v in batch.items()
    }

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16
    ):
        outputs = model(**batch)
        loss = outputs.loss

    loss.backward()
    optimizer.step()
```

이 예시는 모델 파라미터가 처음에 FP32로 준비되어 있고, GPU가 BF16 연산을 지원한다고 가정한다.

Autocast는 Forward 과정에서 연산별로 적절한 정밀도를 선택한다. 모델 전체를 직접 BF16으로 변환하는 것과는 다르다.

### 12.2. FP16 Mixed Precision 예시

```python
import torch

# model, optimizer, dataloader는 앞선 예시처럼 준비한다.
scaler = torch.amp.GradScaler("cuda")

for batch in dataloader:
    batch = {
        k: v.to("cuda")
        for k, v in batch.items()
    }

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):
        outputs = model(**batch)
        loss = outputs.loss

    scaler.scale(loss).backward()

    scaler.step(optimizer)
    scaler.update()
```

GradScaler는 Loss Scaling, Gradient Unscaling, Overflow 확인 및 Scaling Factor 조정을 수행한다.

Gradient Clipping을 직접 수행하는 경우에는 일반적으로 Gradient를 Unscale한 이후에 적용해야 한다.

```python
scaler.scale(loss).backward()

scaler.unscale_(optimizer)

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)

scaler.step(optimizer)
scaler.update()
```

위 코드는 AMP의 동작을 설명하기 위한 기본적인 예시이며 실제 GPU 학습 결과를 제시하는 것은 아니다. Gradient Accumulation이나 분산학습을 적용할 경우 추가적인 고려사항이 존재한다.

## 13. FP8 Training

FP8은 BF16보다 적은 bit를 사용하므로 특정 텐서의 저장 공간과 데이터 이동량을 추가로 줄일 수 있다. 하지만 표현 가능한 숫자의 범위와 정밀도가 제한적이다.

따라서 FP8 학습에서는 텐서의 값 분포에 맞추어 Scaling을 적용하는 것이 중요하다.

| Format | Exponent | Fraction | Maximum Finite |
|---|---:|---:|---:|
| E4M3FN | 4 | 3 | 448 |
| E5M2 | 5 | 2 | 57,344 |

FP8에는 여러 인코딩 변형이 존재한다. 위 값은 대표적인 E4M3FN과 E5M2 형식을 기준으로 한다.

FP8 Scaling의 기본적인 개념은 다음과 같다.

1. 텐서의 값 분포를 확인한다.
2. 적절한 Scaling Factor를 결정한다.
3. 값을 Scaling하여 FP8의 표현 범위에 맞춘다.
4. FP8으로 변환한다.
5. 연산 과정에서 Scale 정보를 이용한다.

FP8의 Scaling은 낮은 정밀도로 텐서를 표현하기 위한 과정이다. 반면 FP16의 Loss Scaling은 Backward 과정에서 작은 gradient가 사라지는 것을 완화하기 위한 과정이다.

둘은 서로 관련된 수치 표현 문제를 해결하지만 목적과 적용 방식이 동일하지는 않다.

실제 FP8 학습에서는 텐서 단위 또는 블록 단위 Scaling과 고정밀도 연산을 조합할 수 있다. FP8 지원 여부 및 최적의 학습 방식은 GPU 아키텍처와 학습 프레임워크에 따라 달라진다. [6]

## 14. Mixed Precision과 Quantization의 차이

BF16, FP8, INT8, INT4 등은 모두 더 적은 bit를 사용하여 숫자를 표현할 수 있다는 공통점이 있다. 그러나 이를 모두 동일한 학습 및 최적화 기법으로 이해해서는 안 된다.

| 개념 | 의미 |
|---|---|
| Floating Point Format | 실수를 표현하는 데이터 형식 |
| Reduced Precision | 낮은 정밀도의 숫자 표현 사용 |
| Mixed Precision | 서로 다른 정밀도를 조합하여 연산 수행 |
| Quantization | 값을 제한된 표현 집합으로 매핑 |

FP32에서 BF16으로 변환하는 것도 넓은 수학적 의미에서는 값을 유한한 표현 집합에 매핑하는 과정이다.

하지만 LLM에서 일반적으로 Quantization이라고 하면 INT8, INT4, NF4 등의 저정밀도 표현과 Scaling 기법을 활용하여 모델의 저장량이나 연산 비용을 줄이는 방법을 의미하는 경우가 많다.

따라서 Quantization을 단순히 bit 수를 줄이는 것이라고만 이해하기보다는, 어떤 표현 형식을 사용하고 원래 값을 어떻게 매핑하며 오차를 어떻게 관리하는지를 함께 고려해야 한다.

INT8, INT4, Scale, Zero Point, PTQ, QAT 및 QLoRA는 별도의 LLM Quantization 글에서 자세히 다룰 예정이다.

## 15. 실제 LLM 학습에서 Precision은 어떻게 결정해야 할까?

| 고려사항 | 확인할 내용 |
|---|---|
| Hardware Support | GPU가 BF16, FP16, FP8 연산을 지원하는가? |
| Memory Capacity | 필요한 학습 메모리를 확보할 수 있는가? |
| Compute Performance | 해당 정밀도에서 연산 커널이 효율적인가? |
| Numerical Stability | Overflow, Underflow, NaN이 발생하는가? |
| Training Performance | Validation Loss 및 평가 성능이 유지되는가? |
| Framework Support | Optimizer, Attention, Distributed Training과 호환되는가? |

BF16을 효율적으로 지원하는 GPU에서 LLM을 학습하는 경우 BF16 Mixed Precision을 우선적으로 고려할 수 있다. BF16 지원이 부족한 환경에서는 FP16과 Loss Scaling을 고려할 수 있다.

FP8은 추가적인 효율 개선 가능성이 있지만, 하드웨어 지원과 Scaling 방식, 학습 안정성을 검증해야 한다.

Precision을 변경할 때는 단순히 GPU 메모리 사용량만 비교하는 것이 아니라 다음 지표를 함께 확인하는 것이 중요하다.

- Peak GPU Memory
- Training Throughput
- Training Loss
- Validation Loss
- Gradient Norm
- Inf / NaN 발생 여부
- 최종 모델 평가 성능

낮은 정밀도를 사용한다는 것은 학습에 필요한 수치 정보를 일부 제한하는 것이므로, 효율과 학습 안정성 사이의 균형이 중요하다.

## Conclusion

FP32, FP16, BF16은 단순히 사용하는 bit 수가 다른 형식이 아니다. Exponent와 Fraction에 bit를 어떻게 할당하는지에 따라 표현 가능한 수의 범위와 정밀도가 달라진다.

BF16은 FP16보다 정밀도가 낮지만 FP32와 유사한 지수 범위를 제공한다. 이 특성은 LLM 학습에서 메모리와 연산 효율을 개선하면서 FP16의 수치적 문제를 완화하는 데 유용하다.

그러나 낮은 정밀도에서는 작은 파라미터 업데이트가 반올림으로 사라질 수 있으며, 민감한 연산에서 정밀도 손실이 발생할 수 있다.

Mixed Precision Training은 낮은 정밀도의 효율성과 높은 정밀도의 수치적 안정성을 함께 활용하는 학습 방법이다.

다음 글에서는 **(4) Gradient Accumulation**을 살펴본다. Micro Batch 단위로 계산한 gradient를 어떻게 누적하는지, 하나의 큰 Batch를 사용한 학습과 언제 동일해지는지, 그리고 LLM에서 유효 토큰 수를 고려한 Loss Normalization이 왜 필요한지 다룰 예정이다.

## References

1. [Google Cloud — Improve Your Model's Performance with BFloat16](https://docs.cloud.google.com/tpu/docs/bfloat16)
2. [Google Cloud — BFloat16: The Secret to High Performance on Cloud TPUs](https://cloud.google.com/blog/products/ai-machine-learning/bfloat16-the-secret-to-high-performance-on-cloud-tpus)
3. [Micikevicius et al. (2018). Mixed Precision Training](https://arxiv.org/abs/1710.03740)
4. [PyTorch — Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html)
5. [PyTorch — Automatic Mixed Precision Examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
6. [NVIDIA Transformer Engine — FP8 Current Scaling](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.16/user-guide/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html)
