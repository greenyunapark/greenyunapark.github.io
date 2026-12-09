---
layout: tech-note
blog_post: true
title: "Effective Batch Size와 Gradient Accumulation"
description: "메모리 제약 아래에서 batch size를 늘리는 방법과 optimizer update의 관계."
category: post-training
category_label: Post-training
tags: [training, batch-size, pytorch]
date: 2026-12-09
status: Draft
---
> 이 글은 블로그 구성을 확인하기 위한 초안입니다.

## Effective batch size

데이터 병렬 학습에서 각 GPU가 처리하는 micro-batch size가 같고, gradient accumulation을 동일하게 적용한다면 한 번의 optimizer update에 사용하는 샘플 수는 다음과 같다.

`effective batch size = micro batch per GPU × data-parallel world size × accumulation steps`

예를 들어 GPU 2개에서 각 micro-batch가 4이고 accumulation steps가 8이면 effective batch size는 64다. Tensor parallelism의 GPU 개수를 그대로 곱하면 안 된다.

## Gradient accumulation

메모리에 들어가는 작은 batch를 순차적으로 계산하고 gradient를 누적한 뒤 한 번만 optimizer를 업데이트한다. 동일한 크기의 micro-batch를 가정하면 loss를 accumulation steps로 나누어 평균 gradient를 맞출 수 있다. 마지막 불완전한 accumulation window나 가변 토큰 수는 별도 처리가 필요하다.

## 실제로 확인할 것

- GPU 메모리와 처리량
- optimizer step 수와 learning rate schedule
- 토큰 수 기준의 손실 정규화
- 동일한 평가 데이터에 대한 성능

## 참고

- [Hugging Face: Gradient accumulation](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)
