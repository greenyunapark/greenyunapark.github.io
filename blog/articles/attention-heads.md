---
layout: tech-note
blog_post: true
title: "MHA, MQA, GQA: Attention head의 차이"
description: "Query head와 key/value head를 구분하고 KV cache의 메모리 비용을 이해한다."
category: architecture
category_label: Architecture
tags: [transformer, attention, kv-cache]
date: 2026-12-09
status: Draft
---
> 이 글은 블로그 구성을 확인하기 위한 초안입니다.

## Attention head의 구성

Multi-head attention(MHA)은 각 query head에 대응하는 key/value head를 사용한다. Multi-query attention(MQA)은 여러 query head가 하나의 key/value head를 공유한다. Grouped-query attention(GQA)은 query head를 여러 그룹으로 나누고 그룹별로 key/value head를 공유한다.

| 방식 | Query head 수 | Key/value head 수 (예시) |
|---|---:|---:|
| MHA | 32 | 32 |
| GQA | 32 | 8 |
| MQA | 32 | 1 |

## KV cache

Autoregressive decoding에서는 이전 토큰의 key와 value를 저장해 반복 계산을 줄인다. 다른 조건이 같다면 cache 크기는 key/value head 수에 비례한다. 따라서 GQA는 MHA보다 cache 메모리를 줄일 수 있다. 실제 속도는 커널 구현과 하드웨어 등에도 영향을 받는다.

## 참고 논문

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
