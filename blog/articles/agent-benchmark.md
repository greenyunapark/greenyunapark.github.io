---
layout: tech-note
blog_post: true
title: "Agent benchmark의 Task, Harness, Verifier"
description: "모델 자체의 능력과 실행 환경이 벤치마크 결과에 미치는 영향을 구분한다."
category: evaluation
category_label: Evaluation
tags: [agent, benchmark, terminal-bench]
date: 2026-12-09
status: Draft
---
> 이 글은 공개 벤치마크 개념을 설명하는 초안입니다. 회사 내부 정보나 실험 결과를 사용하지 않았습니다.

## Task

Task는 에이전트가 해결해야 할 목표와 초기 환경을 정의한다. 같은 지시문이라도 실행 환경이나 의존성의 차이 때문에 결과가 달라질 수 있다.

## Harness

Harness는 모델 호출과 도구 실행, 관측 결과 전달, 종료 조건을 관리한다. 시스템 프롬프트, 최대 실행 횟수, 시간 제한, 오류 처리 방식 등은 평가 결과에 영향을 줄 수 있다.

## Verifier

Verifier는 실행이 끝났을 때 환경의 최종 상태가 목표를 만족하는지 검사한다. 에이전트의 설명만이 아니라 테스트나 검증 가능한 결과를 기준으로 평가할 수 있다.

## 비교 실험의 주의점

- 모델만 바꿀 때는 동일한 harness와 환경을 유지한다.
- 성공률뿐 아니라 실패 유형과 실행 비용도 기록한다.
- 샘플링이 있는 실험에서는 반복 실행과 불확실성을 고려한다.

## 참고

- [Terminal-Bench](https://www.tbench.ai/)
