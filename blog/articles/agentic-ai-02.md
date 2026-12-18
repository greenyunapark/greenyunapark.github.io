---
layout: tech-note
blog_post: true
training_visuals: true
title: "Agentic AI (2): Agent Harness, Frameworks & Orchestration"
description: "Agent Harness와 Agent Loop의 내부 구조, DSPy와 LangGraph, 오픈소스 Harness, Temporal 및 평가 기반 Agent Engineering."
category: agents
category_label: Agentic AI
tags: [LLM, agents, harness, agent-loop, DSPy, LangGraph, orchestration, Temporal, evaluation, trajectory]
date: 2026-12-19
published_at: "2026-12-19T00:02:11+09:00"
status: Note
permalink: /blog/articles/agentic-ai-02/
---

이전 글에서는 LLM이 Function Calling과 MCP를 통해 외부 도구를 사용하는 방법을 살펴보았다.

그러나 LLM에 도구를 제공하는 것만으로 완전한 AI Agent가 만들어지는 것은 아니다. 모델의 판단을 실제 행동으로 연결하고, 실행 결과를 관리하며, 실패에 대응하는 시스템이 필요하다.

이번 글에서는 Stanford CS329Z: Engineering AI Agents의 Lecture 5, *Frameworks & Orchestration*을 바탕으로 이러한 시스템의 구조와 설계 방법을 살펴본다.

이전 글: [Agentic AI (1): Tool Use, Function Calling & MCP](/blog/articles/agentic-ai-01/).

<style>
.agent-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}
.agent-grid>div,.agent-node{border:1px solid var(--line);background:var(--code);border-radius:8px;padding:11px;text-align:center;line-height:1.6}
.agent-grid strong,.agent-node strong{display:block}
.agent-grid small,.agent-node small{display:block;color:var(--muted)}
.agent-flow{display:flex;flex-wrap:wrap;gap:7px;align-items:center;justify-content:center;margin:8px 0}
.agent-flow .agent-node{flex:1;min-width:95px}
.agent-arrow{text-align:center;color:var(--accent);font-size:19px;font-weight:600}
.agent-vertical{display:grid;gap:2px;max-width:420px;margin:auto}
.agent-vertical .agent-node{padding:8px}
.agent-control{border:1px solid var(--line);border-radius:7px;background:var(--soft);color:var(--ink);padding:8px 13px;margin:6px 4px 0 0}
.agent-control:disabled{opacity:.55;cursor:default}
.agent-terminal{background:#182129;color:#e8eef2;padding:12px;border-radius:8px;min-height:180px;font:12px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.agent-terminal-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.agent-terminal-grid h5{margin:0 0 7px;font-size:13px}
.agent-role-row{display:grid;grid-template-columns:78px 1fr;gap:8px;margin:6px 0;align-items:start}
.agent-role{font-size:11px;font-weight:600;color:var(--accent);background:var(--soft);padding:3px 7px;border-radius:5px}
.agent-trace-item{display:grid;grid-template-columns:minmax(0,1fr) 65px;gap:6px;align-items:center;margin:8px 0}
.agent-trace-item .tv-bar{grid-column:1/-1}
.agent-stages{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:5px}
.agent-stage{border:1px solid var(--line);border-radius:7px;text-align:center;padding:10px 2px;font-size:11px;background:var(--code)}
.agent-stage b{display:block;font-size:17px}
.agent-stage.done{background:var(--soft);color:var(--accent)}
.agent-stage.failed{border-color:#cc7f7a;color:#c75c56}
@media(max-width:550px){.agent-grid{grid-template-columns:1fr}.agent-terminal-grid{grid-template-columns:1fr}.agent-terminal{min-height:110px}.agent-stages{grid-template-columns:repeat(5,minmax(0,1fr))}.agent-stage{font-size:10px}}
</style>

## 1. Three Pillars of AI System Engineering

강의에서는 AI 시스템 엔지니어링의 세 가지 핵심 요소를 제시한다.

<div class="training-viz">
  <h4>Three Pillars of AI System Engineering</h4>
  <div class="agent-grid">
    <div><strong>Data</strong><small>Training Data<br>Rollouts<br>Demonstrations<br>Human Feedback</small></div>
    <div><strong>System / Model</strong><small>Language Model<br>Workflow<br>Agent Harness<br>Tools</small></div>
    <div><strong>Evaluation</strong><small>Pass Rate<br>Exact Match<br>LLM-as-a-Judge<br>Cost / Latency</small></div>
  </div>
  <p class="tv-caption">Stanford CS329Z Lecture 5, pp. 10–12 기반.</p>
</div>

AI 시스템을 개선한다는 것은 반드시 모델의 파라미터를 학습시킨다는 의미는 아니다.

- **Data:** 모델 학습 및 시스템 개선에 사용할 데이터를 구성한다.
- **System:** 모델, 도구, 프롬프트, 실행 구조를 설계한다.
- **Evaluation:** 시스템의 성능과 비용을 측정한다.

예를 들어 Agent의 작업 성공률이 낮다면 SFT를 통해 모델을 개선할 수도 있지만, 도구 인터페이스나 Agent Harness를 수정하여 성능을 개선할 수도 있다.

어떤 접근이 효과적인지는 Evaluation을 통해 판단해야 한다.

## 2. Spectrum of Agency

LLM을 활용하는 시스템은 모델이 실행 흐름을 얼마나 자율적으로 결정하는지에 따라 구분할 수 있다.

<div class="training-viz">
  <h4>Spectrum of Agency</h4>
  <div class="agent-flow"><div class="agent-node"><strong>Model</strong><small>단일 모델 호출</small></div><span class="agent-arrow">→</span><div class="agent-node"><strong>Workflow</strong><small>프로그램이 실행 제어</small></div><span class="agent-arrow">→</span><div class="agent-node"><strong>Agent</strong><small>모델이 행동 결정</small></div></div>
  <p class="tv-caption">낮은 자율성 → 높은 자율성. Lecture 5, p. 14 기반.</p>
</div>

### 2.1. Model

하나의 LLM 호출을 통해 결과를 생성한다.

```text
Input → LLM → Output
```

예를 들어 텍스트 분류, 번역, 요약과 같은 작업이다.

### 2.2. Workflow

여러 모델 호출과 도구를 프로그래밍된 실행 경로에 따라 연결한다.

```text
Email → Extract Date → Validate → Add to Calendar
```

어떤 실행 단계로 이동할지는 주로 개발자가 정의한 로직에 의해 결정된다.

### 2.3. Agent

모델이 현재 상황을 바탕으로 다음 행동을 동적으로 결정한다.

예를 들어 일정 관리 Agent는 사용자의 요청에 따라 기존 일정을 검색하거나, 시간을 변경하거나, 새로운 일정을 추가할 수 있다.

| | Model | Workflow | Agent |
|---|---|---|---|
| 모델 호출 | 일반적으로 한 번 | 여러 번 가능 | 반복적 |
| 실행 경로 | 단순 | 사전 정의 | 동적 결정 |
| 자율성 | 낮음 | 중간 | 높음 |
| 예측 가능성 | 높음 | 상대적으로 높음 | 상대적으로 낮음 |

Agent와 Workflow는 완전히 분리된 개념이라기보다 하나의 연속적인 설계 공간으로 이해할 수 있다.

## 3. What Is an Agent Harness?

Agent Harness는 **LLM이 실제 환경에서 작업을 수행할 수 있도록 지원하고 제어하는 소프트웨어 시스템**이다.

<div class="training-viz">
  <h4>Agent Harness &amp; Environment</h4>
  <div class="agent-vertical">
    <div class="agent-node"><strong>Planning &amp; Reasoning · Memory Management</strong></div>
    <div class="agent-arrow">↓</div>
    <div class="agent-node"><strong>LLM Core</strong></div>
    <div class="agent-arrow">↓</div>
    <div class="agent-node"><strong>Tools &amp; Agent Actions</strong><small>Search · Bash · File I/O · API</small></div>
    <div class="agent-arrow">↓ Act / ↑ Observe</div>
    <div class="agent-node"><strong>Environment</strong><small>Terminal · File System · Browser · Database</small></div>
  </div>
  <p class="tv-caption">Agent Harness의 개념적 구성 — Lecture 5, p. 80 기반.</p>
</div>

Harness는 일반적으로 다음과 같은 기능을 담당한다.

| Component | Role |
|---|---|
| Model Interface | 모델 호출 및 응답 처리 |
| Agent Loop | 반복 실행 관리 |
| Tool Manager | 도구 정의, 검증 및 실행 |
| Context Manager | 모델에 전달할 입력 구성 |
| State Manager | 현재 작업 상태 관리 |
| Runtime | 코드 및 명령어 실행 |
| Error Handling | 오류 감지 및 복구 |
| Guardrails | 권한 및 안전 정책 적용 |
| Logging | 실행 과정 기록 |

중요한 것은 Agent Harness가 LLM의 아키텍처나 모델 학습 방법을 의미하지 않는다는 점이다.

동일한 LLM이라도 서로 다른 Harness와 결합하면 서로 다른 Agent가 될 수 있다.

### Model vs. Harness vs. Environment

| Component | Example | 역할 |
|---|---|---|
| Model | GPT, Claude, Qwen | 행동 결정 |
| Harness | mini-SWE-agent, Terminus-2 | 모델과 환경의 상호작용 관리 |
| Environment | Docker Container | 실제 작업이 이루어지는 공간 |

LLM이 `ls -la`라는 명령어를 생성하면 Harness가 이를 해석하고, Environment에서 실제 명령어가 실행된다. 실행 결과는 다시 Harness를 통해 LLM에 전달된다.

## 4. Agent Loop

Agent Loop는 모델의 판단, 행동, 실행 결과의 관찰을 반복적으로 연결하는 실행 구조이다.

<div class="training-viz">
  <h4>Agent Execution Loop</h4>
  <div class="agent-vertical">
    <div class="agent-node">User Task</div><div class="agent-arrow">↓</div>
    <div class="agent-node">LLM Inference</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Tool Call</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Environment Execution</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Observation</div><div class="agent-arrow">↻ Repeat → LLM Inference</div>
    <div class="agent-node">Finish / Stop</div>
  </div>
  <p class="tv-caption">모델은 관찰된 실행 결과를 바탕으로 다음 행동이나 종료 여부를 결정한다. Harness는 별도의 실행 제한도 적용할 수 있다.</p>
</div>

Agent의 기본 구조는 다음과 같은 Python 의사 코드로 표현할 수 있다.

```python
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": task}
]

for step in range(max_steps):

    response = model.generate(
        messages=messages,
        tools=available_tools
    )

    messages.append(response)

    if not response.tool_calls:
        return response.content

    for tool_call in response.tool_calls:

        result = execute_tool(
            name=tool_call.name,
            arguments=tool_call.arguments
        )

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result
        })

return "Step limit reached"
```

핵심은 반복문과 메시지 기록이다.

모델이 생성한 행동과 환경의 실행 결과를 저장하고, 이를 다음 모델 호출에 활용한다.

이 구조와 관련된 대표적인 연구로는 ReAct(Reasoning and Acting, ICLR 2023)가 있다. ReAct는 추론과 행동을 교차 수행하면서 외부 환경의 정보를 활용하는 방법을 제안한다.

다만 현대의 Agent가 반드시 명시적인 `Thought` 메시지를 출력해야 하는 것은 아니다.

## 5. State, Context and Trajectory

Agent 시스템을 이해하기 위해서는 세 가지 개념을 구분해야 한다.

### 5.1. State

특정 시점의 작업 및 환경 상태를 의미한다.

- 현재 파일 내용
- 작업 디렉터리
- 실행 중인 프로세스
- 완료된 작업
- 테스트 결과
- 사용한 토큰과 실행 시간

### 5.2. Context

특정 시점에 LLM의 입력으로 제공되는 정보이다.

- System Prompt
- User Instruction
- Tool Definitions
- Previous Messages
- Tool Results

Agent가 파일을 수정하면 환경의 State가 변경된다. 하지만 변경된 파일의 내용이 모델의 Context에 자동으로 포함되는 것은 아니다.

### 5.3. Trajectory

Agent가 작업을 수행하는 과정에서 생성된 일련의 행동과 관찰 기록이다.

<div class="training-viz">
  <h4>Coding Agent Trajectory</h4>
  <div class="agent-role-row"><span class="agent-role">user</span><span>프로젝트의 오류를 수정해 줘.</span></div>
  <div class="agent-role-row"><span class="agent-role">assistant</span><code>pytest -q</code></div>
  <div class="agent-role-row"><span class="agent-role">tool</span><span>1 failed: ZeroDivisionError</span></div>
  <div class="agent-role-row"><span class="agent-role">assistant</span><span>오류가 발생한 코드 확인 및 수정</span></div>
  <div class="agent-role-row"><span class="agent-role">tool</span><span>File updated</span></div>
  <div class="agent-role-row"><span class="agent-role">assistant</span><code>pytest -q</code></div>
  <div class="agent-role-row"><span class="agent-role">tool</span><span>5 passed</span></div>
  <div class="agent-role-row"><span class="agent-role">assistant</span><span>오류 수정 및 테스트 통과 완료</span></div>
  <p class="tv-caption">예시: Coding Agent의 작업 수행 기록.</p>
</div>

Trajectory와 Context는 반드시 동일하지 않다.

모든 실행 기록을 저장하더라도 Harness는 그중 일부를 선택하거나 요약하여 모델에 전달할 수 있다.

## 6. Frameworks and Abstraction

강의에서는 Framework의 역할을 PyTorch에 비유한다.

PyTorch를 사용하면 매번 역전파 알고리즘을 직접 구현하지 않아도 된다.

마찬가지로 Agent Framework를 사용하면 모델 호출, 메시지 관리, 도구 실행 및 제어 흐름을 처음부터 구현하지 않고도 AI 시스템을 개발할 수 있다.

하지만 Framework를 사용하더라도 내부에서 어떤 동작이 이루어지는지 이해할 필요가 있다.

대표적인 Framework로 DSPy와 LangGraph가 있다.

## 7. DSPy

DSPy는 LLM 호출을 프로그램의 구성 요소로 정의하고, 데이터와 평가 지표를 기반으로 LLM 프로그램을 최적화할 수 있는 Framework이다.

세 가지 주요 구성 요소가 있다.

<div class="training-viz">
  <h4>DSPy Abstractions</h4>
  <div class="agent-grid">
    <div><strong>Signature — What</strong><small>모델의 입력과 출력을 정의한다.</small></div>
    <div><strong>Module — How</strong><small>정의된 입출력 관계를 수행할 방식을 결정한다.</small></div>
    <div><strong>Optimizer — Improvement</strong><small>평가 지표를 개선하도록 프로그램을 최적화한다.</small></div>
  </div>
  <p class="tv-caption">Lecture 5, p. 22.</p>
</div>

### 7.1. Signature

예를 들어 이메일에서 일정 정보를 추출하는 프로그램을 구성한다고 가정하자.

```python
import dspy

class ExtractEvent(dspy.Signature):
    """Extract event information from an email."""

    email: str = dspy.InputField()

    event_name: str = dspy.OutputField()
    date: str = dspy.OutputField()
    start_time: str = dspy.OutputField()
    duration_minutes: int = dspy.OutputField()
```

Signature는 모델이 어떤 정보를 입력받고 어떤 결과를 반환해야 하는지 정의한다.

### 7.2. Module

Module은 Signature로 정의한 작업을 수행하는 구성 요소이다.

```python
extract = dspy.Predict(ExtractEvent)
result = extract(email=email_text)
```

DSPy에서는 목적에 따라 다양한 Module을 활용할 수 있다.

| Module | 역할 |
|---|---|
| `dspy.Predict` | 기본적인 LLM 호출 |
| `dspy.ChainOfThought` | 추론 과정을 활용한 응답 생성 |
| `dspy.BestOfN` | 여러 후보 중 적합한 결과 선택 |
| `dspy.ReAct` | 도구를 반복적으로 활용하는 Agent |

여러 Module을 연결하면 하나의 복합적인 AI 시스템을 구성할 수 있다.

### 7.3. Optimizer

DSPy의 중요한 특징은 데이터와 평가 지표를 활용하여 프로그램을 최적화할 수 있다는 점이다.

강의에서는 GEPA를 이용해 이메일에서 일정 정보를 추출하는 프로그램을 개선하는 실험을 소개한다.

| Component | Configuration |
|---|---|
| Model | Gemma 3 12B IT |
| Dataset | 일정 정보가 포함된 이메일 50개 |
| Training Set | 30개 |
| Test Set | 20개 |
| Metric | 날짜, 시작 시간, 일정 길이 모두 일치 |
| Optimizer | GEPA |
| Optimization Budget | 최대 100회 metric 호출 |

<div class="training-viz">
  <h4>Event Extraction Accuracy</h4>
  <div class="tv-row"><span>Before</span><div class="tv-bar"><span style="width:55%;background:#94a3b8"></span></div><strong>55%</strong></div>
  <div class="tv-row"><span>After</span><div class="tv-bar"><span style="width:100%;background:#34b98e"></span></div><strong>100%</strong></div>
  <div class="tv-result">11 / 20 → 20 / 20</div>
  <p class="tv-caption">Source: Stanford CS329Z Lecture 5, pp. 37–43. 소규모 강의 시연 결과.</p>
</div>

GEPA는 실패한 예시와 평가 피드백을 바탕으로 프롬프트를 개선하는 방법이다. 위 강의 예시에서는 모델의 가중치를 업데이트하는 SFT가 아니라 프롬프트 수준의 최적화를 통해 성능을 개선하였다.

다만 평가 데이터가 20개뿐이므로 해당 결과를 일반적인 모델 성능 향상으로 확대 해석할 수는 없다.

이 사례는 AI 시스템의 개선이 반드시 모델 재학습을 필요로 하지 않는다는 점을 보여준다.

## 8. LangGraph

LangGraph는 AI 시스템의 실행 흐름을 그래프 구조로 정의하는 Framework이다.

대표적인 구성 요소는 State, Node, Edge이다.

| Component | Role |
|---|---|
| State | 그래프가 공유하는 작업 상태 |
| Node | State를 읽고 변경하는 함수 |
| Edge | Node 사이의 실행 흐름 |
| Conditional Edge | 조건에 따라 다음 Node 결정 |

### 8.1. Workflow as a Graph

강의에서 소개한 일정 관리 시스템을 예로 들어보자.

<div class="training-viz">
  <h4>Calendar Workflow</h4>
  <div class="agent-vertical">
    <div class="agent-node">START</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Extract Event</div><div class="agent-arrow">↓</div>
    <div class="agent-node"><strong>Validate Event</strong><small>Invalid → END</small></div><div class="agent-arrow">↓ Valid</div>
    <div class="agent-node">Select Emoji</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Add to Calendar</div><div class="agent-arrow">↓</div>
    <div class="agent-node">END</div>
  </div>
  <p class="tv-caption">추출된 정보가 유효한 경우에만 일정을 등록하는 Workflow.</p>
</div>

이메일에서 날짜와 일정명 등을 추출한 후, 필요한 정보가 존재하는지 확인한다.

유효한 경우에만 다음 단계로 이동하도록 Conditional Edge를 구성할 수 있다.

### 8.2. Agent as a Graph

Agent Loop도 그래프로 표현할 수 있다.

<div class="training-viz">
  <h4>LangGraph Agent</h4>
  <div class="agent-node"><strong>Shared State / Messages</strong></div>
  <div class="agent-flow"><div class="agent-node">START</div><span class="agent-arrow">→</span><div class="agent-node"><strong>LLM</strong><small>Tool call ↓ / Result ↑</small></div><span class="agent-arrow">→</span><div class="agent-node">END<small>No tool calls</small></div></div>
  <div class="agent-vertical"><div class="agent-arrow">↕</div><div class="agent-node">Tools</div></div>
  <p class="tv-caption">Lecture 5, p. 58의 LangGraph Agent 구조를 재구성.</p>
</div>

- LLM Node: 다음 행동을 결정한다.
- Tools Node: 모델이 요청한 도구를 실행한다.
- Conditional Edge: 도구 호출 여부에 따라 작업을 계속하거나 종료한다.

즉, LangGraph는 앞서 Python 반복문으로 구현한 Agent Loop를 그래프 형태로 추상화할 수 있다.

### DSPy vs. LangGraph

| | DSPy | LangGraph |
|---|---|---|
| 핵심 추상화 | Signature, Module | State, Node, Edge |
| 주요 관점 | LLM 프로그램 구성 및 최적화 | 실행 흐름 및 상태 관리 |
| 평가 기반 개선 | Optimizer 제공 | 별도 평가 시스템과 결합 가능 |
| Agent 구현 | 가능 | 가능 |

두 Framework는 서로 배타적인 개념이 아니며, 서로 다른 수준의 설계 문제를 해결한다.

## 9. Open Source Agent Harnesses

Agent Harness를 설계할 때는 도구, 메모리, 컨텍스트, 실행 환경 등을 결정해야 한다.

강의에서는 서로 다른 설계 철학을 가진 네 가지 오픈소스 Agent를 소개한다.

### 9.1. mini-SWE-agent

최소한의 기능으로 Coding Agent를 구현하는 접근이다.

- Bash를 중심으로 도구 구성
- 선형적인 메시지 기록
- 각 명령을 독립적인 Shell Process에서 실행
- 비교적 간단한 구현 구조

v2의 기본 설정에서는 Function Calling을 통해 Bash Tool을 호출한다.

### 9.2. OpenHands

강의에서 소개한 OpenHands는 이벤트 기반의 실행 기록을 사용한다.

- 각 실행 단계를 Event로 저장
- Event를 바탕으로 모델의 메시지를 재구성
- 지속적인 tmux 터미널 세션 사용
- 반복적인 실패를 감지하여 실행을 종료하는 기능

OpenHands는 단순한 메시지 리스트보다 복잡한 상태 관리 방식을 활용하는 사례이다.

### 9.3. Pi

Pi는 의도적으로 단순한 구조를 추구하는 Coding Agent이다.

강의에서는 read, write, edit, bash 네 가지 기본 도구를 소개한다.

또한 대화 기록을 리스트가 아닌 트리 구조로 관리하여, 이전 작업 지점으로 돌아가 새로운 실행 경로를 구성할 수 있다.

### 9.4. OpenClaw

OpenClaw는 지속적으로 동작하는 개인용 Agent의 사례로 소개된다.

- 일정 주기에 따라 스스로 실행되는 Heartbeat
- 여러 채팅 채널을 관리하는 Gateway
- Markdown 파일을 활용한 정체성 및 메모리 관리
- 장기적인 사용을 위한 메모리 유지

기존 Coding Agent가 사용자의 요청을 받아 작업을 수행하는 데 집중한다면, OpenClaw의 구조는 지속적인 상호작용과 능동적 실행을 고려한다.

| Harness | 주요 설계 특징 |
|---|---|
| mini-SWE-agent | 단순한 실행 루프 |
| OpenHands | 이벤트 기반 상태 관리 |
| Pi | 최소 도구와 분기 가능한 대화 기록 |
| OpenClaw | 지속적 실행과 장기 메모리 |

위 특징은 Lecture 5에서 소개한 구현을 기준으로 한다. 실제 프로젝트의 세부 기능은 버전에 따라 달라질 수 있다.

## 10. Terminal Agent: Persistent vs. Independent Shell

터미널 Agent에서는 명령어를 어떤 방식으로 실행하느냐도 중요한 설계 요소이다.

Terminal-Bench에 사용되는 Terminus-2와 mini-SWE-agent를 비교해 보자.

<div class="training-viz" id="agent-shell-widget">
  <h4>Shell State Simulator</h4>
  <div class="agent-terminal-grid">
    <div><h5>Terminus-2 — Persistent Shell</h5><pre class="agent-terminal" id="agent-shell-persistent">$ pwd
/home/user</pre><p class="tv-caption" id="agent-shell-dir">현재 디렉터리: /home/user</p></div>
    <div><h5>mini-SWE-agent — Independent Shell</h5><pre class="agent-terminal" id="agent-shell-independent">$ pwd
/home/user</pre><p class="tv-caption">다음 실행의 디렉터리: /home/user</p></div>
  </div>
  <button class="agent-control" type="button" id="agent-shell-reset">초기화</button>
  <button class="agent-control" type="button" id="agent-shell-next">cd /app 실행</button>
  <p class="tv-caption" id="agent-shell-note" aria-live="polite">동일한 초기 작업 디렉터리와 지속되는 파일 시스템을 가정한다.</p>
</div>

### Persistent Shell

Terminus-2는 Docker Container 내부의 지속적인 tmux Session에 키 입력을 전달한다.

따라서 다음과 같은 Shell 상태가 호출 사이에도 유지될 수 있다.

- 현재 작업 디렉터리
- 환경 변수
- 활성화된 Python 가상 환경
- 대화형 프로그램 상태

### Independent Shell

mini-SWE-agent는 기본적으로 각각의 명령어를 독립적인 Shell 실행으로 처리한다.

따라서 이전 호출의 `cd`나 `export`는 다음 명령어에 자동으로 적용되지 않는다.

동일한 작업 디렉터리에서 명령어를 실행하려면 다음과 같이 구성할 수 있다.

```bash
cd /app && pytest
```

다만 독립적인 Shell을 사용한다는 것이 매번 새로운 Docker Container를 생성한다는 의미는 아니다.

**Shell State와 Environment State는 서로 다른 개념이다.**

이러한 차이는 Agent가 생성하는 Trajectory에도 영향을 미친다.

## 11. Does the Harness Affect Model Performance?

Agent Benchmark에서 측정되는 성능은 모델 자체의 능력만으로 결정되지 않는다.

<div class="training-formula">Agent Performance = f(Model, Harness, Environment)</div>

강의에서는 Arena의 HarnessTax 연구를 사례로 소개한다.

연구에서는 동일한 모델을 서로 다른 Coding Agent Harness와 결합하여 작업 성공률과 비용을 비교하였다.

<div class="training-viz">
  <h4>Terminal-Bench 2.0 — Claude Haiku 4.5</h4>
  <div class="tv-row"><span>Pi</span><div class="tv-bar"><span style="width:47.8%;background:#34b98e"></span></div><strong>47.8%</strong></div>
  <div class="tv-row"><span>Codex</span><div class="tv-bar"><span style="width:31.1%;background:#60a5fa"></span></div><strong>31.1%</strong></div>
  <div class="tv-row"><span>Claude Code</span><div class="tv-bar"><span style="width:41.1%;background:#e9a34b"></span></div><strong>41.1%</strong></div>
  <table><thead><tr><th>Harness</th><th>Success Rate</th><th>Cost / Rollout</th></tr></thead><tbody><tr><td>Pi</td><td>47.8%</td><td>$0.25</td></tr><tr><td>Codex</td><td>31.1%</td><td>$0.21</td></tr><tr><td>Claude Code</td><td>41.1%</td><td>$0.25</td></tr></tbody></table>
  <p class="tv-caption">Source: HarnessTax (2026), Lecture 5, p. 86. 동일 모델의 Harness별 관측 성공률과 평균 실행 비용. 막대의 최대값은 100%.</p>
</div>

HarnessTax에서는 7개 모델과 3개 Harness의 총 21개 조합을 평가하였다. 각 벤치마크에서 무작위로 선택한 30개 문제를 조합별로 세 번씩 실행하였다.

연구의 전체적인 결과는 Harness에 따른 성공률 차이보다 비용 차이가 더 크게 나타나는 경우가 많았으며, 단순한 Harness도 경쟁력 있는 결과를 보일 수 있다는 것이다.

따라서 모델 비교 실험에서는 다음과 같은 요소를 고려해야 한다.

- Agent Harness 및 버전
- System Prompt
- Tool Interface
- Context Management
- Reasoning Effort
- Step Limit
- Token Budget
- Execution Environment

모델을 고정하고 Harness를 변경하면 Harness의 영향을 분석할 수 있으며, Harness를 고정하고 모델을 변경하면 모델 간 성능 차이를 보다 일관된 조건에서 비교할 수 있다.

## 12. Meta-Harness: Optimizing the Harness Itself

Harness가 Agent의 성능에 영향을 미친다면, Harness 자체를 자동으로 최적화할 수도 있지 않을까?

Meta-Harness(2026)는 이러한 문제를 다루는 연구이다.

<div class="training-viz">
  <h4>Meta-Harness Optimization Loop</h4>
  <div class="agent-vertical">
    <div class="agent-node">Previous Harnesses &amp; Traces</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Propose New Harness Code</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Evaluate Harness + Model</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Store Code, Logs &amp; Scores</div><div class="agent-arrow">↻ Repeat</div>
  </div>
  <p class="tv-caption">Meta-Harness의 외부 최적화 루프 — Lecture 5, p. 87 기반.</p>
</div>

Agent가 이전 Harness의 소스 코드, 실행 기록, 평가 결과를 확인하고 새로운 Harness 코드를 제안한다.

새롭게 생성된 Harness를 평가한 후 결과를 다시 저장한다. 이러한 과정이 반복되면서 더 높은 성능을 달성하는 Harness를 탐색한다.

논문은 TerminalBench-2를 포함한 여러 작업에서 자동으로 탐색한 Harness의 성능 개선을 보고하였다.

여기서 주목할 점은 **최적화의 대상이 모델의 가중치가 아니라 모델을 둘러싼 시스템의 코드**라는 것이다.

| Optimization | Target |
|---|---|
| SFT | Model Weights |
| Prompt Optimization | Instructions |
| Harness Optimization | Execution System |

세 방법 모두 최종 시스템의 성능을 개선하는 데 활용될 수 있다.

## 13. Orchestration & Durable Execution

Agent가 장시간 실행되는 경우에는 모델의 능력뿐만 아니라 실행 인프라의 안정성도 중요하다.

다음과 같은 작업을 생각해 보자.

```text
Step 1: 데이터 수집
Step 2: 데이터 전처리
Step 3: 외부 모델 API 호출
Step 4: 결과 검증
Step 5: 데이터베이스 저장
```

중간에 네트워크 오류가 발생하거나 프로그램이 종료되면 어떻게 해야 할까?

처음부터 모든 과정을 다시 실행하는 것은 비효율적이다.

**Durable Execution**은 실행 진행 상태를 지속적으로 저장하여, 시스템 장애가 발생하더라도 작업을 복구하고 이어서 수행할 수 있도록 하는 개념이다.

강의에서는 Temporal을 대표적인 실행 오케스트레이션 Framework로 소개한다.

### Temporal

| Component | 역할 |
|---|---|
| Workflow | 작업의 전체 실행 절차 |
| Activity | 개별 실행 작업 |
| Worker | Workflow 및 Activity 실행 |
| Task Queue | 실행할 작업 전달 |
| Event History | 실행 기록 및 복구에 필요한 정보 |

<div class="training-viz">
  <h4>Durable Execution Simulator</h4>
  <div class="agent-stages" id="agent-durable-stages">
    <div class="agent-stage done"><b>✓</b>수집</div>
    <div class="agent-stage done"><b>✓</b>전처리</div>
    <div class="agent-stage failed"><b>!</b>API 호출</div>
    <div class="agent-stage"><b>○</b>검증</div>
    <div class="agent-stage"><b>○</b>저장</div>
  </div>
  <div class="tv-result" id="agent-durable-status" aria-live="polite">API Timeout</div>
  <p class="tv-caption" id="agent-durable-note">데이터 수집과 전처리 결과는 실행 기록에 남아 있다.</p>
  <button type="button" class="agent-control" id="agent-durable-toggle">실패한 작업 복구</button>
</div>

Temporal은 실행 이력을 기록하고, 장애가 발생하면 이를 활용해 Workflow의 상태를 재구성한다. LLM이나 외부 API 호출처럼 비결정적인 작업은 일반적으로 Activity로 구성한다.

단, 이메일 전송이나 데이터베이스 등록과 같이 외부 상태를 변경하는 Activity를 재시도하는 경우에는 중복 실행으로 인한 문제가 발생하지 않도록 설계해야 한다. 같은 작업의 재실행이 추가적인 부작용을 만들지 않도록 하는 특성을 Idempotency(멱등성)라고 한다.

## 14. Observability & Telemetry

Agent가 실패했을 때 최종 출력만으로는 실패 원인을 분석하기 어렵다.

예를 들어 Terminal-Bench에서 하나의 문제가 실패했다고 가정하자.

실패 원인은 다음 중 하나일 수 있다.

- 모델이 잘못된 명령어를 생성했다.
- Harness가 Tool Call을 잘못 처리했다.
- Docker Container에서 오류가 발생했다.
- Context가 잘려 필요한 정보가 누락되었다.
- 실행 시간이 초과되었다.

이를 구분하기 위해서는 실행 과정의 관측 가능성(Observability)이 필요하다.

<div class="training-viz">
  <h4>Agent Execution Trace — Failed</h4>
  <div class="agent-trace-item"><span>✓ LLM Call 1</span><strong>1.2s</strong><div class="tv-bar"><span style="width:4%;background:#34b98e"></span></div></div>
  <div class="agent-trace-item"><span>✓ Tool: Read File</span><strong>0.1s</strong><div class="tv-bar"><span style="width:0.33%;background:#34b98e"></span></div></div>
  <div class="agent-trace-item"><span>✓ LLM Call 2</span><strong>0.8s</strong><div class="tv-bar"><span style="width:2.67%;background:#34b98e"></span></div></div>
  <div class="agent-trace-item"><span>! Tool: Run Tests</span><strong>30.0s</strong><div class="tv-bar"><span style="width:100%;background:#d58a82"></span></div></div>
  <div class="tv-result">TimeoutError: execution exceeded 30 seconds</div>
  <p class="tv-caption">가상의 실행 기록 예시 · 총 32.1초. 최종 성공률뿐 아니라 개별 실행 단계와 실패 지점을 기록한다.</p>
</div>

관측해야 하는 대표적인 정보는 다음과 같다.

| Metric / Log | 목적 |
|---|---|
| Model Input & Output | 모델 판단 분석 |
| Tool Calls | 행동 분석 |
| Tool Results | 환경의 응답 확인 |
| Token Usage | 토큰 사용량 추적 |
| Latency | 실행 시간 분석 |
| Errors | 실패 원인 분석 |
| State Changes | 환경의 변화 추적 |

강의에서 소개한 관련 도구는 MLflow, LangSmith, Langfuse이다.

Orchestration이 실행을 안정적으로 관리하는 데 집중한다면, Observability는 실행 과정에서 어떤 일이 발생했는지 이해하는 데 집중한다.

## 15. Agent Trajectory and SFT

Agent Harness는 모델 학습에 사용되는 데이터를 생성하는 과정에도 영향을 미친다.

Teacher Model이 특정 Harness에서 작업을 수행하면, 해당 Harness의 도구 형식과 실행 구조에 맞는 Trajectory가 생성된다.

<div class="training-viz">
  <h4>Trajectory SFT Pipeline</h4>
  <div class="agent-vertical">
    <div class="agent-node">Teacher Model + Harness</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Action / Observation Trajectories</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Filtering &amp; Format Conversion</div><div class="agent-arrow">↓</div>
    <div class="agent-node">Student Model SFT</div>
  </div>
</div>

여기서 구분해야 하는 개념이 Scaffold Prompt와 Chat Template이다.

- **Scaffold Prompt:** Agent의 역할과 행동 방식을 안내하는 프롬프트
- **Chat Template:** 메시지와 Tool Call을 모델 입력 형식으로 변환하는 규칙
- **Agent Harness:** 모델 호출과 실제 도구 실행을 관리하는 시스템

Teacher의 Trajectory를 생성한 Harness와 Student의 추론 환경이 다르다면 다음과 같은 차이를 고려해야 한다.

- Tool Call의 형식
- Tool Result의 형식
- Shell State의 유지 여부
- 모델별 Chat Template
- 작업 종료 방식

따라서 Agent Trajectory를 활용한 SFT에서는 데이터의 품질뿐만 아니라 학습과 추론 환경 사이의 정합성도 중요한 요소가 된다.

## 16. Best Practices for Agent Engineering

강의에서는 Agent Engineering의 설계 원칙을 다음과 같이 정리한다.

### Keep It Simple

모든 작업을 Agent로 구현할 필요는 없다.

실행 절차가 명확하다면 Workflow가 비용과 안정성 측면에서 더 적합할 수 있다.

### Make Failures Observable and Recoverable

실패 원인을 확인할 수 있도록 모델의 호출, 도구 실행, 상태 변화를 기록한다.

또한 Timeout, Retry Limit, Token Budget 등을 정의하여 실패 시 복구하거나 안전하게 종료할 수 있도록 한다.

### Run Evaluations

시스템의 설계 결정을 평가 결과에 기반하여 내린다.

일반적인 Coding Benchmark에서 높은 점수를 받는 것보다 실제 사용 목적을 반영하는 Domain-specific Evaluation이 더 중요할 수도 있다.

### Understand the Abstraction

Framework를 사용하면 개발 과정이 단순해지지만, 내부 시스템에 대한 이해가 부족하면 오류가 발생했을 때 원인을 찾기 어렵다.

결국 Agent Engineering은 반복적인 개선 과정이다.

<div class="training-viz">
  <h4>Agent Engineering Cycle</h4>
  <div class="agent-flow"><div class="agent-node">Build</div><span class="agent-arrow">→</span><div class="agent-node">Run</div><span class="agent-arrow">→</span><div class="agent-node">Evaluate</div><span class="agent-arrow">→</span><div class="agent-node">Improve</div></div>
  <div class="agent-arrow">↻ Repeat</div>
  <p class="tv-caption">Lecture 5, p. 130.</p>
</div>

## Conclusion

AI Agent는 LLM, Tool, Environment, 그리고 이들을 연결하는 실행 시스템으로 구성된다.

Agent Harness는 모델의 판단을 실제 행동으로 연결하며, Agent Loop는 행동과 관찰을 반복한다.

DSPy와 LangGraph는 이러한 AI 시스템을 구현하기 위한 서로 다른 추상화를 제공한다. Temporal과 Observability Framework는 시스템의 안정적인 실행 및 실패 분석을 지원한다.

따라서 효과적인 AI Agent를 개발하기 위해서는 모델의 성능을 개선하는 것뿐만 아니라 실행 구조, 데이터, 평가, 비용 및 안정성을 함께 고려해야 한다.

## References

1. [Stanford CS329Z: Engineering AI Agents](https://cs329z.stanford.edu/) — Lecture 5: Frameworks & Orchestration (2026).
2. [ReAct: Synergizing Reasoning and Acting in Language Models (ICLR 2023)](https://arxiv.org/abs/2210.03629)
3. [DSPy](https://dspy.ai/) · [GEPA](https://dspy.ai/current/tutorials/gepa_ai_program/)
4. [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)
5. [mini-SWE-agent](https://mini-swe-agent.com/) · [v2 Migration Guide](https://mini-swe-agent.com/latest/advanced/v2_migration/)
6. [Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces](https://arxiv.org/abs/2601.11868)
7. [HarnessTax: How Much Does the Harness Matter for Coding Agents? (2026)](https://arena.ai/blog/coding-agents-harness-tax)
8. [Meta-Harness: End-to-End Optimization of Model Harnesses (2026)](https://arxiv.org/abs/2603.28052)
9. [Temporal Documentation](https://docs.temporal.io/)

<script>
(function(){
  "use strict";
  const shell = document.getElementById("agent-shell-widget");
  if(shell){
    const persistent=document.getElementById("agent-shell-persistent");
    const independent=document.getElementById("agent-shell-independent");
    const next=document.getElementById("agent-shell-next");
    const reset=document.getElementById("agent-shell-reset");
    const dir=document.getElementById("agent-shell-dir");
    const note=document.getElementById("agent-shell-note");
    const cmds=["$ cd /app","$ pwd","$ touch /app/test.txt","$ ls /app"];
    const actions=["cd /app 실행","pwd 실행","파일 생성","파일 확인","실행 완료"];
    let step=0;
    function render(){
      let a=["$ pwd","/home/user"],b=["$ pwd","/home/user"];
      cmds.slice(0,step).forEach((cmd,i)=>{
        a.push(cmd);b.push(cmd);
        if(i===1){a.push("/app");b.push("/home/user");}
        if(i===3){a.push("test.txt");b.push("test.txt");}
      });
      persistent.textContent=a.join("\n");
      independent.textContent=b.join("\n");
      dir.textContent="현재 디렉터리: "+(step>0?"/app":"/home/user");
      next.textContent=actions[step]; next.disabled=step===4;
      note.textContent=step<2?"동일한 초기 작업 디렉터리와 지속되는 파일 시스템을 가정한다.":step<4?"Terminus-2는 현재 디렉터리를 유지하지만 mini-SWE-agent는 다음 명령을 새 Shell에서 실행한다.":"Shell State 유지 여부와 관계없이, 동일한 파일 시스템에서 생성한 파일은 유지된다.";
    }
    next.addEventListener("click",()=>{step=Math.min(4,step+1);render();});
    reset.addEventListener("click",()=>{step=0;render();});
    render();
  }
  const toggle=document.getElementById("agent-durable-toggle");
  if(toggle){
    let failed=true;
    const stages=[...document.querySelectorAll("#agent-durable-stages .agent-stage")];
    const status=document.getElementById("agent-durable-status");
    const note=document.getElementById("agent-durable-note");
    toggle.addEventListener("click",()=>{
      failed=!failed;
      stages.forEach((stage,i)=>{
        stage.classList.toggle("done",!failed||i<2);
        stage.classList.toggle("failed",failed&&i===2);
        stage.querySelector("b").textContent=!failed||i<2?"✓":i===2?"!":"○";
      });
      status.textContent=failed?"API Timeout":"Workflow Completed";
      note.textContent=failed?"데이터 수집과 전처리 결과는 실행 기록에 남아 있다.":"기록된 이전 작업 결과를 활용하여 실패 지점부터 실행을 복구했다.";
      toggle.textContent=failed?"실패한 작업 복구":"장애 발생 시뮬레이션";
    });
  }
})();
</script>
