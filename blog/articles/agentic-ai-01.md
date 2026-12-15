---
layout: tech-note
blog_post: true
training_visuals: true
title: "Agentic AI (1): Tool Use, Function Calling & MCP"
description: "LLM의 Tool Use부터 REST API, JSON Schema, Function Calling, MCP의 구조와 실행 과정, Agent Harness 및 도구 사용 평가까지."
category: agents
category_label: Agentic AI
tags: [LLM, agents, tool-use, function-calling, MCP, JSON-schema, harness, evaluation]
date: 2026-12-15
published_at: "2026-12-15T23:28:51+09:00"
status: Note
permalink: /blog/articles/agentic-ai-01/
---

LLM은 기본적으로 입력된 토큰을 바탕으로 다음 토큰을 예측하는 모델이다. 그러나 최근의 AI Agent는 웹을 검색하고, 코드를 실행하고, 데이터베이스에 접근하며, 외부 시스템의 상태를 변경할 수도 있다.

이러한 기능은 LLM 자체의 언어 생성 능력만으로 구현되는 것이 아니다. LLM이 외부 시스템과 상호작용할 수 있도록 하는 Tool Use가 필요하다.

이번 글에서는 Stanford CS 329Z: Engineering AI Agents의 Lecture 4를 바탕으로 다음 내용을 살펴본다.

- LLM은 왜 Tool을 필요로 하는가?
- Tool과 API는 무엇인가?
- LLM은 실제로 어떻게 함수를 호출하는가?
- Function Calling과 JSON Schema는 어떤 관계인가?
- MCP는 기존 Function Calling의 어떤 문제를 해결하는가?
- Tool Use 과정에서 Agent Harness는 어떤 역할을 하는가?

## 1. Why Tools?

LLM은 크게 세 가지 측면에서 한계를 가진다.

### 1.1. Computational Limitations

LLM은 학습된 확률분포를 바탕으로 다음 토큰을 생성한다.

수학적 연산이나 논리적 추론에 관한 패턴을 학습할 수는 있지만, 모든 계산을 정확하게 수행하도록 보장된 시스템은 아니다.

예를 들어 다음과 같은 연산을 생각해 보자.

17,423 × 892

LLM은 직접 답을 생성할 수도 있지만, 계산기를 사용하면 결정론적인 연산을 통해 정확한 결과를 얻을 수 있다.

이처럼 정확한 계산이 필요한 작업에서는 외부 도구를 활용하는 것이 유용하다.

### 1.2. Knowledge Limitations

LLM의 파라미터에는 학습 데이터를 통해 습득한 정보가 저장되어 있다.

그러나 다음과 같은 정보는 모델이 알지 못할 수 있다.

- 학습 데이터에 포함되지 않은 정보
- 학습 이후에 발생한 사건
- 개인 또는 기업의 비공개 데이터
- 실시간으로 변화하는 정보

이러한 문제는 Web Search, Retrieval, Database Query 등의 도구를 활용하여 보완할 수 있다.

### 1.3. Interaction Limitations

LLM은 기본적으로 언어를 생성하는 모델이므로, 그 자체로 외부 시스템의 상태를 변경하지는 못한다.

예를 들어 다음과 같은 작업을 수행하려면 외부 시스템에 접근해야 한다.

- 이메일 전송
- 일정 등록
- 파일 생성 및 수정
- 데이터베이스 업데이트
- 터미널 명령 실행

강의에서는 이러한 한계를 LLM이 계산하기 어려운 것, 학습 과정에서 접하지 못한 것, 직접 접근할 수 없는 것으로 구분한다.

| Limitation | Example | Tool |
|---|---|---|
| Computation | 복잡한 수학적 연산 | Calculator, Code Interpreter |
| Knowledge | 최신 뉴스, 비공개 문서 | Web Search, Retrieval |
| Interaction | 이메일 전송, 파일 수정 | External API, Terminal |
| Live State | 현재 시간, 실시간 가격 | Live API, Sensor |

Tool Use는 LLM의 능력을 외부 시스템으로 확장하는 방법이라고 볼 수 있다.

## 2. What Are Tools?

강의에서 소개한 Wang et al. (2024)의 정의에 따르면, LLM이 사용하는 Tool은 모델 외부에서 실행되는 프로그램에 접근하기 위한 함수 인터페이스이다.

여기서 중요한 점은 **LLM이 직접 프로그램을 실행하는 것이 아니라, 프로그램을 실행하기 위한 호출 정보를 생성한다는 것**이다.

예를 들어 다음과 같은 계산 함수가 있다고 가정하자.

```python
def multiply(a: int, b: int) -> int:
    return a * b
```

사용자가 다음과 같이 질문한다.

```text
17,423 × 892를 계산해 줘.
```

LLM은 다음과 같은 호출 정보를 생성할 수 있다.

```json
{
  "name": "multiply",
  "arguments": {
    "a": 17423,
    "b": 892
  }
}
```

외부 실행 환경은 이 정보를 해석하여 실제 Python 함수를 호출한다.

```python
result = multiply(17423, 892)
```

실행 결과는 다음과 같다.

```text
15541316
```

이 결과를 다시 LLM에 전달하면 LLM은 이를 활용하여 최종 답변을 생성한다.

이 과정에서 LLM의 역할은 도구를 선택하고 입력값을 결정하는 것이며, 실제 연산은 외부 프로그램이 수행한다.

## 3. Tool Use의 전체 과정

일반적인 Tool Use 과정은 다음과 같이 구성된다.

1. 사용자의 요청이 LLM에 전달된다.
2. LLM에 사용 가능한 도구 목록과 설명이 제공된다.
3. LLM이 필요한 도구와 인자를 결정한다.
4. 외부 실행 환경이 호출 정보의 유효성을 검증한다.
5. 해당 도구를 실행한다.
6. 실행 결과를 LLM에 반환한다.
7. LLM이 결과를 활용하여 답변하거나 다음 도구를 호출한다.

<div class="training-viz" data-viz="toolCalling" data-title="Tool Calling Simulator">User Request → LLM Tool Selection → Validation &amp; Dispatch → External Tool → Tool Result → Final Response.</div>

단순한 질문에서는 도구를 한 번 호출하는 것으로 작업이 끝날 수 있다.

하지만 복잡한 Agent Task에서는 도구 호출과 결과 관찰이 여러 차례 반복된다.

예를 들어 특정 파일의 오류를 수정하는 Coding Agent는 다음과 같이 동작할 수 있다.

```text
User Request
    ↓
Read File
    ↓
Observe File Contents
    ↓
Modify File
    ↓
Run Tests
    ↓
Observe Test Results
    ↓
Fix Remaining Errors
    ↓
Final Response
```

이처럼 도구를 호출하고 실행 결과를 바탕으로 다음 행동을 결정하는 반복적인 과정은 Agent Loop의 핵심을 구성한다.

## 4. API란 무엇인가?

API는 Application Programming Interface의 약자로, 서로 다른 소프트웨어가 기능이나 데이터를 사용할 수 있도록 정의한 인터페이스이다.

예를 들어 기상 정보를 제공하는 서비스는 외부 프로그램이 특정 지역의 날씨를 조회할 수 있도록 API를 제공할 수 있다.

API를 사용하는 프로그램은 기상 정보가 내부적으로 어떻게 수집되고 처리되는지 모두 알 필요가 없다.

정해진 인터페이스를 통해 요청을 보내고 응답을 받으면 된다.

API가 반드시 인터넷을 통해 호출되는 것은 아니다.

Python 라이브러리의 함수, 운영체제의 기능, 웹 서비스의 HTTP 인터페이스도 넓은 의미에서 API에 해당한다.

Tool은 이러한 API나 외부 프로그램의 기능을 LLM이 활용할 수 있도록 노출한 형태일 수 있다.

## 5. REST API

REST는 Representational State Transfer의 약자로, 분산 시스템을 설계하기 위한 아키텍처 스타일이다.

일반적인 REST API는 HTTP를 이용해 리소스에 접근한다.

예를 들어 날씨를 조회하는 가상의 API가 있다고 가정하자.

```http
GET /v1/weather?city=Seoul
```

서버는 요청에 대한 응답을 반환한다.

```json
{
  "temperature": 12,
  "unit": "celsius",
  "condition": "cloudy"
}
```

대표적인 HTTP Method는 다음과 같다.

| Method | 일반적인 용도 |
|---|---|
| GET | 리소스 조회 |
| POST | 리소스 생성 또는 처리 요청 |
| PUT | 리소스 생성 또는 전체 교체 |
| PATCH | 리소스 부분 수정 |
| DELETE | 리소스 삭제 |

### 5.1. LLM이 REST API를 직접 사용한다면?

LLM이 HTTP 요청을 직접 구성하려면 다음과 같은 정보를 알아야 한다.

- API의 URL
- HTTP Method
- Parameter의 이름 및 형식
- 인증 방식
- 응답 데이터 구조

이러한 정보를 잘못 이해하면 존재하지 않는 URL을 생성하거나 잘못된 인자를 전달할 수 있다.

REST API도 OpenAPI Specification을 통해 기계가 읽을 수 있는 형태로 정의할 수 있다.

그러나 API가 존재한다는 사실만으로 LLM이 해당 API를 적절하게 호출할 수 있는 것은 아니다. API 정보를 모델에 제공하고 실행을 관리하는 추가적인 시스템이 필요하다.

## 6. Function Calling

Function Calling은 LLM이 자연어 답변뿐만 아니라 특정 함수의 호출에 필요한 구조화된 정보를 생성할 수 있도록 하는 방식이다.

일반적인 Function Calling에서는 사용 가능한 함수의 이름, 설명, 입력 인자의 구조를 모델에 제공한다.

예를 들어 현재 날씨를 조회하는 함수를 다음과 같이 정의할 수 있다.

```json
{
  "name": "get_weather",
  "description": "Get the current weather for a city.",
  "parameters": {
    "type": "object",
    "properties": {
      "city": {
        "type": "string",
        "description": "Name of the city"
      }
    },
    "required": ["city"],
    "additionalProperties": false
  }
}
```

사용자가 서울의 날씨를 질문하면 LLM은 다음과 같은 정보를 출력할 수 있다.

```json
{
  "name": "get_weather",
  "arguments": {
    "city": "Seoul"
  }
}
```

위 예시는 Function Calling의 공통적인 개념을 설명하기 위해 단순화한 것이다. 실제 메시지 형식은 모델 제공자의 API에 따라 달라질 수 있다.

### 6.1. Function Calling은 실제 함수 실행인가?

Function Calling이라는 이름 때문에 모델이 직접 함수를 실행한다고 생각할 수 있다.

하지만 애플리케이션이 실행을 담당하는 일반적인 Function Calling에서는 모델이 함수 이름과 인자를 생성하고, 실제 호출은 애플리케이션이 처리한다.

```python
available_tools = {
    "get_weather": get_weather,
    "multiply": multiply
}

# Parsed and validated model output
tool_name = tool_call["name"]
arguments = tool_call["arguments"]

result = available_tools[tool_name](**arguments)
```

이러한 과정을 Function Dispatch라고 볼 수 있다.

실제 구현에서는 실행 전에 도구의 존재 여부, 입력값의 유효성, 접근 권한 등을 확인해야 한다.

일부 모델 제공자는 웹 검색이나 코드 실행 등의 내장 도구를 직접 제공하기도 한다. 이 경우에도 실제 도구 실행은 모델의 신경망 내부가 아닌 별도의 실행 시스템에서 이루어진다.

## 7. JSON과 JSON Schema

Function Calling을 이해하기 위해서는 JSON과 JSON Schema를 구분할 필요가 있다.

### 7.1. JSON

JSON은 JavaScript Object Notation의 약자로, 구조화된 데이터를 표현하고 전달하기 위한 텍스트 형식이다.

```json
{
  "city": "Seoul",
  "unit": "celsius"
}
```

위 JSON은 도시와 온도 단위라는 데이터를 표현한다.

### 7.2. JSON Schema

JSON Schema는 JSON 데이터가 어떤 구조와 조건을 만족해야 하는지를 정의한다.

```json
{
  "type": "object",
  "properties": {
    "city": {
      "type": "string"
    },
    "unit": {
      "type": "string",
      "enum": ["celsius", "fahrenheit"]
    }
  },
  "required": ["city"],
  "additionalProperties": false
}
```

이 Schema의 의미는 다음과 같다.

| Field | Meaning |
|---|---|
| type | 데이터의 자료형 |
| properties | 허용된 속성과 각 속성의 정의 |
| required | 반드시 포함해야 하는 속성 |
| enum | 허용되는 값의 집합 |
| additionalProperties | 정의되지 않은 속성의 허용 여부 |

예를 들어 다음 입력은 Schema의 조건을 만족한다.

```json
{
  "city": "Seoul",
  "unit": "celsius"
}
```

반면 다음 입력은 조건을 만족하지 않는다.

```json
{
  "city": 123,
  "unit": "kelvin"
}
```

city는 문자열이어야 하고, unit은 celsius 또는 fahrenheit 중 하나여야 하기 때문이다.

<div class="training-viz" data-viz="schemaValidator" data-title="Function Arguments Validator">city: string, unit: celsius or fahrenheit.</div>

JSON이 실제 데이터라면 JSON Schema는 해당 데이터가 따라야 하는 규칙이다.

다만 Schema를 모델에 전달하는 것만으로 모든 출력이 정확해지는 것은 아니다.

모델의 출력을 별도로 검증하거나, 지원되는 경우 Schema 기반의 구조화된 출력 생성 기능을 사용할 수 있다.

또한 구조적으로 올바른 인자가 의미적으로도 올바르다는 보장은 없다.

서울의 날씨를 질문했는데 모델이 Tokyo라는 도시를 선택했다면 Schema는 만족하지만 잘못된 호출이다.

## 8. Function Calling의 한계

Function Calling을 사용하면 LLM이 도구의 입력 구조를 이해하고 호출 정보를 생성하기 쉬워진다.

하지만 다양한 모델과 애플리케이션에서 동일한 외부 도구를 사용하려면 여전히 통합 작업이 필요하다.

예를 들어 다음과 같은 상황을 가정하자.

- 3개의 AI Application
- 4개의 외부 서비스
- 각 Application이 각 서비스를 개별적으로 연결

공통 인터페이스가 없다면 최대 3 × 4 = 12개의 개별 연결을 구현해야 할 수 있다.

각 Application에서 도구를 정의하고 인증, 실행, 응답 처리 등을 별도로 구현하기 때문이다.

이러한 문제를 일반화하여 M × N Integration Problem이라고 볼 수 있다.

모든 애플리케이션과 모든 외부 서비스가 공통 프로토콜을 사용한다면, 이상적으로는 연결 인터페이스를 M + N개의 구현으로 분리할 수 있다.

물론 실제 환경에서는 인증, 기능 지원, 서비스별 설정 등의 추가 작업이 여전히 필요하다.

<div class="training-viz" data-viz="integrationProblem" data-title="Integration Problem">M × N custom integrations vs. M + N reusable protocol implementations (idealized).</div>

MCP는 이러한 통합 문제를 완화하기 위해 등장한 표준 프로토콜이다.

## 9. Model Context Protocol (MCP)

MCP는 Model Context Protocol의 약자로, AI Application이 외부 데이터 및 도구와 상호작용할 수 있도록 정의한 개방형 표준 프로토콜이다.

Anthropic이 2024년 11월 25일 공개하였다.

MCP를 사용하면 외부 서비스는 표준화된 방식으로 기능을 제공하고, MCP를 지원하는 AI Application은 해당 기능에 접근할 수 있다.

예를 들어 파일 시스템, 데이터베이스, GitHub, 일정 관리 시스템 등을 각각 MCP Server로 노출할 수 있다.

MCP를 이해할 때 주의해야 할 점은 다음과 같다.

- MCP는 새로운 LLM 아키텍처가 아니다.
- MCP는 모델을 학습시키는 방법이 아니다.
- MCP는 Function Calling을 대체하기 위한 모델 출력 형식이 아니다.
- MCP는 애플리케이션과 외부 도구 사이의 연결을 표준화하는 프로토콜이다.

따라서 Function Calling과 MCP는 서로 경쟁하는 개념이라기보다 서로 다른 계층의 문제를 해결한다.

## 10. MCP Architecture

MCP는 기본적으로 Host, Client, Server로 구성된다.

### 10.1. MCP Host

LLM과 사용자 인터페이스를 포함하는 AI Application이다.

Host는 사용자의 요청을 처리하고 모델과 도구 사이의 상호작용을 관리한다.

### 10.2. MCP Client

Host 내부에서 MCP Server와의 통신을 담당하는 구성 요소이다.

일반적으로 Host는 각각의 Server와 통신하기 위한 Client 연결을 관리한다.

MCP Client는 LLM 자체와 동일한 개념이 아니다.

### 10.3. MCP Server

외부 도구, 데이터 및 기능을 MCP 프로토콜을 통해 제공하는 프로그램이다.

MCP Server는 로컬 환경에서 실행될 수도 있고 원격 환경에서 실행될 수도 있다.

예를 들어 다음과 같이 구성할 수 있다.

```text
MCP Host (AI Application)
│
├── MCP Client A
│       └── File System Server
│
├── MCP Client B
│       └── Database Server
│
└── MCP Client C
        └── Weather Server
                └── External Weather API
```

이때 Weather Server는 실제 날씨 정보를 자체적으로 관리할 필요가 없다.

기존 Weather API를 호출하고 해당 결과를 MCP 형식으로 반환하는 역할을 수행할 수 있다.

## 11. MCP의 주요 구성 요소

MCP Server는 대표적으로 세 가지 종류의 기능을 제공할 수 있다.

| Primitive | Role | Example |
|---|---|---|
| Tools | 실행 가능한 기능 | 파일 수정, 검색, 계산 |
| Resources | 참조할 수 있는 데이터 | 문서, 파일, 데이터베이스 정보 |
| Prompts | 재사용 가능한 메시지 템플릿 | 코드 리뷰, 문서 분석 |

Tools는 모델이 외부 기능의 실행을 요청할 수 있게 한다.

Resources는 애플리케이션이 필요한 데이터를 읽어 모델의 Context 등에 활용할 수 있게 한다.

Prompts는 특정 작업에 사용할 메시지 템플릿을 제공한다.

이번 글에서는 Tool Use와 직접적으로 관련된 Tools를 중심으로 살펴본다.

## 12. MCP Tool Discovery: tools/list

MCP의 특징 중 하나는 연결된 Server가 제공하는 도구를 실행 시점에 확인할 수 있다는 것이다.

MCP 통신은 JSON-RPC 기반의 메시지를 사용한다.

예를 들어 Client는 초기화 및 기능 협상을 완료한 후 Server에 다음과 같은 요청을 보낼 수 있다.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/list"
}
```

Server는 사용할 수 있는 도구 목록을 반환한다.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "name": "weather_current",
        "description": "Get the current weather.",
        "inputSchema": {
          "type": "object",
          "properties": {
            "location": {
              "type": "string"
            }
          },
          "required": ["location"]
        }
      }
    ]
  }
}
```

도구의 이름, 설명, 입력 Schema를 실행 시점에 확인할 수 있으므로 Host가 모든 도구의 세부 정보를 코드에 직접 작성해야 하는 부담을 줄일 수 있다.

다만 tools/list는 이미 연결된 MCP Server가 제공하는 도구를 조회하는 기능이다.

인터넷에 존재하는 모든 MCP Server를 자동으로 찾아 연결한다는 의미는 아니다.

## 13. MCP Tool Execution: tools/call

Host가 모델에 도구 정보를 제공하면 모델은 사용자의 요청에 적합한 도구와 인자를 선택할 수 있다.

MCP Client는 이 호출 정보를 MCP 요청으로 변환하여 Server에 전달한다.

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "weather_current",
    "arguments": {
      "location": "Seoul"
    }
  }
}
```

MCP Server는 해당 도구를 실행하고 결과를 반환한다.

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "Seoul: 12°C, cloudy."
      }
    ]
  }
}
```

Host는 이 결과를 모델이 사용할 수 있는 형태로 전달한다.

LLM은 해당 결과를 바탕으로 자연어 답변을 생성하거나 추가적인 도구 호출을 결정할 수 있다.

위 날씨 정보는 프로토콜을 설명하기 위한 가상의 값이다.

## 14. REST API, Function Calling, MCP의 관계

Stanford 강의에서는 외부 도구를 사용하는 인터페이스의 발전을 세 가지 관점에서 설명한다.

| Interface | 주요 역할 |
|---|---|
| REST API | 소프트웨어가 외부 서비스에 접근하는 인터페이스 |
| Function Calling | 모델이 도구 이름과 인자를 생성하는 인터페이스 |
| MCP | AI Application과 외부 기능 제공자 사이의 표준 통신 |

REST API, Function Calling, MCP는 하나의 시스템에서 동시에 사용될 수 있다.

예를 들어 날씨를 조회하는 AI Agent의 실행 과정은 다음과 같다.

```text
User
  ↓
LLM
  ↓ Function Calling
Agent Host
  ↓ MCP Client
MCP Server
  ↓ REST API
Weather Service
```

<div class="training-viz" data-viz="toolLayers" data-title="Function Calling, MCP &amp; REST API">LLM → Function Calling → Agent Host → MCP Client → MCP Server → REST API.</div>

1. LLM이 날씨를 조회해야 한다고 판단한다.
2. Function Calling으로 도구 이름과 인자를 생성한다.
3. Host가 MCP Client를 통해 MCP Server에 요청을 전달한다.
4. MCP Server는 실제 Weather REST API를 호출한다.
5. 결과가 MCP Server와 Host를 거쳐 LLM에 반환된다.

이처럼 세 가지 인터페이스는 각각 다른 계층에서 동작한다.

## 15. 기존 API를 MCP Server로 연결하기

MCP Server를 구축하기 위해 기존 서비스를 모두 새롭게 개발해야 하는 것은 아니다.

강의에서는 기존 Course LMS의 REST API를 MCP Tool로 연결하는 예시를 소개한다.

| Existing REST Route | MCP Tool |
|---|---|
| GET /assignments | list_assignments |
| GET /submissions | get_submissions |
| POST /grade | post_grade |

기존 API의 OpenAPI Specification을 활용하여 MCP Server를 구성하는 방법도 존재한다.

즉, 이미 존재하는 서비스의 기능을 유지하면서 AI Application이 표준화된 방식으로 접근할 수 있는 계층을 추가할 수 있다.

이것이 MCP가 기존 소프트웨어 생태계와 연결될 수 있는 이유 중 하나이다.

## 16. Agent Harness는 어떤 역할을 하는가?

Function Calling과 MCP만으로 완전한 Agent가 구성되는 것은 아니다.

모델이 생성한 호출 정보를 해석하고, 실제로 실행하고, 결과를 다시 모델에 전달하며, 전체 작업의 진행을 관리하는 시스템이 필요하다.

이러한 실행 및 관리 계층을 Agent Harness라고 부를 수 있다.

일반적인 Agent Harness는 다음과 같은 역할을 담당한다.

- 모델 호출 및 Context 관리
- Tool Discovery와 Tool Dispatch
- 입력 인자 검증
- 도구 실행 환경 관리
- 실행 결과 처리
- 오류 복구 및 재시도
- 작업 종료 조건 확인
- 권한 및 안전 정책 적용

Agent Harness는 MCP Client를 포함할 수 있지만, 반드시 MCP를 사용해야 하는 것은 아니다.

Python 함수를 직접 실행하거나 외부 REST API에 접근하는 방식으로도 Agent Harness를 구성할 수 있다.

Agent Harness의 구체적인 구현 방식과 Agent Loop는 다음 글에서 자세히 다룰 예정이다.

## 17. LLM은 어떻게 Tool Use를 학습하는가?

Tool의 인터페이스를 제공하는 것과 모델이 해당 Tool을 잘 사용하는 것은 서로 다른 문제이다.

모델은 다음과 같은 판단을 수행해야 한다.

- 도구가 필요한 상황인가?
- 어떤 도구를 선택해야 하는가?
- 어떤 인자를 전달해야 하는가?
- 도구 실행 결과를 어떻게 활용해야 하는가?
- 추가적인 도구 호출이 필요한가?

강의에서는 이러한 능력을 학습하기 위한 여러 연구를 소개한다.

| Research | Approach |
|---|---|
| Toolformer | 유용한 API 호출을 자동 선별하여 모델 학습 |
| ToolkenGPT | 도구를 새로운 토큰으로 표현하고 embedding 학습 |
| ToolLLM | 대규모 API 사용 데이터와 도구 검색기 활용 |
| Gorilla | API 호출 학습 및 Retrieval-aware Training |

이러한 연구들은 Tool Use의 학습 방법에 집중한다.

반면 Function Calling과 MCP는 도구의 정보를 제공하고 실제 실행과 연결하는 인터페이스에 집중한다.

MCP를 사용한다고 모델의 Tool Use 능력이 자동으로 향상되는 것은 아니다.

Toolformer와 Gorilla 등 모델 학습 관련 연구는 별도의 논문 리뷰에서 다룰 예정이다.

## 18. Tool Use Evaluation

Tool Use가 가능한 모델이라도 항상 적절한 도구를 정확하게 호출하는 것은 아니다.

따라서 Tool Use 능력을 평가하기 위한 벤치마크가 필요하다.

강의에서는 다음 세 가지 벤치마크를 소개한다.

| Benchmark | Evaluation Focus |
|---|---|
| BFCL | 함수 선택, 인자 생성, 관련성 및 여러 단계의 호출 |
| ToolBench | 다양한 실제 API를 활용한 작업 수행 |
| τ-bench | 사용자와 상호작용하며 정책을 준수하고 목표 상태를 달성하는 능력 |

단일 함수 호출이 정확한지를 평가하는 것과 여러 단계의 도구 호출을 통해 실제 목표를 달성하는지를 평가하는 것은 다르다.

예를 들어 함수 이름과 인자가 모두 올바르더라도, 실행 순서가 잘못되면 전체 작업은 실패할 수 있다.

또한 동일한 작업을 여러 번 수행했을 때 일관되게 성공하는지도 중요하다.

이러한 평가 방법은 이후 Agent Evaluation 시리즈에서 자세히 살펴볼 예정이다.

## 19. Failure Modes & Security

강의에서는 Tool Use 과정의 실패를 단일 호출, 여러 단계의 실행, 사용자 상호작용 수준으로 구분한다.

| Failure Mode | Example |
|---|---|
| Wrong Tool Selection | 날씨 조회 요청에 검색과 무관한 도구 선택 |
| Invalid Arguments | 잘못된 자료형이나 단위 전달 |
| Hallucinated Tool | 존재하지 않는 도구 호출 |
| Wrong Sequencing | 필요한 선행 작업을 생략 |
| Recovery Failure | 실패한 호출을 동일한 방식으로 반복 |
| Policy Violation | 허용되지 않은 작업 실행 |
| Interaction Failure | 필요한 정보를 사용자에게 묻지 않고 추측 |
| Non-determinism | 동일 작업에서 실행마다 성공 여부가 달라짐 |

이러한 문제 중 일부는 모델 학습을 통해 개선할 수 있지만, 시스템 차원의 검증 및 제어도 필요하다.

특히 도구가 실제 외부 시스템에 접근할 수 있기 때문에 보안 문제가 중요하다.

### Inbound vs. Outbound Authentication

MCP Server가 외부 API를 호출하는 구조에서는 인증이 서로 다른 두 구간에서 이루어질 수 있다.

```text
Agent / MCP Client
        ↓ Inbound Authentication
MCP Server
        ↓ Outbound Authentication
External API
```

Inbound Authentication은 어떤 Client가 MCP Server에 접근할 수 있는지를 확인한다.

Outbound Authentication은 MCP Server가 외부 서비스에 접근할 수 있는 권한을 확인한다.

두 구간의 인증 정보와 권한을 구분하여 관리해야 한다.

또한 안전한 Tool Use를 위해서는 최소 권한 설정, 입력 검증, 중요 작업에 대한 사용자 승인, 외부 Tool Result의 Prompt Injection 방지 등을 고려해야 한다.

## Conclusion

Tool Use는 LLM의 계산, 지식 및 외부 시스템 접근에 대한 한계를 보완하는 방법이다.

Function Calling은 모델이 사용할 도구와 입력 인자를 구조화된 형태로 생성할 수 있게 한다.

MCP는 이러한 도구와 외부 데이터를 AI Application에 연결하기 위한 표준 프로토콜이다.

Agent Harness는 모델의 판단을 실제 도구 실행과 연결하고, 여러 단계의 작업을 관리하는 역할을 수행한다.

따라서 효과적인 AI Agent를 구축하기 위해서는 모델의 Tool Use 능력뿐만 아니라 외부 인터페이스, 실행 환경, 평가 방법 및 안전 정책을 함께 고려해야 한다.

다음 글에서는 Agent Harness의 구조와 실행 루프를 살펴볼 예정이다.

## References

1. Stanford CS 329Z: Engineering AI Agents — Lecture 4: Tool Use, Diyi Yang.
2. [Wang et al. (2024). What Are Tools Anyway? A Survey from the Language Model Perspective](https://arxiv.org/abs/2403.15452)
3. [Anthropic (2024). Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol)
4. [Model Context Protocol — Official Documentation](https://modelcontextprotocol.io/)
5. [MCP Python SDK — First Steps](https://py.sdk.modelcontextprotocol.io/get-started/first-steps/)
6. [MCP TypeScript SDK — Build Your First Client](https://ts.sdk.modelcontextprotocol.io/v2/get-started/first-client)
7. [JSON Schema — Official Documentation](https://json-schema.org/)
8. [FastMCP — OpenAPI Integration](https://gofastmcp.com/integrations/openapi)
