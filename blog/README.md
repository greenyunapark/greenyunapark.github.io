# Yuna's Tech Notes

기존 GitHub Pages 홈페이지를 보존하는 Jekyll 기반 기술 블로그입니다. Node.js 설치나 별도 npm 빌드 없이 GitHub Pages의 Jekyll 빌드 기능을 활용합니다. Pages 배포 소스가 브랜치 기반 Jekyll인 경우 이 구조를 사용할 수 있습니다. 실제 Pages 설정은 병합 전에 확인하세요.

## 글 추가

`blog/articles/my-note.md`를 추가합니다.

```yaml
---
layout: tech-note
blog_post: true
title: "제목"
description: "한 줄 설명"
category: architecture
category_label: Architecture
tags: [transformer]
date: 2026-12-09
status: Note
---
```

이어서 Markdown으로 본문을 작성합니다. 홈의 글 목록은 Jekyll 빌드 시 자동 생성되며 검색은 제목, 설명, 태그를 대상으로 합니다. 글 안의 H2/H3 제목은 목차에 자동으로 추가됩니다.

현재 3편은 검토용 Draft입니다. 공개하기 전 본문을 직접 검토하고 status를 Note로 변경하거나 삭제하세요. Draft 표시는 목록에서 제외하는 기능이 아니라 라벨입니다.

## 배포

기존 main은 수정하지 않습니다. technical-blog 브랜치 검토 후 병합하고 GitHub Pages 빌드 결과를 확인합니다. 기존 Tistory 링크와 기존 홈페이지는 유지합니다. 블로그 주소는 배포 성공 시 /blog/ 입니다.
