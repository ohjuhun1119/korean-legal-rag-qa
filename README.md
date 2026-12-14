# 한국어 법률 문서 질의응답 (KoRAG 법령 RAG)

법령·법령해석 PDF에서 질문의 근거를 검색하고, 답변에 **문서명과 쪽수**를 함께 제시하는 한국어 질의응답 서비스입니다. 같은 질문과 같은 검색 근거를 기본 모델과 파인튜닝 모델에 주고 답변을 비교·평가했습니다.

- KANT 4차 프로젝트 · Team 4
- 기본 모델: Qwen3-14B (4bit, Colab L4 24GB에서 학습)
- 데이터: [KoRAG](https://huggingface.co/datasets/LDCC/korag) 중 법률(`law`) 분야 PDF 104개와 해당 질의응답

## 주요 내용

| 영역 | 내용 |
| --- | --- |
| 검색(RAG) | 벡터 + BM25 하이브리드 검색, RRF 결합, `BAAI/bge-reranker-v2-m3` 재정렬, 청크 384토큰(겹침 40), 최종 7개 전달 (`app/rag_config.py`) |
| 파인튜닝 | QLoRA, 8bit LoRA, rsLoRA, DoRA 4가지 비교, 노이즈 질문(`noised_questions`)을 더한 강건성 학습 QLoRA 추가 실험, DPO 선호쌍 |
| 평가 | 정확성·완전성·충실성·관련성(LLM 판정), 검색 적중(Hit@k), 강건성, TTFT·Latency·VRAM. Langfuse Experiments로 모델별 비교 |
| 서비스 | FastAPI + Streamlit 화면, Hugging Face Endpoint(vLLM) 호출, Langfuse 추적 |

## 구조

| 폴더 | 역할 |
| --- | --- |
| `app/` | 검색 API, LangChain 검색·답변 생성, 리랭커, Langfuse 추적, 사용자 화면 |
| `data/` | KoRAG 내려받기, 원문 전처리, 문서 단위 데이터 분할, 강건성 문항 |
| `training/` | Colab 파인튜닝 노트북, DoRA 학습, 선호쌍(`dpo/`), 학습 결과 문서 |
| `evaluation/` | 채점 기준, 실험 실행, 모델 비교 결과와 보고서 ([평가 문서](evaluation/README.md)) |
| `docs/` | 코드 흐름 설명 |
| `presentation/` | 최종 발표 자료 |

## 실행

필요한 것: Python 3.12 이상, [uv](https://docs.astral.sh/uv/)

```bash
uv sync
cp .env.example .env   # 값을 채움 (아래 환경변수)
uv run python main.py  # http://localhost:8001 (/ui/ 로 이동)
```

### 환경변수 (`.env`)

| 이름 | 용도 |
| --- | --- |
| `SERVICE_MODEL`, `HF_ENDPOINT_URL`, `HF_TOKEN` | 답변 모델을 서빙하는 Hugging Face Endpoint(vLLM) |
| `QDRANT_URL`, `QDRANT_API_KEY` | 벡터 검색 저장소 |
| `RAG_SEARCH_URL` | 검색 API 주소 |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | 추적과 평가 기록 |

`.env`는 저장소에 올리지 않습니다. 토큰과 키를 코드나 문서에 적지 마세요.

## 평가 실행

```bash
uv run python -m evaluation.experiment --dataset final-noised
```

`--dataset`은 `final-eval`, `final-noised`, `dev-noised` 중 하나입니다. 지표 정의와 계산 기준은 [evaluation/README.md](evaluation/README.md)를 보세요.

```bash
uv run python -m unittest discover -s evaluation/tests -t .   # 네트워크 없는 시험
```

## 결과 요약

평가는 최종 평가 33문항, 같은 검색 조건(top-k=5), 같은 엔드포인트, 같은 판정 모델로 했습니다. (출처: 최종 발표 자료)

### 1. 학습 방식 4종 비교

| 모델 | 정확성 | 완전성 | 충실성 | 관련성 | 강건성 | Token F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 68.7% | 78.2% | 82.7% | 84.8% | 39.4% | 35.2% |
| 8bit LoRA | 83.9% | 70.3% | 84.5% | 90.9% | 39.4% | 58.1% |
| DoRA | 80.8% | 73.2% | 84.6% | 92.4% | 42.4% | 58.2% |
| QLoRA | 81.0% | 72.9% | 88.8% | 90.2% | 45.5% | 58.2% |
| rsLoRA | 73.4% | 69.9% | 85.9% | 89.4% | 42.4% | 56.3% |

- 정확성은 모든 후보가 Base보다 높았고(+4.7~15.2%p), 완전성은 답이 짧아지면서 내려갔습니다(78.2% → 69.9~73.2%).
- 강건성(표현을 바꿔도 같은 결론)은 전 모델이 기준 90%에 못 미쳤습니다.

운영 성능:

| 모델 | TTFT p50 | 평균 출력 | Peak VRAM |
| --- | ---: | ---: | ---: |
| Base | 2.12초 | 259토큰 | 14,536MiB |
| 8bit LoRA | 2.44초 | 70토큰 | 12,440MiB |
| DoRA | 2.97초 | 69토큰 | 14,538MiB |
| QLoRA | 2.55초 | 71토큰 | 15,036MiB |
| rsLoRA | 2.54초 | 74토큰 | 15,140MiB |

### 2. 최종 선정: QLoRA

- 지표별 중요도(충실성 40%, 정확성 20%, 완전성 15%, 관련성 15%, 강건성 10%)를 반영한 종합 점수로 QLoRA를 선정했습니다.
- 충실성 88.8%(1위)와 강건성 45.5%(15/33, 1위)가 선정 이유이고, 정확성은 81.0%로 2위입니다.
- 가중치를 모두 같게 둬도 QLoRA가 1위입니다(QLoRA 0.757, DoRA 0.747, 8bit LoRA 0.738).

### 3. RAG 개선 (QLoRA 기준)

벡터·320토큰·Top-5에서 하이브리드(BM25+벡터, RRF)+Reranker·384토큰·Top-7로 바꿨습니다.

| 지표 | 기존 | 개선 후 | 증감 |
| --- | ---: | ---: | ---: |
| 정확성 | 81.04% | 82.90% | +1.86%p |
| 충실성 | 88.80% | 93.18% | +4.38%p |
| 강건성 | 45.45% (15/33) | 54.55% (18/33) | +9.09%p |
| Page Hit@1 | 69.70% | 84.85% | +15.15%p |
| 완전성 | 72.88% | 71.64% | −1.24%p |
| 관련성 | 90.15% | 88.64% | −1.52%p |
| 평균 응답 시간 | 9.09초 | 13.21초 | +4.12초 |

검색 외에 청크 크기와 Top-K도 함께 바뀐 구성 단위 비교이고, 33문항 재평가라 독립 검증은 아닙니다. 한 문항은 약 3%p입니다.

### 4. 최종 비교

| 모델 · RAG 조건 | 정확성 | 완전성 | 충실성 | 관련성 | 강건성 | Latency p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 68.7% | 78.2% | 82.7% | 84.8% | 39.4% | 52.20초 |
| Base + 개선 RAG | 72.7% | 83.3% | 83.4% | 93.2% | 42.4% | 61.71초 |
| **QLoRA + 개선 RAG (최종 선정)** | 82.9% | 71.6% | 93.2% | 88.6% | 54.5% (18/33) | 17.90초 |
| 강건성 학습 QLoRA + 개선 RAG | 85.8% | 75.5% | 90.7% | 88.6% | 57.6% (19/33) | 16.94초 |

- 강건성 학습(노이즈 질문 학습)은 강건성이 +1문항 올랐지만 충실성이 2.5%p 낮아져, 선정은 일반 QLoRA + 개선 RAG로 유지했습니다.
- DoRA와 Base의 상세 비교는 [evaluation/report/base-vs-dora.md](evaluation/report/base-vs-dora.md)에 있습니다.

## 한계

- 평가 문항이 33개라 작은 차이는 통계적으로 확정하기 어렵습니다.
- LLM 판정은 같은 답도 점수가 조금씩 달라질 수 있습니다.
- 강건성(표현을 바꾼 질문에 같은 결론)은 최고 57.6%로 기준 90%에 못 미쳤습니다.
- RAG 개선 뒤에도 검색 누락 문항은 남고(정답 페이지 확보 31/33), 완전성·관련성이 소폭 내려가며 응답 시간이 늘었습니다.
