# 데이터 저장 구조

현재 수집기는 월별 API 원본과 종류별 Parquet만 새로 저장한다.

```text
data/
|- raw/api/<기간>/page_size_999/<API 작업>/page_00001.json.gz
|- parquet/
|  |- notices/<기간>.parquet
|  |- license_limits/<기간>.parquet
|  |- basis_amounts/<기간>.parquet
|  |- a_values/<기간>.parquet
|  |- opening_results/<기간>.parquet
|  |- reserve_prices/<기간>.parquet
|  `- _meta/<기간>.json
|- derived/
|  `- model_base.parquet
|- bids.duckdb
`- state/
   |- api_daily_budget.json
   `- history_manifest.json
```

## 역할

- `raw`: API 응답 원본이다. 수집 중에는 JSON이며 월 적재 완료 후 gzip으로 압축한다.
- `parquet`: 분석의 기준이 되는 종류별 월 파일이다. ZSTD 압축을 사용한다.
- `bids.duckdb`: 전체 월별 Parquet을 한 번에 조회하는 뷰를 보관한다.
- `derived/model_base.parquet`: 개찰 키별 입력 후보·정답·품질 플래그를 보관한다.
- `state`: 일일 호출 횟수와 완료 월을 기록한다.

입찰공고정보와 낙찰정보는 서비스별 호출 한도를 독립적으로 관리한다. 한
서비스가 일일 한도에 도달하면 그 서비스만 멈추고 다른 서비스 수집은 계속한다.
`reserve_prices`는 API 원본 15개 행을 보존하며, 실제 예정가격 `plnprc`는 이후
가공 단계에서 개찰 건별 한 행으로 추출한다.

`profile`과 `processed`는 이전 CSV 방식으로 만든 기존 자료다. 새 수집에서는 더 이상 생성하거나 완료 판단에 사용하지 않는다. 검증이 끝날 때까지 이전 자료를 남겨 둔 상태다.

## 명령

```powershell
python -m construction_bid.collection.collect_api_history status
python -m construction_bid.collection.collect_api_history backfill
python -m construction_bid.collection.collect_api_history update
python -m construction_bid.datasets.build_model_base
```

`construction_bid.datasets.build_model_base`는 원천을 변경하지 않는다. 새 통합 파일을 임시 경로에
생성해 행 수, 4개 키 중복, 정답과 품질 플래그를 검증한 뒤 기존 파생 파일과
교체한다.

DuckDB 조회 예시:

```python
import duckdb

connection = duckdb.connect("data/bids.duckdb", read_only=True)
print(connection.sql("SELECT count(*) FROM notices"))
```

기존 CSV를 다시 검증 변환할 때만 다음 명령을 사용한다.

```powershell
python -m construction_bid.datasets.migrate_storage
```
