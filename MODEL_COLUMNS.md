# 모델 기본 데이터 컬럼

`python -m construction_bid.datasets.build_model_base`가
`data/derived/model_base.parquet`을 만든다. 원천은
월별 Parquet으로 유지하며 파생 데이터는 개찰 건당 한 행이다.

## 행 기준

개찰 고유 키는 다음 네 컬럼이다. 식별과 결과 추적에만 사용하며 모델 입력에는
넣지 않는다.

| 컬럼 | 의미 | 예시 |
|---|---|---|
| `bidNtceNo` | 공고번호 | `R25BK01020103` |
| `bidNtceOrd` | 공고 차수 | `000` |
| `bidClsfcNo` | 입찰 분류번호 | `0` |
| `rbidNo` | 재입찰 차수 | `000` |

## 입력 후보

입찰 전에 확인할 수 있는 값만 후보로 보관한다.

| 구분 | 컬럼 |
|---|---|
| 금액 | `bssamt`, `presmptPrce`, `bdgtAmt`, `a_value_total`, `a_value_ratio`, `basis_adjusted_floor_amount`, `basis_adjusted_floor_ratio` |
| 가능 범위 | `possible_planned_price_min`, `possible_planned_price_max`, `possible_floor_min_ratio`, `possible_floor_max_ratio` |
| 공식 조건 | `sucsfbidLwltRate`, `bidPrceCalclAYn`, `rsrvtnPrceRngBgnRate`, `rsrvtnPrceRngEndRate` |
| 방식 | `prearngPrceDcsnMthdNm`, `bidMethdNm`, `cntrctCnclsMthdNm`, `sucsfbidMthdCd`, `sucsfbidMthdNm` |
| 기관·지역 | `cnstrtsiteRgnNm`, `ntceInsttCd`, `ntceInsttNm`, `dminsttCd`, `dminsttNm` |
| 공종·면허 | `mainCnsttyNm`, `license_list`, `license_limit_count`, `indstrytyLmtYn` |
| 기타 조건 | `reNtceYn`, `rgnDutyJntcontrctYn`, `cmmnSpldmdMethdNm` |

`a_value_total`은 국민연금보험료, 국민건강보험료, 퇴직공제부금비,
노인장기요양보험료, 산업안전보건관리비, 안전관리비, 품질관리비의 합계다.
분류키가 있는 `basis_amounts`를 우선하고 `a_values`와 일치 여부를 검증한다.

`basis_adjusted_floor_amount`는 입찰 전에 알 수 있는 기초금액을 예정가격 대신
사용한 사전 기준값이다.

```text
A값 + (기초금액 - A값) * 낙찰하한율 / 100
```

`possible_*` 컬럼은 공고된 예비가격 산정범위의 시작률과 종료율을 기초금액에
적용한 뒤 같은 A값 공식을 사용해 계산한다.

날짜와 기간 컬럼은 모델 베이스에 보존하지만 초기 DRF 피처에서는 제외한다.
`rlOpengDt`는 시간순 데이터 분할에만 사용한다. `bidMethdNm`은 대부분
전자입찰이라 초기 피처에서 제외하고, `prearngPrceDcsnMthdNm`은 학습 대상이
복수예가인지 확인하는 필터로만 사용한다.

## 정답

| 컬럼 | 의미 |
|---|---|
| `target_planned_price` | 개찰 후 확정된 실제 예정가격 `plnprc` |
| `target_planned_price_ratio` | 예정가격 / 기초금액 |
| `target_actual_floor_amount` | A값과 낙찰하한율을 반영한 이론상 실제 하한금액 |
| `target_actual_floor_ratio` | 실제 하한금액 / 기초금액 |
| `target_valid_bid_amount` | `opengCorpInfo`에서 추출한 낙찰예정자의 유효 투찰금액 |
| `target_valid_bid_api_rate` | API가 제공한 예정가격 기준 투찰률 |
| `target_valid_bid_ratio` | 유효 투찰금액 / 기초금액 |
| `target_floor_to_bid_gap_amount` | 유효 투찰금액 - 실제 하한금액 |
| `target_floor_to_bid_gap_ratio` | 유효 투찰비율 - 실제 하한비율 |

A값 적용 공고의 하한금액은 다음과 같이 계산한다.

```text
A값 + (예정가격 - A값) * 낙찰하한율 / 100
```

## 사후·품질 정보

`post_prtcptCnum`, `post_progrsDivCdNm`, `post_opengCorpInfo`,
`post_opengCorpFieldCount`, `post_awardCandidateName`,
`post_awardCandidateBusinessNo`, `post_awardCandidateRepresentative`, `rlOpengDt`는
입찰 종료 후에 알 수 있으므로 모델 입력에서 제외한다. `opengCorpInfo`의 일반
5항목 형식은 업체명, 사업자등록번호, 대표자, 투찰금액, API 투찰률 순서이며,
3항목 형식은 업체 안내문, 투찰금액, API 투찰률 순서로 처리한다.

| 컬럼 | 의미 |
|---|---|
| `quality_plnprc_valid` | 개찰 키에서 유효 예정가격이 하나로 일치하는가 |
| `quality_planned_price_in_range` | 예정가격이 공고된 예비가격 범위 안에 있는가 |
| `quality_lower_rate_valid` | 낙찰하한율이 0 초과 100 이하인가 |
| `quality_a_valid` | A값 적용 여부와 구성금액이 계산 가능한가 |
| `quality_a_sources_match` | 두 A값 소스의 합계가 일치하는가 |
| `quality_bssamt_match` | 기초금액과 예정가격 상세의 기초금액이 일치하는가 |
| `quality_target_valid` | 예정가격·기초금액·하한율·A값으로 정답 계산이 가능한가 |
| `quality_competition_exists` | 실제 참가업체가 2개 이상인가 |
| `quality_valid_bid_parsed` | 5항목 또는 3항목 업체정보에서 양수 금액·투찰률을 추출했는가 |
| `quality_valid_bid_rate_matches` | API 투찰률이 투찰금액 / 예정가격과 허용오차 0.01%p 안에서 일치하는가 |
| `quality_valid_bid_above_floor` | 추출한 투찰금액이 계산된 실제 하한 이상인가 |
| `is_multiple_reserve` | 예정가격 결정 방식이 복수예가인가 |
| `is_standard_bid_scope` | 복수예가이며 하한율 79~100% 범위의 2인 이상 소액수의견적 또는 표준 적격심사인가 |
| `is_model_eligible` | 예정가격·진하한 모델 학습 조건을 모두 만족하는가 |
| `is_competitor_model_eligible` | 진하한 조건, 참가업체 2개 이상, 유효 투찰 정답 품질 조건을 모두 만족하는가 |

현재 생성 파일은 78개 컬럼이다. 학습 스크립트는 이 파일을 복제하지 않고
`is_competitor_model_eligible`과 `is_standard_bid_scope`를 모두 만족하는 행에서
명시적인 입력 목록과 두 정답을 선택해 시간순으로 분할한다.
