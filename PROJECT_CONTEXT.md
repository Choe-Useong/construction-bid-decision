# 한국 공공 건설입찰 데이터 프로젝트

## 하려는 일

한국 공공 건설입찰 데이터를 이용해 소규모 건설사업자의 투찰가 판단을 돕는 시스템의 가능성을 검토한다.

현재 관심 대상은 복수예비가격 방식의 소규모 공사다. 기초금액을 바탕으로 15개 예비가격이 만들어지고, 추첨된 4개 가격의 평균으로 예정가격이 정해진다. 입찰 전에는 실제 예정가격을 모르므로 실제 낙찰하한금액도 확정되지 않는다.

장기적으로 후보 투찰가별로 다음 정보를 제시하는 것이 목표다.

- 예정가격의 확률분포
- 하한 미달확률
- 예상 순위
- 가격상 1순위 확률

A값 적용 공사의 하한선 산식은 다음과 같다.

```text
하한선 = (예정가격 - A값) × 낙찰하한율 + A값
```

A값은 예정가격을 예측하는 변수가 아니라, 예측한 예정가격을 실제 하한선으로 변환할 때 필요한 값으로 본다.

## 확인할 데이터 소스

### 1. 입찰공고 기업별 투찰 및 계약내역

- 형태: 조달데이터허브 CSV
- 공식 안내: https://www.data.go.kr/data/15050832/fileData.do
- 공고정보, 기초금액, 예정가격, 업체별 투찰금액·투찰률·순위·부적격 사유 등이 포함될 가능성이 있다.
- 과거 표본에서는 하한 미달 등 일부 부적격 업체의 정확한 투찰금액이 비어 있었다.

### 2. 나라장터 입찰공고정보서비스

- 형태: 공식 OpenAPI JSON/XML
- 공식 안내: https://www.data.go.kr/data/15129394/openapi.do
- 공고 조건, 지역·업종, 기초금액, 추정가격, 낙찰하한율, 예비가격 범위 등의 수집 후보이다.
- A값 구성항목을 제공하는 오퍼레이션도 확인 대상이다.

### 3. 나라장터 낙찰정보서비스

- 형태: 공식 OpenAPI JSON/XML
- 공식 안내: https://www.data.go.kr/data/15129397/openapi.do
- 실제 예정가격, 참가업체 수, 15개 예비가격, 추첨 여부·횟수, 개찰업체정보 등의 수집 후보이다.
- 개찰업체정보가 CSV 수준의 업체별 투찰 상세를 제공하는지는 소량 호출로 확인해야 한다.

### 4. 공고문과 첨부파일

- 형태: PDF, HWP, HWPX 등
- 구조화 API에서 빠진 A값이나 공고 조건을 보완하는 후보이다.
- 주 데이터 소스보다는 누락 보완과 검증용으로 생각한다.

## 공식 스키마에서 확인된 필드 형태

아래 내용은 공공데이터포털의 공식 OpenAPI 스키마와 공식 CSV 컬럼 설명에서 확인한 것이다. API의 실제 값과 결측 형태는 아직 소량 호출로 검증하지 않았다.

### API 공통 응답 형태

API는 CSV가 아니라 JSON 또는 XML을 반환한다. JSON은 대체로 다음 구조이며 `items.item`을 행으로 변환해 CSV나 Parquet로 저장할 수 있다.

```json
{
  "response": {
    "header": {
      "resultCode": "...",
      "resultMsg": "..."
    },
    "body": {
      "totalCount": "...",
      "pageNo": "...",
      "numOfRows": "...",
      "items": {
        "item": []
      }
    }
  }
}
```

공식 스키마에서는 금액, 비율, 날짜, 건수도 대부분 `string`으로 선언돼 있다. 수집 후 다음처럼 명시적으로 변환해야 한다.

- 금액·건수·순번: 정수 또는 nullable 정수
- 비율: 소수형
- 일시: 한국시간 datetime
- 여부: `Y/N` 범주형 또는 boolean
- 공고번호·기관코드·업종코드: 숫자로 바꾸지 않고 문자열 유지

### 공사 입찰공고 목록 주요 필드

오퍼레이션 후보: `getBidPblancListInfoCnstwk`

| API 필드 | 공식 의미 | 스키마 형태 |
|---|---|---|
| `bidNtceNo` | 입찰공고번호 | string |
| `bidNtceOrd` | 입찰공고차수 | string |
| `bidNtceNm` | 입찰공고명 | string |
| `bidNtceDt` | 입찰공고일시 | string |
| `ntceInsttCd` | 공고기관코드 | string |
| `ntceInsttNm` | 공고기관명 | string |
| `dminsttCd` | 수요기관코드 | string |
| `dminsttNm` | 수요기관명 | string |
| `bidBeginDt` | 입찰개시일시 | string |
| `bidClseDt` | 입찰마감일시 | string |
| `opengDt` | 개찰일시 | string |
| `presmptPrce` | 추정가격 | string |
| `mainCnsttyPresmptPrce` | 주공종추정가격 | string |
| `mainCnsttyCnstwkPrearngAmt` | 주공종공사예정금액 | string |
| `cnstrtsiteRgnNm` | 공사현장지역명 | string |
| `indstrytyLmtYn` | 업종제한여부 | string |
| `sucsfbidMthdCd` | 낙찰방법코드 | string |
| `sucsfbidMthdNm` | 낙찰방법명 | string |
| `sucsfbidLwltRate` | 낙찰하한율 | string |
| `prearngPrceDcsnMthdNm` | 예정가격결정방법명 | string |
| `rsrvtnPrceReMkngMthdNm` | 예비가격재작성방법명 | string |
| `ciblAplYn` | 건설산업법적용대상여부 | string |
| `VAT` | 부가가치세 | string |
| `rgstDt` | 등록일시 | string |

첨부파일 관련 필드도 목록 응답에 존재한다.

| API 필드 | 공식 의미 | 스키마 형태 |
|---|---|---|
| `ntceSpecFileNm1` ~ `ntceSpecFileNm10` | 공고규격파일명 1~10 | string |
| `ntceSpecDocUrl1` ~ `ntceSpecDocUrl10` | 공고규격서 URL 1~10 | string |
| `stdNtceDocUrl` | 표준공고서 URL | string |
| `bidNtceDtlUrl` | 입찰공고상세 URL | string |
| `bidNtceUrl` | 입찰공고 URL | string |

### 공사 기초금액 주요 필드

오퍼레이션 후보: `getBidPblancListInfoCnstwkBsisAmount`

| API 필드 | 공식 의미 | 스키마 형태 |
|---|---|---|
| `bidNtceNo` | 입찰공고번호 | string |
| `bidNtceOrd` | 입찰공고차수 | string |
| `bidClsfcNo` | 입찰분류번호 | string |
| `bidNtceNm` | 입찰공고명 | string |
| `bssamt` | 기초금액 | string |
| `bssAmtPurcnstcst` | 기초금액순공사비 | string |
| `bssamtOpenDt` | 기초금액공개일시 | string |
| `rsrvtnPrceRngBgnRate` | 예비가격범위시작률 | string |
| `rsrvtnPrceRngEndRate` | 예비가격범위종료율 | string |
| `evlBssAmt` | 평가기준금액 | string |
| `inptDt` | 입력일시 | string |

### 공사 개찰결과 주요 필드

오퍼레이션 후보: `getOpengResultListInfoCnstwk`

| API 필드 | 공식 의미 | 스키마 형태 |
|---|---|---|
| `bidNtceNo` | 입찰공고번호 | string |
| `bidNtceOrd` | 입찰공고차수 | string |
| `bidClsfcNo` | 입찰분류번호 | string |
| `rbidNo` | 재입찰번호 | string |
| `bidNtceNm` | 입찰공고명 | string |
| `opengDt` | 개찰일시 | string |
| `prtcptCnum` | 참가업체수 | string |
| `opengCorpInfo` | 개찰업체정보 | string |
| `opengRsltNtcCntnts` | 개찰결과공지내용 | string |
| `progrsDivCdNm` | 진행구분코드명 | string |
| `rsrvtnPrceFileExistnceYn` | 예비가격파일존재여부 | string |
| `inptDt` | 입력일시 | string |

`opengCorpInfo`는 공식 스키마상 하나의 `string` 필드다. 그 안에 모든 참가업체의 투찰금액, 투찰률, 순위와 부적격 사유가 어떤 형식으로 들어가는지는 실제 응답 확인 전까지 확정하지 않는다.

### 15개 예비가격 상세 주요 필드

오퍼레이션 후보: `getOpengResultListInfoCnstwkPreparPcDetail`

| API 필드 | 공식 의미 | 스키마 형태 |
|---|---|---|
| `bidNtceNo` | 입찰공고번호 | string |
| `bidNtceOrd` | 입찰공고차수 | string |
| `bidClsfcNo` | 입찰분류번호 | string |
| `rbidNtceNo` | 재입찰번호 | string |
| `bidNtceNm` | 입찰공고명 | string |
| `bssamt` | 기초금액 | string |
| `plnprc` | 예정가격 | string |
| `totRsrvtnPrceNum` | 총예가건수 | string |
| `compnoRsrvtnPrceSno` | 복수예가순번 | string |
| `bsisPlnprc` | 기초예정가격 | string |
| `drwtYn` | 추첨여부 | string |
| `drwtNum` | 추첨횟수 | string |
| `compnoRsrvtnPrceMkngDt` | 복수예비가격작성일시 | string |
| `rlOpengDt` | 실개찰일시 | string |
| `PrearngPrcePurcnstcst` | 예정가격순공사비 | string |
| `bidwinrSlctnAplBssCntnts` | 최종낙찰자선정적용기준내용 | string |

공식 의미가 `기초예정가격`으로 표시된 `bsisPlnprc`가 실제 응답에서 각 복수예비가격 금액으로 사용되는지, 한 공고가 정확히 15행으로 내려오는지는 소량 호출로 확인한다.

### A정보 주요 필드

오퍼레이션 후보: `getBidPblancListBidPrceCalclAInfo`

| API 필드 | 공식 의미 | 스키마 형태 |
|---|---|---|
| `bidNtceNo` | 입찰공고번호 | string |
| `bidNtceOrd` | 입찰공고차수 | string |
| `ntceNticeDt` | 공고게시일시 | string |
| `bidPrceCalclAOpenDt` | 입찰가격산식 A 공개일시 | string |
| `npnInsrprm` | 국민연금보험료 | string |
| `mrfnHealthInsrprm` | 국민건강보험료 | string |
| `rtrfundNon` | 퇴직공제부금비 | string |
| `odsnLngtrmrcprInsrprm` | 노인장기요양보험료 | string |
| `sftyMngcst` | 산업안전보건관리비 | string |
| `sftyChckMngcst` | 안전관리비 | string |
| `qltyMngcst` | 품질관리비 | string |
| `qltyMngcstAObjYn` | 품질관리비 A 적용대상여부 | string |
| `prearngPrceDcsnMthdNm` | 예정가격결정방법명 | string |

공식 스키마에서 총 A값 단일 필드는 확인하지 못했다. 구성항목 합산 규칙과 0·빈값 처리 방식은 실제 응답과 공고문 표본을 대조한 뒤 정한다.

### 기업별 투찰 CSV에서 안내된 주요 컬럼

공식 파일 설명에 다음 컬럼이 안내돼 있다. 실제 인코딩, 자료형, 빈값 표시는 새 표본 CSV로 다시 확인한다.

| 구분 | 안내된 컬럼 |
|---|---|
| 공고키 | 입찰공고번호, 입찰공고차수, 입찰분류번호 |
| 공고정보 | 공고명, 공고일자, 공고기관코드, 공고기관, 수요기관코드, 수요기관 |
| 입찰조건 | 업무구분, 입찰방법, 계약구분, 계약방법, 낙찰방법, 적용계약법, 조항호내용 |
| 제한조건 | 면허업종제한목록, 제한지역목록, 공동도급지역목록, 공사현장 |
| 가격결과 | 추정가격, 기초금액, 예정가격 |
| 업체결과 | 업체명, 업체사업자등록번호, 투찰일자, 투찰금액, 투찰율, 개찰순위 |
| 상태 | 낙찰자선정여부, 부적격여부, 입찰부적격사유, 유찰여부 |
| 기타 | 업체소재시군구 및 일부 계약정보 |

### 소스 연결키 후보

기본 연결키 후보는 다음 조합이다.

```text
입찰공고번호 + 입찰공고차수 + 입찰분류번호 + 재입찰번호
```

소스마다 재입찰번호 필드명과 제공 여부가 다르므로 실제 표본을 확인한 뒤 최종 키를 정한다. 공고번호 하나만으로 연결하지 않는다.

## 진행 방향

1. 공식 API에서 공고 몇 건만 받아 실제 필드와 품질을 확인한다.
2. 데이터 소스 사이의 중복과 누락을 비교한다.
3. 가능한 한 적은 소스로 줄이되 필요한 업체별 투찰정보가 빠지지 않게 한다.
4. 기간, 지역, 업종, 금액 범위와 최대 건수를 제한해 소량부터 수집한다.
5. 먼저 단순 경험분포로 예정가격과 경쟁분포에 예측신호가 있는지 확인한다.
6. 무작위 분할보다 시간 순서에 따른 미래기간 검증을 우선한다.
7. 머신러닝은 단순 기준모형보다 미래기간 성능이 개선될 때만 검토한다.
8. A값 수집과 예정가격 예측은 분리해서 진행한다.

## 아직 확정하지 않은 것

- API만으로 업체별 투찰정보가 충분한지
- CSV를 자동으로 받을 필요가 있는지
- 최종적으로 필요한 최소 데이터 소스 수
- 분석 대상 공사의 정확한 범위와 금액 기준
- A값 API의 실제 제공률과 공고문 보완 필요성
- 최종 모델과 사용자 화면의 형태

첫 단계에서는 위 내용을 확정하지 말고, 아주 작은 표본을 확인한 뒤 결정한다.
