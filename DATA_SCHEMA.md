# 공식 데이터 소스와 확인된 필드

이 문서는 공공데이터포털의 공식 OpenAPI 스키마와 공식 CSV 컬럼 설명에서 확인한 내용을 기록한다. 필드 존재와 공식 의미는 확인했지만, API 실제 값의 형식·결측·제공률은 아직 소량 호출로 검증하지 않았다.

## API 공통 응답 형태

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

공식 스키마에서는 금액, 비율, 날짜, 건수도 대부분 `string`이다. 수집 후 다음처럼 명시적으로 변환한다.

- 금액·건수·순번: 정수 또는 nullable 정수
- 비율: 소수형
- 일시: 한국시간 datetime
- 여부: `Y/N` 범주형 또는 boolean
- 공고번호·기관코드·업종코드: 문자열 유지

## 입찰공고정보서비스

공식 안내: https://www.data.go.kr/data/15129394/openapi.do

### 공사 입찰공고 목록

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

### 공사 기초금액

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

### A정보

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

공식 스키마에서 총 A값 단일 필드는 확인하지 못했다. 구성항목 합산 규칙과 0·빈값 처리는 실제 응답과 공고문 표본을 대조한 뒤 정한다.

## 낙찰정보서비스

공식 안내: https://www.data.go.kr/data/15129397/openapi.do

### 공사 개찰결과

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

`opengCorpInfo`는 공식 스키마상 하나의 `string` 필드다. 모든 참가업체의 투찰금액, 투찰률, 순위와 부적격 사유가 어떤 형식으로 들어가는지는 실제 응답 확인 전까지 확정하지 않는다.

### 15개 예비가격 상세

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

공식 의미가 `기초예정가격`인 `bsisPlnprc`가 실제 응답에서 각 복수예비가격 금액으로 사용되는지, 한 공고가 정확히 15행으로 내려오는지는 소량 호출로 확인한다.

## 기업별 투찰 및 계약내역 CSV

공식 안내: https://www.data.go.kr/data/15050832/fileData.do

공식 파일 설명에 다음 컬럼이 안내돼 있다. 실제 인코딩, 자료형, 값의 제공률과 빈값 표시는 새 표본 CSV로 확인한다.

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

## 소스 연결키 후보

기본 연결키 후보는 다음 조합이다.

```text
입찰공고번호 + 입찰공고차수 + 입찰분류번호 + 재입찰번호
```

소스마다 재입찰번호 필드명과 제공 여부가 다르므로 실제 표본을 확인한 뒤 최종 키를 정한다. 공고번호 하나만으로 연결하지 않는다.
