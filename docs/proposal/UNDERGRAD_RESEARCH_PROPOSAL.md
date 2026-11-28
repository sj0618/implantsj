# 학부생 연구참여 계획서

모(母)연구: 후향적 임상연구 「임플란트 방사선 영상 표준화를 활용한 개체 식별 및 주위 골 환경 정량평가 인공지능 진단 플랫폼 개발」

연구책임자 표세욱(연세대 치과대학 보철과학교실), 공동연구자 장국진(홍익대 공과대학 컴퓨터공학과). 이 계획서는 위 연구 중 홍익대학교 컴퓨터공학과가 맡은 인공지능 분석 파트에 학부생이 참여하는 계획이다.

---

## 2.1. 연구 목적 및 내용

### 가. 연구의 배경

임플란트로 결손치를 수복하는 치료는 이미 일반적이지만, 시장에 유통되는 제품은 제조사와 모델이 매우 많다. 선행연구에서 식별 대상으로 다룬 임플란트만 해도 130종에 이른다(Kong 등, 2023).

문제는 식립 후 시간이 지나거나 환자가 다른 병원으로 옮겼을 때 생긴다. 어떤 제품을 썼는지 기록이 남지 않은 경우가 많고, 그러면 임상가는 방사선 영상에 보이는 형태만으로 제품을 추정해야 한다. 판독자에 따라 결론이 갈리고, 경험이 적으면 틀린다.

식별에 실패하면 맞지 않는 어버트먼트를 선택하거나, 문제가 없는 임플란트를 제거하고 다시 심는 처치로 이어진다. 환자는 비용과 시간을 더 쓰고 불필요한 침습을 겪는다.

이 문제의 성격은 두 가지다. 첫째는 겉모습이 비슷한 제품을 세밀하게 구분해야 하는 fine-grained 분류 문제다. 둘째는 학습 데이터에 없던 신제품이 계속 등장하는 open-set 문제다. 일반적인 다중 클래스 분류기는 두 번째를 다루지 못한다. 학습에 없던 제품이 들어와도 반드시 학습된 라벨 중 하나를 답으로 내놓기 때문이다. 그래서 표현 학습과 미지 클래스 판정을 함께 설계해야 한다.

### 나. 연구의 목적

치근단(periapical) 및 파노라마(panoramic) 방사선 영상을 입력으로 받아 다음 네 가지를 수행하는 인공지능 분석 플랫폼을 개발하고 성능을 검증한다.

1. 임플란트 픽스처 영역을 자동으로 검출하고 동일 규격으로 정규화한다.
2. 해당 픽스처의 제조사와 모델을 식별한다.
3. 학습에 없던 제품은 단정하지 않고 판별 불가로 반려한다.
4. 임플란트 주위 골 환경의 구조적 특성을 영상에서 정량화한다.

연구 가설은 다음과 같다. 나사산 형태와 간격, 연결부 구조, 플랫폼 경계, 길이와 직경 비율 같은 형태적 특징을 metric learning으로 학습한 임베딩 공간은, 같은 데이터로 학습한 일반 분류기보다 제조사와 모델 식별에서 더 잘 일반화하고 미지 제품을 더 잘 거절한다.

### 다. 연구 내용

학생이 참여할 인공지능 파트는 다섯 축으로 나뉜다.

| 축 | 내용 | 산출물 |
|---|---|---|
| 1. 영상 표준화 | YOLO 계열 검출 모델로 픽스처 ROI를 찾고, 촬영 각도와 배율과 해상도가 제각각인 원본을 동일 규격 ROI로 정규화한다 | 검출 모델, ROI 전처리 파이프라인 |
| 2. 개체 식별 | ViT 등 영상 백본의 supervised 분류 기준선과 SupCon metric learning 모델을 같은 조건에서 비교한다 | 학습·평가 코드, 성능 비교표 |
| 3. Open-set 판정 | 임베딩의 클래스 prototype과 Mahalanobis 거리로 미지 제품을 거절하는 규칙을 만든다 | 거절 임계값 정책, open/closed 분리 평가 |
| 4. 골 환경 정량화 | 표준화된 ROI에서 임플란트 주위 골 높이와 경계 형태를 수치로 뽑는다 | 정량 지표 정의서, 산출 스크립트 |
| 5. 설명가능성 | attention과 Grad-CAM 시각화, 임베딩의 t-SNE 및 UMAP 투영, 구조 특징 기반 근거 제시 | 시각화 아티팩트, 오류 분석 보고서 |

### 라. 산학 및 지역연계 연구 내용

연세대학교 치과대학 보철과학교실 및 강남세브란스병원 치과보철과와, 홍익대학교 공과대학 컴퓨터공학과가 함께 수행하는 산학협력 연구다.

임상 측은 연구 문제를 정의하고, 제조사별 임플란트 표준 PA X-ray 영상을 확보하며, 라벨과 판독 기준이 임상적으로 타당한지 검토하고, 모델 출력이 실제로 쓸 만한지 평가한다. 공학 측은 데이터 전처리와 표준화, 모델 설계와 학습과 평가, 재현 가능한 분석 파이프라인 구축, 성능 지표 산출과 오류 분석을 맡는다. 학생 참여 범위는 후자다.

학생은 월 1회 공동 연구회의에서 임상 연구자와 직접 논의한다. 임상에서 나온 요구가 모델 설계로 옮겨지고, 모델이 낸 결과가 다시 임상 판단과 대조되는 과정을 한 학기 이상 지켜보게 된다. 공학 전공 학부생이 의료 도메인 전문가와 같은 문제를 놓고 일해 볼 기회는 흔치 않다.

주요 데이터는 과학기술정보통신부와 한국지능정보사회진흥원(NIA)이 구축해 공개한 AI Hub 「인체 내 식립된 임플란트 영상 데이터」이며, 분석은 AI Hub 안심존 안에서만 한다. 데이터를 밖으로 못 가져나오는 환경에서 실험을 재현 가능하게 유지하는 방법도 학생이 함께 익힌다.

---

## 2.2. 연구 방법

이미 구축된 공개 데이터셋과 기존 확보 영상을 쓰는 후향적 관찰 연구다. 연구를 위한 추가 촬영이나 처치는 없다.

### 1) 데이터 확보와 적격성 검토

AI Hub 「인체 내 식립된 임플란트 영상 데이터」(2021년 구축, 149,130건 규모)를 안심존 승인 절차를 거쳐 쓴다. 공동연구자가 확보한 공개 데이터셋(Mendeley Data의 Dental Implant Dataset, Roboflow Universe의 Dental Implants 2.0)은 보조 학습 및 검증 자료로 쓰며 각 라이선스 조건을 지킨다. 연구진이 2025년 7월 22일부터 12월 5일까지 촬영한 제조사별 표준 PA X-ray 영상도 포함한다. 이 영상은 인체가 아니라 픽스처 자체를 찍은 실험 영상이다.

선정 및 제외 기준에 따라 적격 여부를 판정하고, 제외 사유는 증례기록서(CRF) 항목 정의에 맞춰 기록한다.

### 2) 영상 표준화 전처리

원본은 병원과 촬영건 단위 폴더에 영상과 라벨(JSON)이 따로 들어 있다. 이를 클래스 중심 구조로 바꾸는 manifest를 만든다. 정답 라벨은 폴더 이름이 아니라 JSON 안의 모델명 필드에서 읽는다.

검출 모델로 픽스처를 찾고, 그 bounding box를 기준으로 동일 규격(예: 224×224) ROI를 잘라낸다. 촬영 조건 차이를 여기서 흡수한다. 이것이 연구 제목의 방사선 영상 표준화에 해당한다.

train, validation, test 분할은 환자와 촬영건 단위로 한다. 같은 환자의 영상이 학습과 시험에 동시에 들어가면 성능이 부풀려지기 때문이다.

### 3) 개체 식별 모델 개발

먼저 기준선을 세운다. ImageNet 사전학습 백본(ViT, ResNet, ConvNeXt, EfficientNet)을 fine-tuning한 supervised 분류 모델이다. 클래스 불균형이 심하므로 class weight와 데이터 증강의 효과를 따로 확인한다.

그 다음 SupCon(Supervised Contrastive) 손실로 metric learning 모델을 학습한다. 같은 제품의 영상은 임베딩에서 가깝게, 다른 제품의 영상은 멀게 배치되도록 한다. 학습된 임베딩에서 클래스별 prototype을 뽑고, 질의 영상과 각 prototype 사이의 거리로 식별한다.

prototype 산출 정책(정답 기준 GT, 클래스 평균 Mean, 자기지도 SS), 거리 척도(Euclidean, cosine), 학습 라벨 범위(closed set, full set)를 요인으로 격자 실험을 돌린다. 어떤 조합을 쓸지는 validation에서 고르고, 성능은 독립 test에서만 보고한다.

### 4) 미지 제품(open-set) 판정

전체 라벨을 학습에 쓰는 seen과 학습에서 빼는 unseen으로 나눈다. 예를 들어 42개 라벨을 27 seen과 15 unseen으로 분리한다.

seen만으로 학습한 임베딩에서 클래스 조건부 Mahalanobis 거리를 구하고, 이를 미지 제품 판정 점수로 쓴다. 임계값은 validation의 seen 분포에서 정하고 test에서 평가한다.

unseen 자료에서는 분류 정확도를 주된 지표로 보지 않는다. 대신 미지 제품을 미지로 판정하는 능력(rejection rate, AUROC)과, 어떤 seen 제품 근처로 매핑되는지(nearest-prototype 분포)를 본다. seen 클래스 사이를 벌리도록 학습한 임베딩이 학습에 없던 클래스의 독립적인 decision boundary를 만들어 줄 이유는 없다. 그 한계를 인정하고 실험을 거기에 맞춰 해석한다.

### 5) 성능 평가와 해석

독립 시험 데이터셋에서 accuracy, precision, recall, macro-F1, weighted-F1을 산출하고 혼동행렬로 제품별 성능을 본다. accuracy와 macro-F1은 반드시 같이 적는다. 소수 클래스가 무너져도 accuracy는 높게 나오기 때문이다.

임베딩은 t-SNE와 UMAP으로 2차원에 투영해 클래스 내부 응집도, 경계 혼동, 오분류 표본의 위치를 확인한다. attention map과 Grad-CAM으로 모델이 실제로 나사산과 연결부를 보고 있는지 확인하고, 임상 연구자의 판독 근거와 대조한다.

모든 실험은 checkpoint와 manifest와 평가 코드의 SHA-256 지문을 결과와 함께 남긴다. 지문이 없는 기존 checkpoint는 소급해 만들지 않고 hash 없음으로 표시한다.

### 6) 연구 수행 환경

AI Hub 원자료는 안심존 밖으로 나올 수 없고 코드 복사와 붙여넣기도 막혀 있다. 그래서 분석 환경 자체를 Docker 이미지 하나에 파이썬 패키지와 사전학습 가중치까지 모두 넣어 반입하고, 안심존 안에서는 번호를 눌러 실험을 실행한다. 타이핑을 줄이면 실행 오류도 줄고, 바깥과 안에서 같은 결과가 나온다.

### 7) 학생이 참여하는 부분

학생 3명은 위 1)부터 5)까지 중 공학 측이 맡은 전처리, 모델 개발, 평가와 해석 전 과정에 참여한다. 임상 판단이 필요한 라벨 검토와 임상적 유용성 평가는 임상 연구진이 하고, 학생은 그 결과를 받아 모델과 지표에 반영한다.

안심존 반입과 반출 절차는 지도교수와 연구책임자의 관리 아래 진행하며, 학생은 승인된 계정으로 원격 접속해 분석에만 참여한다.

각 학생에게는 본인이 책임지는 독립 주제와, 다른 학생과 맞물리는 접점과, 기간 말 산출물을 배정했다. 세부 내용은 3항에 적는다.

---

## 3. 학생 참여 계획

### 학생 1. 윤서준(sj): 식별 모델과 폐쇄망 실험 인프라

담당 주제는 metric learning 기반 임플란트 개체 식별과 open-set 판정이다. 안심존 안에서 실험이 재현되도록 분석 환경을 만들고, 식별 모델의 학습과 평가 파이프라인 전체를 맡는다.

1. 파이썬 패키지와 사전학습 가중치를 모두 담은 Docker 이미지를 바깥에서 빌드해 반입하고, 안심존 안에서는 번호 선택만으로 데이터 변환과 학습과 평가가 돌아가도록 실행 스크립트를 설계하고 유지한다. epoch, batch size, 입력 해상도, 학습률, seed는 설정 파일 하나로 관리해 실험 간 조건을 통제한다.
2. 원본 JSON의 모델명 필드에서 라벨을 뽑아 manifest를 만들고, 환자와 촬영건 단위 train/validation/test 분할과 k-fold 분할을 구현한다.
3. supervised 분류 기준선과 SupCon metric learning 모델을 같은 조건에서 학습하고, 백본과 라벨 체계와 prototype 정책과 거리 척도를 바꿔 가며 격자 실험을 돌린다.
4. seen 클래스 임베딩에서 클래스 조건부 Mahalanobis 거리를 구하고, validation 분포로 거절 임계값을 정한 뒤 독립 test에서 AUROC와 rejection rate를 측정한다.
5. checkpoint와 평가 결과에 manifest와 코드와 가중치의 SHA-256 지문을 함께 기록한다. 아직 안 끝난 실험은 안 끝났다고 적어, 중간 수치가 결론으로 읽히지 않게 한다.

산출물은 폐쇄망 실험 파이프라인, 식별 모델 checkpoint와 격자 비교 결과표, open-set 판정 정책 문서, 공동 논문의 모델 및 실험 파트 초안이다.

### 학생 2. 배나영(ny): 데이터 큐레이션과 영상 표준화

담당 주제는 임플란트 픽스처 자동 검출과 ROI 표준화 전처리다. 모델 성능의 상한은 결국 데이터 품질이 정한다. 출처와 촬영 조건이 다른 영상을 같은 규격으로 맞추는 일이 연구 제목의 방사선 영상 표준화에 해당한다.

1. 선정 및 제외 기준으로 자료의 적격 여부를 판정하고, 영상 품질, 픽스처 포함 여부, 라벨 존재 여부, 중복 여부, 제외 사유, 출처 구분을 CRF 정의에 맞춰 기록한다. 같은 제품이 다르게 표기된 경우(공백, 대소문자, 표기 변형)를 정규화하고, 임상 판단이 필요한 항목은 목록으로 만들어 넘긴다.
2. YOLO 계열 검출 모델을 학습해 치근단과 파노라마 영상에서 픽스처를 찾고, mAP와 IoU로 성능을 평가한다. 검출이 실패한 사례는 유형별로 분류해 원인을 본다.
3. 검출된 bounding box에서 여백 비율, 회전 보정, 해상도와 대비 정규화 규칙을 정해 동일 규격 ROI를 만든다. crop 여백, 정규화 방식, 증강 강도를 바꿔 가며 최종 식별 성능에 얼마나 영향을 주는지 ablation으로 측정한다.
4. 제품별 표본 수 분포를 분석하고, class weight와 재표집과 증강 전략의 효과를 소수 클래스 macro-F1으로 검증한다.
5. 최종 학습 데이터셋의 구성, 클래스별 표본 수, 분할 방식, 전처리 규칙을 문서로 남겨 다른 사람이 같은 데이터를 다시 만들 수 있게 한다.

산출물은 픽스처 검출 모델과 성능 보고서, ROI 표준화 전처리 모듈, 전처리 조건별 ablation 결과표, 데이터셋 기술 문서다.

### 학생 3. 김예송(ys): 성능 평가와 해석, 주위 골 환경 정량화

담당 주제는 모델 출력을 임상이 읽을 수 있는 형태로 바꾸는 일과, 연구 제목의 두 번째 축인 주위 골 환경 정량평가다.

1. accuracy, precision, recall, macro-F1, weighted-F1과 혼동행렬을 뽑는 공통 평가 스크립트를 관리해 모든 실험이 같은 기준으로 비교되게 한다. validation 결과와 test 결과는 분리해 보고한다.
2. 같은 임베딩에 t-SNE와 UMAP을 적용해 국소 군집과 전역 구조를 함께 보고, perplexity, n_neighbors, min_dist를 바꿔 가며 결과가 얼마나 흔들리는지 확인한다. 오분류 표본이 어느 경계에 몰리는지 분석해 혼동이 잦은 제품군을 찾고, 이를 학생 1의 다음 실험 설계에 넘긴다.
3. attention map과 Grad-CAM으로 모델이 본 영역을 시각화하고, 임상 연구자가 실제로 쓰는 단서(나사산 형태와 간격, 연결부 구조, 플랫폼 경계, 상부 구조물 유무)와 맞는지 대조한다. 구조 특징 항목은 present, absent, not_assessable 세 상태로 기술한다. 특히 absent와 not_assessable을 구분하는 것이 중요하다. 구조가 없는 것과 가려서 안 보이는 것은 다른 정보이기 때문이다.
4. 표준화된 ROI에서 임플란트 주위 변연골 높이, 골과 임플란트 경계의 형태, 방사선학적 밀도 프로파일 같은 정량 지표를 정의하고 산출 스크립트를 구현한다. 임상적 타당성은 정기 회의에서 검증하고, 반복 측정 시 변동이 얼마나 되는지도 함께 보고한다.
5. 실험별 결과 보고서와 학습 곡선, 혼동행렬, 시각화 아티팩트를 정리하고 공동 연구회의 발표 자료와 학술대회 초록 초안을 쓴다.

산출물은 공통 평가 스크립트, t-SNE 및 UMAP과 attention 시각화 아티팩트, 오류 분석 보고서, 주위 골 정량 지표 정의서와 산출 코드, 학술대회 발표 초록이다.

### 공통 사항

주 1회 지도교수 미팅과 월 1회 임상 및 공학 공동 연구회의에 전원 참석한다. 코드는 Git으로 관리하고 학생끼리 리뷰를 거쳐 반영한다. 실험 결과는 작성한 본인 말고 다른 학생이 재현해 본 뒤에 확정한다. 자기가 만든 결과를 자기가 검증했다고 선언하지 않는다는 뜻이다.

개인정보와 데이터 보안은 지도교수와 연구책임자의 관리를 따르며, 안심존 원자료는 어떤 경우에도 밖으로 내보내지 않는다. 착수 전 전원 IRB 및 연구윤리 교육(인간대상연구, 개인정보보호)을 이수한다.

---

## 4. 기대효과

### 가. 학술적 기대효과

임플란트 식별 관련 선행연구는 대부분 closed-set 정확도만 보고한다. 학습에 쓴 라벨 안에서 얼마나 맞혔는지를 재는 것이다. 그런데 임상에서 실제로 마주치는 상황은 학습에 없던 제품이 들어오는 경우이고, 이때 closed-set 정확도는 아무것도 말해 주지 않는다. seen과 unseen을 명시적으로 나눈 프로토콜을 세우고 거절 성능(AUROC, rejection rate)을 정확도와 함께 보고하는 실험 설계 자체가 이 연구의 기여다.

prototype 산출 정책과 거리 척도와 학습 라벨 범위를 교차한 격자 실험 결과표는 후속 연구가 그대로 참조할 수 있는 형태로 남긴다. 어떤 조합이 좋았는지뿐 아니라 어떤 조합이 안 됐는지도 같이 적는다. 안 된 조합을 기록하지 않으면 다음 사람이 같은 실험을 다시 돌린다.

기간 내 목표는 학술대회 발표 1건과 공동 논문 1편의 실험 파트 확보다.

### 나. 기술적, 임상적 기대효과

기록이 없는 임플란트를 식별할 때 임상가를 보조하는 도구를 만든다. 다만 모델이 제품 하나를 확정해 주는 방식은 아니다. 유사도 상위 후보를 근거와 함께 제시하고, 학습에 없던 제품으로 판단되면 답을 내지 않고 반려한다.

정확도만큼 중요한 것이 틀린 확신을 주지 않는 것이다. 학습에 없던 제품에 대해 모델이 그럴듯한 답을 내놓으면, 임상가가 확인 없이 받아들일 위험이 정보가 없는 상태보다 더 크다. 거절 기능이 그 위험을 줄인다.

ROI 표준화 모듈은 식별 과제에만 쓰이지 않는다. 주위 골 높이 측정처럼 같은 영상에서 다른 지표를 뽑는 후속 과제에 그대로 재사용할 수 있다. 촬영 조건이 정규화되지 않으면 골 높이 측정값도 촬영 배율에 따라 흔들린다.

### 다. 교육적 기대효과

학생 입장에서 이 과제의 값어치는 전 주기를 한 번 돌아 본다는 데 있다. 데이터 확보와 적격성 판정, 전처리, 학습, 평가, 해석, 문서화까지 끊기지 않고 이어진다. 수업 과제는 보통 이미 정리된 데이터에서 시작하고 정확도 수치에서 끝난다.

폐쇄망에서 연구해 본 경험도 남는다. 의료 AI는 대부분 데이터를 밖으로 못 가져나오는 환경에서 진행된다. 환경 자체를 이미지로 만들어 반입하고, 안에서 재현 가능하게 유지하고, 결과에 지문을 남기는 습관은 그 다음 현장에서 바로 쓰인다.

IRB, 증례기록서, 비식별화 같은 임상연구 절차를 공학 전공 학부생이 밟아 볼 기회는 흔치 않다. 데이터에 사람이 걸려 있을 때 무엇을 지켜야 하는지 문서와 절차로 익히게 된다.

자기가 낸 결과를 다른 사람이 재현한 뒤에 확정하는 습관도 여기서 들인다. 자기 검증으로 넘어간 수치가 나중에 무너지는 일을 한 번 겪어 보는 편이 낫다.

### 라. 산학 및 지역연계 기대효과

임상과 공학이 같은 데이터를 놓고 한 주기를 완주하면, 다음 과제에서는 협의 과정이 짧아진다. 이번 연구에서 확보하는 것은 모델만이 아니라 공동 실험 프로토콜이다. 라벨 검토를 누가 어떤 기준으로 하는지, 모델 출력을 임상이 어떤 형식으로 받아야 읽을 수 있는지, 성능 수치를 어느 선까지 신뢰할지에 대한 합의가 문서로 남는다.

이 프로토콜과 검증된 파이프라인은 후속 과제나 실증 연계의 출발점이 된다.

### 마. 예상되는 한계

기대효과와 함께 적어 둘 한계가 있다.

첫째, 미지 제품 거절 성능이 임상에서 쓸 만한 수준에 못 미칠 수 있다. seen 클래스를 벌리도록 학습한 임베딩이 학습에 없던 클래스를 잘 골라낸다는 보장은 없다. 그 경우 결과는 실패가 아니라 어떤 unseen 제품이 어떤 seen 제품으로 흡수되는지에 대한 매핑 분석으로 보고한다.

둘째, 표본 수가 적은 제품은 끝까지 어려울 가능성이 높다. accuracy는 올라가도 macro-F1은 안 따라오는 상황이 이미 예비 실험에서 관찰됐다. 두 지표를 항상 같이 적는 이유다.

셋째, AI Hub 안심존 승인 시점과 자료 품질 검토 결과에 따라 실제 사용 가능한 자료 수가 계획보다 줄 수 있다. 그 경우 라벨 수를 줄여 문제를 좁히고, 축소된 범위를 결과보고서에 명시한다.

---

## 5. 연구 일정

참여 기간은 12개월이며, 모연구(IRB 승인일로부터 24개월)의 2분기부터 5분기 구간에 해당한다. 착수 시점은 AI Hub 안심존 이용 승인과 IRB 승인 일정에 따라 달라진다.

### 5.1. 단계별 일정

| 단계 | 세부 추진 내용 | 1분기 | 2분기 | 3분기 | 4분기 |
|---|---|:-:|:-:|:-:|:-:|
| 1 | 연구윤리 교육 이수, 선행연구 조사, 안심존 이용 절차 숙지 | ■ | | | |
| 2 | 폐쇄망 분석 환경 구축 및 반입, 데이터 적격성 검토 | ■ | ■ | | |
| 3 | 픽스처 검출 모델 학습, ROI 표준화 전처리 | | ■ | ■ | |
| 4 | 개체 식별 모델 학습 및 비교 | | ■ | ■ | ■ |
| 5 | Open-set 판정 규칙 설계, 미지 제품 평가 | | | ■ | ■ |
| 6 | 주위 골 환경 정량 지표 개발 및 검증 | | | ■ | ■ |
| 7 | 성능 평가, 임베딩 시각화, 오류 분석 | | | ■ | ■ |
| 8 | 결과 정리, 보고서 및 학술대회 초록 작성 | | | | ■ |

### 5.2. 월별 일정과 담당

| 월 | 주요 활동 | 주 담당 | 점검 항목 |
|---:|---|---|---|
| 1 | 연구윤리 및 개인정보보호 교육 이수, 선행연구 20편 정독과 발표 | 전원 | 선행연구 리뷰 자료 |
| 2 | 안심존 계정 및 이용 승인 진행, 분석용 Docker 이미지 빌드와 반입 | 윤서준 | 폐쇄망 GPU 동작 확인 |
| 3 | 데이터 적격성 검토, 라벨 정규화, manifest와 분할 생성 | 배나영, 윤서준 | 클래스별 표본 수 분포표 |
| 4 | 픽스처 검출 모델 학습과 성능 평가 | 배나영 | 검출 mAP, 실패 사례 분류 |
| 5 | ROI 표준화 규칙 확정, 전처리 조건별 ablation | 배나영 | 전처리 조건 비교표 |
| 6 | supervised 분류 기준선 확립, 백본별 비교 | 윤서준 | 기준선 test 성능표 |
| 7 | SupCon metric learning 학습, prototype과 거리 척도 격자 실험 | 윤서준 | 격자 실험 결과표 |
| 8 | 공통 평가 스크립트 정비, t-SNE와 UMAP 시각화 | 김예송 | 임베딩 시각화 아티팩트 |
| 9 | Open-set 임계값 설계, 미지 제품 거절 성능 평가 | 윤서준, 김예송 | AUROC, 매핑 분포 분석 |
| 10 | 주위 골 정량 지표 정의와 구현, 임상 타당성 검토 | 김예송 | 지표 정의서, 재현성 측정 |
| 11 | attention 및 Grad-CAM 해석, 오분류 사례 임상 대조 | 김예송, 배나영 | 오류 분석 보고서 |
| 12 | 최종 결과 정리, 결과보고서와 학술대회 초록 작성 | 전원 | 결과보고서, 초록 |

### 5.3. 중간 점검

3개월차에는 데이터셋 구성과 분할이 확정됐는지, 폐쇄망에서 학습이 도는지 본다. 6개월차에는 분류 기준선이 선행연구 수준에 닿았는지 확인하고 metric learning으로 넘어갈지 판단한다. 9개월차에는 open-set 판정이 쓸 만한 거절 성능을 내는지 보고, 미달이면 prototype 정책이나 학습 라벨 범위를 조정한다. 12개월차에 결과보고서를 제출하고 공동 연구회의에서 발표한다.

안심존 승인과 환경 반입은 외부 절차에 달려 있어 일정이 밀릴 수 있다. 그 경우 2단계와 3단계를 병행한다.

---

## 6. 참고 문헌

### 6.1. 임플란트 식별 및 임상 응용

1. Lubbad, M. A. H., Kurtulus, I. L., Karaboga, D., Kilic, K., Basturk, A., Akay, B., Nalbantoglu, O. U., Yilmaz, O. M. D., Ayata, M., Yilmaz, S., & Pacal, I. (2024). A comparative analysis of deep learning-based approaches for classifying dental implants decision support system. *Journal of Imaging Informatics in Medicine*, 37(5), 2559-2580.
2. Ibraheem, W. I. (2024). Accuracy of artificial intelligence models in dental implant fixture identification and classification from radiographs: A systematic review. *Diagnostics (Basel)*, 14(8), 806.
3. Alqutaibi, A. Y., Algabri, R. S., Elawady, D., & Ibrahim, W. I. (2025). Advancements in artificial intelligence algorithms for dental implant identification: A systematic review with meta-analysis. *The Journal of Prosthetic Dentistry*, 134(4), 1089-1098.
4. Benakatti, V. B., Nayakar, R. P., & Anandhalli, M. (2021). Machine learning for identification of dental implant systems based on shape: A descriptive study. *Journal of Indian Prosthodontic Society*, 21(4), 405-411.
5. Chaurasia, A., Namachivayam, A., Koca-Ünsal, R. B., & Lee, J. H. (2024). Deep-learning performance in identifying and classifying dental implant systems from dental imaging: A systematic review and meta-analysis. *Journal of Periodontal & Implant Science*, 54(1), 3-12.
6. Colgan, P. J. (1999). Implant identification system. *International Dental Journal*, 49(2), 122-124.
7. da Mata Santos, R. P., Vieira Oliveira Prado, H. E., Soares Aranha Neto, I., Alves de Oliveira, G. A., Vespasiano Silva, A. I., Zenóbio, E. G., & Manzi, F. R. (2021). Automated identification of dental implants using artificial intelligence. *The International Journal of Oral & Maxillofacial Implants*, 36(5), 918-923.
8. Park, J. H., Moon, H. S., Jung, H. I., Hwang, J., Choi, Y. H., & Kim, J. E. (2023). Deep learning and clustering approaches for dental implant size classification based on periapical radiographs. *Scientific Reports*, 13(1), 16856.
9. Guo, J., Tsai, P. W., Xue, X., Wu, D., Van, Q. T., Kaluarachchi, C. N., Dang, H. T., & Chintha, N. (2022). TVGG dental implant identification system. *Frontiers in Pharmacology*, 13, 948283.
10. Hsiao, C. Y., Bai, H., Ling, H., & Yang, J. (2023). Artificial intelligence in identifying dental implant systems on radiographs. *The International Journal of Periodontics & Restorative Dentistry*, 43(3), 363-368.
11. Kong, H. J., Eom, S. H., Yoo, J. Y., & Lee, J. H. (2023). Identification of 130 dental implant types using ensemble deep learning. *The International Journal of Oral & Maxillofacial Implants*, 38(1), 150-156.
12. Lee, J. H., Kim, Y. T., & Lee, J. B. (2024). Identification of dental implant systems from low-quality and distorted dental radiographs using AI trained on a large multi-center dataset. *Scientific Reports*, 14(1), 12606.
13. Lee, J. H., & Jeong, S. N. (2020). Efficacy of deep convolutional neural network algorithm for the identification and classification of dental implant systems, using panoramic and periapical radiographs: A pilot study. *Medicine*, 99(26), e20787.
14. Michelinakis, G., Sharrock, A., & Barclay, C. W. (2006). Identification of dental implants through the use of Implant Recognition Software (IRS). *International Dental Journal*, 56(4), 203-208.
15. Park, W., Schwendicke, F., Krois, J., Huh, J. K., & Lee, J. H. (2023). Identification of dental implant systems using a large-scale multicenter data set. *Journal of Dental Research*, 102(7), 727-733.
16. Sahiwal, I. G., Woody, R. D., Benson, B. W., & Guillen, G. E. (2002). Radiographic identification of threaded endosseous dental implants. *The Journal of Prosthetic Dentistry*, 87(5), 563-577.
17. Sukegawa, S., Yoshii, K., Hara, T., Tanaka, F., Taki, Y., Inoue, Y., Yamashita, K., Nakai, F., Nakai, Y., Miyazaki, R., Ishihama, T., & Miyake, M. (2025). Optimizing dental implant identification using deep learning leveraging artificial data. *Scientific Reports*, 15(1), 3724.
18. Takahashi, T., Nozaki, K., Gonda, T., Mameno, T., Wada, M., & Ikebe, K. (2020). Identification of dental implants using deep learning: Pilot study. *International Journal of Implant Dentistry*, 6(1), 53.
19. Tiryaki, B., Ozdogan, A., Guller, M. T., Miloglu, O., Oral, E. A., & Ozbek, I. Y. (2025). Dental implant brand and angle identification using deep neural networks. *The Journal of Prosthetic Dentistry*, 133(6), 1528-1534.
20. Zhao, Y., Zhu, L., Wang, W., Lv, L., Li, Q., Liu, Y., Xi, J., & Yi, C. (2025). Progressive multi-task learning for fine-grained dental implant classification and segmentation in CBCT image. *Computers in Biology and Medicine*, 189, 109896.

### 6.2. 인공지능 방법론

21. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*.
22. Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., & Krishnan, D. (2020). Supervised contrastive learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 18661-18673.
23. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). FaceNet: A unified embedding for face recognition and clustering. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 815-823.
24. Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical networks for few-shot learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4077-4087.
25. Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. *Advances in Neural Information Processing Systems (NeurIPS)*, 31, 7167-7177.
26. Scheirer, W. J., Rocha, A., Sapkota, A., & Boult, T. E. (2013). Toward open set recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 35(7), 1757-1772.
27. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770-778.
28. Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976-11986.
29. Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). Class-balanced loss based on effective number of samples. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 9268-9277.
30. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *IEEE International Conference on Computer Vision (ICCV)*, 618-626.
31. van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579-2605.
32. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. *arXiv preprint arXiv:1802.03426*.

### 6.3. 데이터 출처

33. 한국지능정보사회진흥원(NIA). 「인체 내 식립된 임플란트 영상 데이터」. AI-Hub. https://aihub.or.kr
34. Mendeley Data. *Dental Implant Dataset*. (2024).
35. Roboflow Universe. *Dental Implants 2.0 Computer Vision Dataset*. (2022).
