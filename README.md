# Kaggle Audio Classification (2026 1-2)

서울과학기술대학교 머신러닝 2차 Kaggle 프로젝트(오디오 분류) 솔루션입니다.

## Result
- Rank: 1 / 86
- Competition: https://www.kaggle.com/competitions/2026-1-2
- Task: Audio Classification

## Repository Structure
- `train_base.py`, `train_mixup.py`, `train_staccato.py`, `train_staccato2.py`: 학습 파이프라인
- `dataset.py`, `model.py`: 데이터셋/모델 구성
- `predict.py`: 추론 및 제출 생성
- `calibrate_val.py`: 임계값 보정
- `generate_visualizations.py`: 리포트용 시각화 생성
- `submission.csv`: 제출 파일 예시
- `Report.docx`: 최종 보고서
- `assets/`: 분석/시각화 이미지

## Visuals
![Class Distribution](assets/fig1_class_distribution.png)
![Domain Shift RMS](assets/fig2_domain_shift_rms.png)
![Mel Gallery](assets/fig3_mel_gallery.png)

## Notes
- 이 저장소는 실험 재현과 결과 설명을 위해 제출 코드와 핵심 산출물을 정리한 버전입니다.
- 데이터 원본 및 일부 대회 자산은 대회 정책에 따라 포함하지 않습니다.
