import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정: Streamlit Cloud에서는 packages.txt로 설치한 Noto CJK 사용
try:
    fm.findfont("Noto Sans CJK KR", fallback_to_default=False)
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
except Exception:
    # 로컬 Windows 환경의 기본 한글 폰트
    try:
        fm.findfont("Malgun Gothic", fallback_to_default=False)
        plt.rcParams["font.family"] = "Malgun Gothic"
    except Exception:
        # 한글 폰트가 없는 환경에서도 마이너스 기호가 깨지지 않도록 설정
        pass
plt.rcParams["axes.unicode_minus"] = False

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    mean_absolute_error,
    confusion_matrix,
    classification_report,
)

try:
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


# ------------------------------------------------------------
# 기본 설정
# ------------------------------------------------------------
st.set_page_config(
    page_title="인도 대기질 등급 예측 AI",
    page_icon="🌫️",
    layout="wide",
)

FEATURES = ["PM2.5", "PM10", "NO2", "NH3", "CO", "SO2", "O3"]
CLASS_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
TARGET = "AQI_Bucket"

st.title("🌫️ 인도 대기질 등급 예측 AI")
st.caption("대기오염물질 데이터를 이용해 대기질 등급을 예측하고 머신러닝 모델의 성능을 비교합니다.")

st.info(
    "사용 데이터: Kaggle의 Air Quality Data in India 중 city_day.csv "
    "| 기본 분석 설정: 훈련·테스트 8:2, random_state=42, 핵심 변수 7개"
)

with st.sidebar:
    st.header("분석 설정")
    test_size = st.slider("테스트 데이터 비율", 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)
    n_estimators = st.slider("랜덤 포레스트 트리 개수", 100, 1000, 500, 100)
    run_button = st.button("모델 학습 및 분석 실행", type="primary", use_container_width=True)

st.markdown(
    """
    **분석 대상 등급:** Good → Satisfactory → Moderate → Poor → Very Poor → Severe

    앱을 시작하려면 `city_day.csv` 파일을 업로드하세요. 파일은 Kaggle의
    *Air Quality Data in India* 데이터셋에서 받을 수 있습니다.
    """
)

uploaded_file = st.file_uploader("city_day.csv 업로드", type=["csv"])

if uploaded_file is None:
    st.warning("먼저 city_day.csv 파일을 업로드하세요.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"CSV 파일을 읽을 수 없습니다: {exc}")
    st.stop()

if TARGET not in raw_df.columns:
    st.error(f"업로드한 파일에 '{TARGET}' 열이 없습니다. 올바른 city_day.csv인지 확인하세요.")
    st.stop()

missing_features = [col for col in FEATURES if col not in raw_df.columns]
if missing_features:
    st.error(f"필수 오염물질 열이 없습니다: {', '.join(missing_features)}")
    st.stop()

# ------------------------------------------------------------
# 데이터 개요 및 전처리
# ------------------------------------------------------------
st.header("1. 데이터 확인")
c1, c2, c3 = st.columns(3)
c1.metric("원본 데이터 행 수", f"{len(raw_df):,}")
c2.metric("원본 변수 수", f"{raw_df.shape[1]:,}")
c3.metric("도시 수", f"{raw_df['City'].nunique():,}" if "City" in raw_df.columns else "정보 없음")

with st.expander("원본 데이터 미리보기"):
    st.dataframe(raw_df.head(20), use_container_width=True)

with st.expander("원본 데이터 결측치 확인"):
    missing_table = raw_df.isna().sum().rename("결측치 수").to_frame()
    missing_table["결측 비율(%)"] = (missing_table["결측치 수"] / len(raw_df) * 100).round(2)
    st.dataframe(missing_table, use_container_width=True)

# AQI_Bucket에 결측치가 있는 행 제거
data = raw_df[raw_df[TARGET].notna()].copy()

# 등급 이름 표준화
data[TARGET] = data[TARGET].astype(str).str.strip()
valid_labels = [label for label in CLASS_ORDER if label in set(data[TARGET])]
unexpected = sorted(set(data[TARGET]) - set(CLASS_ORDER))
if unexpected:
    st.warning(f"기본 등급 목록에 없는 값은 제외합니다: {unexpected}")
    data = data[data[TARGET].isin(CLASS_ORDER)].copy()

if data.empty:
    st.error("유효한 AQI_Bucket 데이터가 없습니다.")
    st.stop()

# 선택된 7개 핵심 변수 및 목표 변수만 사용
model_df = data[FEATURES + [TARGET]].copy()
for col in FEATURES:
    model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

# 실제 데이터에 존재하는 클래스만 순서대로 사용
class_order = [label for label in CLASS_ORDER if label in model_df[TARGET].unique()]
model_df = model_df[model_df[TARGET].isin(class_order)].copy()

st.subheader("전처리 결과")
p1, p2, p3 = st.columns(3)
p1.metric("레이블 결측 제거 후 행 수", f"{len(model_df):,}")
p2.metric("사용 핵심 변수", len(FEATURES))
p3.metric("예측 등급 수", len(class_order))

st.write("사용 변수:", ", ".join(FEATURES))
st.write("제외한 변수: City, Date, AQI 및 나머지 오염물질 변수")
st.caption("AQI는 AQI_Bucket과 직접적으로 연결되는 값이므로 예측에 사용하지 않아 데이터 누출을 방지합니다.")

st.subheader("등급별 데이터 수")
class_counts = model_df[TARGET].value_counts().reindex(class_order, fill_value=0)
st.bar_chart(class_counts)

# 최소 표본 수 확인
counts = model_df[TARGET].value_counts()
if len(counts) < 2 or counts.min() < 2:
    st.error("각 등급에 최소 2개 이상의 데이터가 있어야 층화 분할이 가능합니다.")
    st.stop()

# ------------------------------------------------------------
# 학습
# ------------------------------------------------------------
if run_button:
    with st.spinner("데이터 분할 및 모델 학습 중입니다. 데이터 크기에 따라 잠시 걸릴 수 있습니다."):
        X = model_df[FEATURES]
        y = model_df[TARGET]

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y,
            test_size=float(test_size),
            random_state=int(random_state),
            stratify=y,
        )

        # 등급 순서 인코딩: 등급 오차 및 QWK 계산용
        label_to_num = {label: i for i, label in enumerate(class_order)}
        y_test_num = y_test.map(label_to_num).to_numpy()

        results = []
        fitted = {}
        predictions = {}
        importances = None
        preprocessing_info = {}

        for strategy in ["mean", "median"]:
            imputer = SimpleImputer(strategy=strategy)
            X_train_imp = pd.DataFrame(
                imputer.fit_transform(X_train_raw),
                columns=FEATURES,
                index=X_train_raw.index,
            )
            X_test_imp = pd.DataFrame(
                imputer.transform(X_test_raw),
                columns=FEATURES,
                index=X_test_raw.index,
            )

            # 훈련 데이터로만 정규화 기준을 학습
            scaler = MinMaxScaler()
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train_imp),
                columns=FEATURES,
                index=X_train_imp.index,
            )
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test_imp),
                columns=FEATURES,
                index=X_test_imp.index,
            )

            preprocessing_info[strategy] = {
                "imputer": imputer,
                "scaler": scaler,
                "X_train_imputed": X_train_imp,
                "X_test_imputed": X_test_imp,
                "X_train_scaled": X_train_scaled,
                "X_test_scaled": X_test_scaled,
            }

            # 1) 다항 로지스틱 회귀
            multi = LogisticRegression(
                solver="lbfgs",
                max_iter=3000,
                random_state=int(random_state),
            )
            multi.fit(X_train_scaled, y_train)
            pred_multi = multi.predict(X_test_scaled)

            # 2) 랜덤 포레스트
            forest = RandomForestClassifier(
                n_estimators=int(n_estimators),
                random_state=int(random_state),
                n_jobs=-1,
                class_weight=None,
            )
            forest.fit(X_train_scaled, y_train)
            pred_forest = forest.predict(X_test_scaled)

            fitted[f"다항 로지스틱 ({strategy})"] = multi
            fitted[f"랜덤 포레스트 ({strategy})"] = forest
            predictions[f"다항 로지스틱 ({strategy})"] = pred_multi
            predictions[f"랜덤 포레스트 ({strategy})"] = pred_forest

            # 3) 순서형 로지스틱 회귀 (statsmodels)
            if STATSMODELS_AVAILABLE:
                try:
                    y_train_cat = pd.Categorical(y_train, categories=class_order, ordered=True)
                    y_train_ord = pd.Series(y_train_cat.codes, index=y_train.index)
                    ordinal_model = OrderedModel(
                        y_train_ord,
                        X_train_scaled,
                        distr="logit",
                    )
                    ordinal_result = ordinal_model.fit(method="bfgs", disp=False, maxiter=1000)
                    pred_ord_codes = np.asarray(ordinal_result.model.predict(
                        ordinal_result.params, exog=X_test_scaled
                    )).argmax(axis=1)
                    pred_ord = np.array(class_order, dtype=object)[pred_ord_codes]
                    fitted[f"순서형 로지스틱 ({strategy})"] = ordinal_result
                    predictions[f"순서형 로지스틱 ({strategy})"] = pred_ord
                except Exception as exc:
                    st.warning(f"순서형 로지스틱 회귀({strategy}) 학습에 실패했습니다: {exc}")

            # 지표 계산
            for model_name in [
                f"다항 로지스틱 ({strategy})",
                f"랜덤 포레스트 ({strategy})",
            ] + ([f"순서형 로지스틱 ({strategy})"] if f"순서형 로지스틱 ({strategy})" in predictions else []):
                pred = predictions[model_name]
                pred_num = pd.Series(pred).map(label_to_num).to_numpy()
                results.append({
                    "모델": model_name,
                    "정확도": accuracy_score(y_test, pred),
                    "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
                    "평균 등급 오차": mean_absolute_error(y_test_num, pred_num),
                    "QWK": cohen_kappa_score(y_test_num, pred_num, weights="quadratic"),
                })

        metrics_df = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
        st.session_state["aqi_results"] = {
            "metrics": metrics_df,
            "fitted": fitted,
            "predictions": predictions,
            "y_test": y_test,
            "y_test_num": y_test_num,
            "class_order": class_order,
            "label_to_num": label_to_num,
            "features": FEATURES,
            "preprocessing": preprocessing_info,
            "X_test_raw": X_test_raw,
            "n_estimators": int(n_estimators),
        }

# ------------------------------------------------------------
# 결과 표시
# ------------------------------------------------------------
if "aqi_results" not in st.session_state:
    st.info("왼쪽 메뉴의 '모델 학습 및 분석 실행' 버튼을 눌러 분석을 시작하세요.")
    st.stop()

result = st.session_state["aqi_results"]
metrics_df = result["metrics"]

st.header("2. 모델 성능 비교")
display_metrics = metrics_df.copy()
for col in ["정확도", "Macro F1", "QWK"]:
    display_metrics[col] = (display_metrics[col] * 100).round(2).astype(str) + "%"
display_metrics["평균 등급 오차"] = display_metrics["평균 등급 오차"].round(3)
st.dataframe(display_metrics, use_container_width=True, hide_index=True)

best_row = metrics_df.sort_values(["Macro F1", "QWK"], ascending=False).iloc[0]
st.success(
    f"현재 실행에서 Macro F1이 가장 높은 모델은 **{best_row['모델']}**이며, "
    f"정확도 {best_row['정확도']:.2%}, Macro F1 {best_row['Macro F1']:.2%}입니다."
)

chart_df = metrics_df.set_index("모델")[["정확도", "Macro F1", "QWK"]]
st.subheader("모델별 성능 지표")
st.bar_chart(chart_df)

st.caption(
    "평균 등급 오차는 예측 등급과 실제 등급 사이의 단계 차이를 평균한 값입니다. "
    "QWK(Quadratic Weighted Kappa)는 등급 간 순서와 오차 크기를 반영합니다."
)

st.header("3. 혼동 행렬 및 분류 성능")
model_options = list(result["predictions"].keys())
selected_model = st.selectbox("확인할 모델 선택", model_options)
selected_pred = result["predictions"][selected_model]
cm = confusion_matrix(result["y_test"], selected_pred, labels=result["class_order"])

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(cm)
ax.set_xticks(range(len(result["class_order"])))
ax.set_yticks(range(len(result["class_order"])))
ax.set_xticklabels(result["class_order"], rotation=35, ha="right")
ax.set_yticklabels(result["class_order"])
ax.set_xlabel("예측 등급")
ax.set_ylabel("실제 등급")
ax.set_title(f"혼동 행렬: {selected_model}")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
fig.colorbar(im, ax=ax)
st.pyplot(fig)
plt.close(fig)

report = classification_report(
    result["y_test"],
    selected_pred,
    labels=result["class_order"],
    output_dict=True,
    zero_division=0,
)
report_df = pd.DataFrame(report).T.round(3)
st.dataframe(report_df, use_container_width=True)

st.header("4. 랜덤 포레스트 변수 중요도")
rf_name = "랜덤 포레스트 (median)"
if rf_name in result["fitted"]:
    rf_model = result["fitted"][rf_name]
    importance_df = pd.DataFrame({
        "변수": FEATURES,
        "중요도": rf_model.feature_importances_,
    }).sort_values("중요도", ascending=False)
    importance_df["중요도(%)"] = (importance_df["중요도"] * 100).round(2)
    st.bar_chart(importance_df.set_index("변수")["중요도"])
    st.dataframe(importance_df, use_container_width=True, hide_index=True)
    st.caption("변수 중요도는 해당 모델의 예측에 기여한 정도이며, 인과관계나 건강 위험도를 의미하지 않습니다.")
else:
    st.info("중앙값 대체 랜덤 포레스트 결과가 없습니다.")

st.header("5. 새 데이터로 대기질 등급 예측")
st.write("아래에 7개 오염물질 농도를 입력하면 중앙값 대체 랜덤 포레스트 모델로 등급을 예측합니다.")
if rf_name not in result["fitted"]:
    st.warning("예측 기능을 사용하려면 중앙값 대체 랜덤 포레스트 모델이 학습되어야 합니다.")
else:
    med_info = result["preprocessing"]["median"]
    imputer = med_info["imputer"]
    scaler = med_info["scaler"]
    rf_model = result["fitted"][rf_name]

    with st.form("prediction_form"):
        input_values = {}
        cols = st.columns(4)
        for i, feature in enumerate(FEATURES):
            # 훈련 데이터 중앙값을 기본 입력값으로 사용
            default_value = float(med_info["X_train_imputed"][feature].median())
            with cols[i % 4]:
                input_values[feature] = st.number_input(
                    feature,
                    min_value=0.0,
                    value=max(0.0, default_value),
                    step=0.1,
                    format="%.3f",
                )
        predict_clicked = st.form_submit_button("대기질 등급 예측", type="primary")

    if predict_clicked:
        new_df = pd.DataFrame([input_values], columns=FEATURES)
        new_imputed = pd.DataFrame(imputer.transform(new_df), columns=FEATURES)
        new_scaled = pd.DataFrame(scaler.transform(new_imputed), columns=FEATURES)
        predicted_label = rf_model.predict(new_scaled)[0]
        st.subheader(f"예측 결과: {predicted_label}")
        if hasattr(rf_model, "predict_proba"):
            probabilities = rf_model.predict_proba(new_scaled)[0]
            probability_df = pd.DataFrame({
                "등급": rf_model.classes_,
                "예측 확률(%)": probabilities * 100,
            }).sort_values("예측 확률(%)", ascending=False)
            st.dataframe(probability_df.round(2), use_container_width=True, hide_index=True)
            st.bar_chart(probability_df.set_index("등급")["예측 확률(%)"])

st.header("6. 분석 결과 다운로드")
download_df = pd.DataFrame({
    "실제 등급": result["y_test"].to_numpy(),
})
for name, pred in result["predictions"].items():
    download_df[name] = pred

d1, d2 = st.columns(2)
with d1:
    st.download_button(
        "성능 비교표 CSV 다운로드",
        data=metrics_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="aqi_model_metrics.csv",
        mime="text/csv",
        use_container_width=True,
    )
with d2:
    st.download_button(
        "테스트 데이터 예측 결과 CSV 다운로드",
        data=download_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="aqi_test_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.divider()
st.caption(
    "주의: 이 웹앱의 예측 결과는 학습 데이터와 모델에 기반한 교육·연구용 추정치입니다. "
    "공식 대기질 측정값이나 건강·안전 판단을 대체하지 않습니다."
)
