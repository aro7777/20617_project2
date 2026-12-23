import warnings
warnings.filterwarnings('ignore')

import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Korean font support (Streamlit Community Cloud: packages.txt installs Noto CJK)
for font_name in ['Noto Sans CJK KR', 'Malgun Gothic', 'AppleGothic']:
    try:
        fm.findfont(font_name, fallback_to_default=False)
        plt.rcParams['font.family'] = font_name
        break
    except Exception:
        continue
plt.rcParams['axes.unicode_minus'] = False

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             mean_absolute_error, confusion_matrix)

try:
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

st.set_page_config(page_title='인도 대기질 등급 예측 AI', page_icon='🌫️', layout='wide')

TARGET = 'AQI_Bucket'
CORE_FEATURES = ['PM2.5', 'PM10', 'NO2', 'NH3', 'CO', 'SO2', 'O3']
ALL_GAS_FEATURES = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
CLASS_ORDER = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']

st.title('🌫️ 인도 대기질 등급 예측 AI')
st.caption('7개 핵심 기체 변수와 12개 전체 기체 변수를 선택해 전처리 및 3가지 분류 모델을 비교합니다.')

with st.sidebar:
    st.header('분석 설정')
    feature_mode = st.radio('사용할 기체 변수', ['핵심 기체 7개', '전체 기체 12개'], index=0)
    features = CORE_FEATURES if feature_mode == '핵심 기체 7개' else ALL_GAS_FEATURES
    test_size = st.slider('테스트 데이터 비율', 0.1, 0.4, 0.2, 0.05)
    random_state = st.number_input('Random state', min_value=0, max_value=9999, value=42, step=1)
    n_estimators = st.slider('랜덤 포레스트 트리 개수', 100, 1000, 500, 100)
    run = st.button('모델 학습 및 분석 실행', type='primary', use_container_width=True)

st.info('분석 순서: City·Date·AQI 제외 → AQI_Bucket 결측 행 제거 → 8:2 분할 → Min-Max 정규화 → 평균값/중앙값 대체 → 3개 모델 비교')
st.markdown('**예측 등급 순서:** Good → Satisfactory → Moderate → Poor → Very Poor → Severe')

uploaded = st.file_uploader('Kaggle의 city_day.csv 업로드', type=['csv'])
if uploaded is None:
    st.warning('분석을 시작하려면 city_day.csv 파일을 업로드하세요.')
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as e:
    st.error(f'CSV를 읽을 수 없습니다: {e}')
    st.stop()

missing_cols = [c for c in features + [TARGET] if c not in raw.columns]
if missing_cols:
    st.error('필수 열이 없습니다: ' + ', '.join(missing_cols))
    st.stop()

st.header('1. 원본 데이터 확인')
a, b, c = st.columns(3)
a.metric('원본 행 수', f'{len(raw):,}')
b.metric('원본 열 수', f'{raw.shape[1]:,}')
c.metric('분석 변수 수', len(features))
with st.expander('원본 데이터 미리보기'):
    st.dataframe(raw.head(20), use_container_width=True)
with st.expander('원본 결측치 현황'):
    miss = raw.isna().sum().to_frame('결측치 수')
    miss['결측 비율(%)'] = (miss['결측치 수'] / len(raw) * 100).round(2)
    st.dataframe(miss, use_container_width=True)

# Drop rows without target; retain all selected pollutant columns.
data = raw.loc[raw[TARGET].notna(), features + [TARGET]].copy()
data[TARGET] = data[TARGET].astype(str).str.strip()
data = data[data[TARGET].isin(CLASS_ORDER)].copy()
for col in features:
    data[col] = pd.to_numeric(data[col], errors='coerce')
class_order = [x for x in CLASS_ORDER if x in data[TARGET].unique()]
if len(class_order) < 2:
    st.error('학습에 필요한 대기질 등급이 2개 미만입니다.')
    st.stop()

st.header('2. 전처리 결과')
x1, x2, x3 = st.columns(3)
x1.metric('정답 결측 제거 후 행 수', f'{len(data):,}')
x2.metric('사용 기체 변수', len(features))
x3.metric('예측 등급 수', len(class_order))
st.write('**사용 변수:** ' + ', '.join(features))
st.write('**제외 변수:** City, Date, AQI')
st.caption('AQI는 AQI_Bucket과 직접적으로 연결되어 있어 정답 누출을 방지하기 위해 제외합니다. 나머지 기체 변수는 선택한 분석 모드에 따라 유지합니다.')
counts = data[TARGET].value_counts().reindex(class_order, fill_value=0)
st.bar_chart(counts)

if counts.min() < 2:
    st.error('각 등급에 최소 2개 이상의 데이터가 있어야 층화 분할이 가능합니다.')
    st.stop()

if run:
    with st.spinner('데이터 분할, 정규화, 결측치 대체 및 모델 학습 중입니다...'):
        X = data[features]
        y = data[TARGET]
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=float(test_size), random_state=int(random_state), stratify=y
        )

        # Normalize first, fitting the scaler on training data only.
        # MinMaxScaler preserves NaN values; imputation is performed after scaling.
        scaler = MinMaxScaler()
        X_train_scaled_nan = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=features, index=X_train_raw.index)
        X_test_scaled_nan = pd.DataFrame(scaler.transform(X_test_raw), columns=features, index=X_test_raw.index)

        metrics_rows = []
        predictions = {}
        train_predictions = {}
        confusion_data = {}
        transformed = {}
        fitted_models = {}
        ordinal_notes = {}

        for strategy in ['mean', 'median']:
            imputer = SimpleImputer(strategy=strategy)
            X_train = pd.DataFrame(imputer.fit_transform(X_train_scaled_nan), columns=features, index=X_train_scaled_nan.index)
            X_test = pd.DataFrame(imputer.transform(X_test_scaled_nan), columns=features, index=X_test_scaled_nan.index)
            transformed[strategy] = (X_train, X_test)

            models = {
                '다항 로지스틱 회귀': LogisticRegression(solver='lbfgs', max_iter=5000, random_state=int(random_state)),
                '랜덤 포레스트': RandomForestClassifier(n_estimators=int(n_estimators), random_state=int(random_state), n_jobs=-1)
            }
            for model_name, model in models.items():
                model.fit(X_train, y_train)
                pred_train = model.predict(X_train)
                pred_test = model.predict(X_test)
                train_predictions[(model_name, strategy)] = pred_train
                predictions[(model_name, strategy)] = pred_test
                fitted_models[(model_name, strategy)] = model

            # Ordinal logistic regression (proportional-odds model)
            if HAS_STATSMODELS:
                try:
                    y_cat = pd.Categorical(y_train, categories=class_order, ordered=True)
                    y_codes = pd.Series(y_cat.codes, index=y_train.index)
                    ordinal = OrderedModel(y_codes, X_train, distr='logit')
                    ordinal_fit = ordinal.fit(method='bfgs', disp=False, maxiter=2000)
                    train_probs = np.asarray(ordinal_fit.model.predict(ordinal_fit.params, exog=X_train))
                    test_probs = np.asarray(ordinal_fit.model.predict(ordinal_fit.params, exog=X_test))
                    train_codes = train_probs.argmax(axis=1)
                    test_codes = test_probs.argmax(axis=1)
                    pred_ord_train = np.array(class_order)[train_codes]
                    pred_ord_test = np.array(class_order)[test_codes]
                    train_predictions[('순서형 로지스틱 회귀', strategy)] = pred_ord_train
                    predictions[('순서형 로지스틱 회귀', strategy)] = pred_ord_test
                    fitted_models[('순서형 로지스틱 회귀', strategy)] = ordinal_fit
                    ordinal_notes[strategy] = '수렴 여부: ' + str(bool(getattr(ordinal_fit, 'mle_retvals', {}).get('converged', False)))
                except Exception as e:
                    ordinal_notes[strategy] = f'학습 실패: {e}'
            else:
                ordinal_notes[strategy] = 'statsmodels가 설치되지 않아 생략됨'

        label_map = {label: i for i, label in enumerate(class_order)}
        generalization_rows = []
        for (model_name, strategy), pred_test in predictions.items():
            pred_train = train_predictions[(model_name, strategy)]
            y_train_num = y_train.map(label_map).to_numpy()
            y_test_num = y_test.map(label_map).to_numpy()
            pred_train_num = pd.Series(pred_train).map(label_map).to_numpy()
            pred_test_num = pd.Series(pred_test).map(label_map).to_numpy()

            train_acc = accuracy_score(y_train, pred_train) * 100
            test_acc = accuracy_score(y_test, pred_test) * 100
            train_f1 = f1_score(y_train, pred_train, average='macro', zero_division=0) * 100
            test_f1 = f1_score(y_test, pred_test, average='macro', zero_division=0) * 100
            train_qwk = cohen_kappa_score(y_train_num, pred_train_num, weights='quadratic')
            test_qwk = cohen_kappa_score(y_test_num, pred_test_num, weights='quadratic')
            train_mae = mean_absolute_error(y_train_num, pred_train_num)
            test_mae = mean_absolute_error(y_test_num, pred_test_num)

            metrics_rows.append({
                '모델': model_name,
                '결측치 대체': '평균값' if strategy == 'mean' else '중앙값',
                '정확도(%)': round(test_acc, 2),
                'Macro F1(%)': round(test_f1, 2),
                '평균 등급 오차(단계)': round(test_mae, 4),
                'QWK': round(test_qwk, 4),
            })
            generalization_rows.append({
                '모델': model_name,
                '결측치 대체': '평균값' if strategy == 'mean' else '중앙값',
                '훈련 정확도(%)': round(train_acc, 2),
                '테스트 정확도(%)': round(test_acc, 2),
                '정확도 차이(%p)': round(train_acc - test_acc, 2),
                '훈련 Macro F1(%)': round(train_f1, 2),
                '테스트 Macro F1(%)': round(test_f1, 2),
                'Macro F1 차이(%p)': round(train_f1 - test_f1, 2),
                '훈련 평균 등급 오차': round(train_mae, 4),
                '테스트 평균 등급 오차': round(test_mae, 4),
                '등급 오차 차이': round(test_mae - train_mae, 4),
                '훈련 QWK': round(train_qwk, 4),
                '테스트 QWK': round(test_qwk, 4),
                'QWK 차이': round(train_qwk - test_qwk, 4),
            })
            confusion_data[(model_name, strategy)] = confusion_matrix(y_test, pred_test, labels=class_order)
        generalization_df = pd.DataFrame(generalization_rows)

        metrics_df = pd.DataFrame(metrics_rows).sort_values('정확도(%)', ascending=False)
        st.session_state['aqi_results'] = {
            'metrics': metrics_df,
            'predictions': predictions,
            'train_predictions': train_predictions,
            'generalization': generalization_df,
            'confusions': confusion_data,
            'class_order': class_order,
            'features': features,
            'train_raw': X_train_raw,
            'test_raw': X_test_raw,
            'y_train': y_train,
            'y_test': y_test,
            'transformed': transformed,
            'models': fitted_models,
            'ordinal_notes': ordinal_notes,
            'strategy': strategy,
            'feature_mode': feature_mode,
            'scaler': scaler,
            'imputers': {s: SimpleImputer(strategy=s).fit(X_train_scaled_nan) for s in []},
        }
        # Save exact preprocessing objects for optional export / reproducibility.
        st.session_state['aqi_results']['scaled_train_nan'] = X_train_scaled_nan
        st.session_state['aqi_results']['scaled_test_nan'] = X_test_scaled_nan
        st.session_state['aqi_results']['imputed_train'] = {s: transformed[s][0] for s in transformed}
        st.session_state['aqi_results']['imputed_test'] = {s: transformed[s][1] for s in transformed}
        st.success('모델 학습 및 평가가 완료되었습니다.')

if 'aqi_results' in st.session_state:
    res = st.session_state['aqi_results']
    # Avoid displaying old run results after changing variable mode.
    if res['feature_mode'] != feature_mode:
        st.info('분석 변수를 변경했습니다. 새 설정으로 다시 학습을 실행하세요.')
        st.stop()

    st.header('3. 모델 성능 비교')
    st.dataframe(res['metrics'], use_container_width=True, hide_index=True)
    st.bar_chart(res['metrics'].set_index('모델')['정확도(%)'])
    st.bar_chart(res['metrics'].set_index('모델')['Macro F1(%)'])

    st.subheader('훈련 데이터와 테스트 데이터 성능 비교')
    st.caption('정확도·Macro F1·QWK 차이는 훈련값 - 테스트값, 평균 등급 오차 차이는 테스트값 - 훈련값으로 계산합니다. 차이가 클수록 과대적합 가능성을 추가로 살펴볼 필요가 있습니다.')
    st.dataframe(res['generalization'], use_container_width=True, hide_index=True)
    st.info('훈련 성능이 테스트 성능보다 높다는 사실만으로 과대적합을 확정할 수는 없습니다. 여러 지표의 차이가 크고 일관적인지, 교차 검증에서도 같은 현상이 나타나는지 함께 확인하세요.')

    st.header('4. 혼동 행렬 및 분류 성능 히트맵')
    model_options = list(res['confusions'].keys())
    selected = st.selectbox('확인할 모델과 결측치 대체 방법', model_options,
                            format_func=lambda x: f'{x[0]} / {"평균값" if x[1] == "mean" else "중앙값"}')
    cm = res['confusions'][selected]
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(res['class_order'])))
    ax.set_yticks(range(len(res['class_order'])))
    ax.set_xticklabels(res['class_order'], rotation=35, ha='right')
    ax.set_yticklabels(res['class_order'])
    ax.set_xlabel('예측 등급')
    ax.set_ylabel('실제 등급')
    ax.set_title(f'{selected[0]} 혼동 행렬 ({selected[1]})')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='black')
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.header('5. 랜덤 포레스트 변수 중요도')
    imp_choice = st.selectbox('변수 중요도를 확인할 결측치 대체 방법', ['mean', 'median'],
                              format_func=lambda x: '평균값 대체' if x == 'mean' else '중앙값 대체')
    rf = res['models'].get(('랜덤 포레스트', imp_choice))
    if rf is not None:
        importance = pd.DataFrame({'변수': res['features'], '중요도': rf.feature_importances_}).sort_values('중요도', ascending=False)
        st.dataframe(importance, use_container_width=True, hide_index=True)
        st.bar_chart(importance.set_index('변수'))
        st.caption('변수 중요도는 해당 모델의 예측에 기여한 정도이며, 인과관계나 실제 건강 위험도를 의미하지 않습니다.')

    st.header('6. 전처리 데이터 및 예측 결과 다운로드')
    strategy_download = st.selectbox('다운로드할 결측치 대체 방식', ['mean', 'median'],
                                     format_func=lambda x: '평균값 대체' if x == 'mean' else '중앙값 대체')
    tr, te = res['imputed_train'][strategy_download], res['imputed_test'][strategy_download]
    tr_out = tr.copy(); tr_out[TARGET] = res['y_train']
    te_out = te.copy(); te_out[TARGET] = res['y_test']
    st.download_button('정규화·결측치 대체 훈련 데이터 CSV', tr_out.to_csv(index=False).encode('utf-8-sig'),
                       f'train_{strategy_download}_imputed.csv', 'text/csv')
    st.download_button('정규화·결측치 대체 테스트 데이터 CSV', te_out.to_csv(index=False).encode('utf-8-sig'),
                       f'test_{strategy_download}_imputed.csv', 'text/csv')
    pred_frame = pd.DataFrame({'실제 등급': res['y_test'].to_numpy()})
    for (m, s), p in res['predictions'].items():
        pred_frame[f'{m}_{s}'] = p
    st.download_button('전체 모델 예측 결과 CSV', pred_frame.to_csv(index=False).encode('utf-8-sig'),
                       'all_model_predictions.csv', 'text/csv')
    st.download_button('모델 성능 비교표 CSV', res['metrics'].to_csv(index=False).encode('utf-8-sig'),
                       'model_metrics.csv', 'text/csv')

    if res['ordinal_notes']:
        st.header('7. 순서형 로지스틱 회귀 학습 상태')
        for strategy, note in res['ordinal_notes'].items():
            st.write(('평균값 대체' if strategy == 'mean' else '중앙값 대체') + ': ' + note)

    st.caption('주의: 정규화는 훈련 데이터에만 fit하고 테스트 데이터에는 같은 변환을 적용했습니다. 결측치는 정규화 이후 훈련 데이터의 평균/중앙값으로 대체했습니다.')
