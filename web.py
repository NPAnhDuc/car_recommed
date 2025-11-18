import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
# --- Đổi toàn bộ chữ sang trắng, nút sáng và thêm lớp phủ tối ---
def set_text_white():
    st.markdown("""
        <style>
        /* Đổi màu chữ toàn trang */
        html, body, [class*="css"]  {
            color: white !important;
        }

        /* Tiêu đề, mô tả, label, và các thành phần khác */
        h1, h2, h3, h4, h5, h6, p, label, span, div, input, select {
            color: white !important;
        }

        /* Checkbox và label */
        .stCheckbox label {
            color: white !important;
        }

        /* Nút bấm */
        button, .stButton>button {
            color: white !important;
            background-color: rgba(255,255,255,0.1);
            border: 1px solid white;
        }
        button:hover, .stButton>button:hover {
            background-color: rgba(255,255,255,0.3);
            color: black !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: rgba(0, 0, 0, 0.6);
        }
        section[data-testid="stSidebar"] h1, h2, h3, h4, label, div {
            color: white !important;
        }

        /* Lớp phủ tối nhẹ giúp chữ dễ đọc hơn */
        [data-testid="stAppViewContainer"]::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(0, 0, 0, 0.45);
            z-index: 0;
        }
        [data-testid="stAppViewContainer"] > * {
            position: relative;
            z-index: 1;
        }
        </style>
    """, unsafe_allow_html=True)

# Gọi hàm này ngay sau set_background
set_text_white()

def set_background(image_file):
    with open(image_file, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    page_bg = f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background-image: url("data:image/png;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}
    [data-testid="stHeader"] {{
        background: rgba(0,0,0,0);
    }}
    </style>
    """
    st.markdown(page_bg, unsafe_allow_html=True)

# Gọi hàm này ở đầu chương trình
set_background("picture/anh1.jpg")
st.markdown("### Bộ sưu tập xe nổi bật 🚘")

col1, col2 = st.columns(2)
with col1:
    st.image("picture/anh.jpg", use_column_width=True, caption="Mẫu xe thể thao hiện đại")
with col2:
    st.image("picture/anh2.jpg", use_column_width=True, caption="Mẫu xe mui trần phong cách")
st.markdown(
    "<h1 style='color:white;text-shadow:2px 2px 5px black;'>🚗 Hệ thống Gợi ý Xe Ô tô Đã qua Sử dụng</h1>",
    unsafe_allow_html=True
)
# --- 1. Tải Model và Các Thành phần ---
MODEL_FILE = 'car_recommender_model.pkl'

@st.cache_resource
def load_model_components():
    """Tải tất cả các thành phần đã lưu từ file pickle."""
    try:
        with open(MODEL_FILE, 'rb') as file:
            loaded_components = pickle.load(file)
        return (
            loaded_components['cars_data'], 
            loaded_components['similarity_matrix'], 
            loaded_components['scaler'], 
            loaded_components['encoder']
        )
    except FileNotFoundError:
        st.error(f"Lỗi: Không tìm thấy file model '{MODEL_FILE}'. Vui lòng đảm bảo file đã được lưu.")
        st.stop()
    except Exception as e:
        st.error(f"Lỗi khi tải model: {e}")
        st.stop()

# Tải dữ liệu và model
cars_data, similarity_matrix, scaler, encoder = load_model_components()

# --- 2. Định nghĩa cột ---
NUMERICAL_COLS = ['Age', "KM's driven", 'Price']
CATEGORICAL_COLS = ['Make', 'Model', 'Fuel', 'Transmission', 
                    'Car Documents', 'Assembly']
BINARY_COLS = ['Air Conditioning', 'AM/FM Radio', 'Power Steering', 
               'Front Speakers', 'Power Locks']

# --- HÀM TIỀN XỬ LÝ (ĐÃ SỬA) ---
def preprocess_user_input(user_input_dict, scaler, encoder):
    """Tiền xử lý dữ liệu đầu vào của người dùng để phù hợp với mô hình."""
    user_df = pd.DataFrame([user_input_dict])

    # Đảm bảo đủ cột và đúng thứ tự
    for c in NUMERICAL_COLS + CATEGORICAL_COLS + BINARY_COLS:
        if c not in user_df.columns:
            user_df[c] = np.nan

    # 1. Binary
    binary_data = user_df[BINARY_COLS].astype(int)

    # 2. Numerical
    numerical_data = user_df[NUMERICAL_COLS]
    numerical_scaled = scaler.transform(numerical_data)
    numerical_scaled_df = pd.DataFrame(numerical_scaled, columns=NUMERICAL_COLS)

    # 3. Categorical (OneHotEncoder)
    # Reindex để đảm bảo cùng thứ tự như lúc fit
    if hasattr(encoder, "feature_names_in_"):
        encoder_cols = list(encoder.feature_names_in_)
        missing = set(encoder_cols) - set(user_df.columns)
        if missing:
            for c in missing:
                user_df[c] = np.nan
        cat_df = user_df.reindex(columns=encoder_cols)
    else:
        cat_df = user_df[CATEGORICAL_COLS]

    try:
        categorical_encoded = encoder.transform(cat_df)
    except ValueError as e:
        st.warning(f"Cảnh báo: Một số tên cột không khớp, đang tự động điều chỉnh: {e}")
        cat_df = cat_df.reindex(columns=CATEGORICAL_COLS)
        categorical_encoded = encoder.transform(cat_df)

    # ✅ Dòng quan trọng nhất (đã fix lỗi input_features)
    feature_names = encoder.get_feature_names_out(encoder.feature_names_in_)
    categorical_encoded_df = pd.DataFrame(
        categorical_encoded.toarray(),
        columns=feature_names
    )

    # 4. Gộp tất cả
    processed_df = pd.concat([
        numerical_scaled_df.reset_index(drop=True),
        categorical_encoded_df.reset_index(drop=True),
        binary_data.reset_index(drop=True)
    ], axis=1)

    return processed_df




# --- 3. Hàm lấy gợi ý (giữ nguyên logic gốc) ---
def get_top_similar_cars_user_input(user_input, similarity_matrix, N_recommendations=5):
    processed_user_input = preprocess_user_input(user_input, scaler, encoder)
    target_car_mask = (cars_data['Make'] == user_input['Make']) & \
                      (cars_data['Model'] == user_input['Model'])

    if not target_car_mask.any():
        st.warning("Không tìm thấy xe có Make/Model này trong tập dữ liệu. Vui lòng chọn xe khác.")
        return pd.DataFrame()
    
    target_car_index = cars_data[target_car_mask].index[0]
    similarity_vector = similarity_matrix[target_car_index]
    top_similar_cars_indices = np.argsort(similarity_vector)[::-1]
    top_indices = top_similar_cars_indices[1:N_recommendations + 1] 

    recommendations_df = cars_data.loc[top_indices]
    recommendations_df['Similarity Score'] = similarity_vector[top_indices]
    return recommendations_df


# --- 4. Giao diện Streamlit (giữ nguyên) ---
st.markdown(
    "<h1 style='color:white; text-shadow:2px 2px 5px black;'>🚗 Hệ thống Gợi ý Xe Ô tô Đã qua Sử dụng</h1>",
    unsafe_allow_html=True
)
st.markdown("<p style='color:white;'>Chọn các tiêu chí mong muốn của bạn và nhận gợi ý từ mô hình.</p>", unsafe_allow_html=True)

# Sidebar inputs
with st.sidebar:
    st.header("Lựa chọn Đầu vào")

    make_options = sorted(cars_data['Make'].unique())
    make_dropdown = st.selectbox('Hãng xe (Make):', options=make_options)
    model_options = sorted(cars_data[cars_data['Make'] == make_dropdown]['Model'].unique())
    model_dropdown = st.selectbox('Model:', options=model_options)
    fuel_dropdown = st.selectbox('Nhiên liệu (Fuel):', options=sorted(cars_data['Fuel'].unique()))
    transmission_dropdown = st.selectbox('Hộp số (Transmission):', options=sorted(cars_data['Transmission'].unique()))
    st.markdown("---")
    price_slider = st.slider('Giá (Price):', int(cars_data['Price'].min()), int(cars_data['Price'].max()), int(cars_data['Price'].min()), step=10000)
    kms_driven_slider = st.slider("Số KM đã đi (KM's driven):", int(cars_data["KM's driven"].min()), int(cars_data["KM's driven"].max()), int(cars_data["KM's driven"].min()), step=1000)
    year_dropdown = st.selectbox('Tuổi xe (Age):', options=sorted(cars_data['Age'].unique()))
    car_documents_dropdown = st.selectbox('Giấy tờ xe (Car Documents):', options=['Original', 'Duplicate'])
    assembly_dropdown = st.selectbox('Lắp ráp (Assembly):', options=['Imported', 'Local'])
    recommendations_number_input = st.number_input('Số lượng gợi ý (N):', min_value=1, max_value=20, value=5, step=1)

# Features section
st.header("Chọn các Tính năng Bổ sung:")
col1, col2, col3 = st.columns(3)
col1, col2, col3 = st.columns(3)
with col1:
    air_conditioning_checkbox = st.checkbox('Điều hòa (Air Conditioning)', value=False)
    am_fm_radio_checkbox = st.checkbox('Radio AM/FM (AM/FM Radio)', value=False)
with col2:
    power_steering_checkbox = st.checkbox('Trợ lực lái (Power Steering)', value=False)
    front_speakers_checkbox = st.checkbox('Loa trước (Front Speakers)', value=False)
with col3:
    power_locks_checkbox = st.checkbox('Khóa điện (Power Locks)', value=False)

# Button
if st.button('✨ Nhận Gợi ý (Get Recommendations)'):
    user_input = {
        'Make': make_dropdown,
        'Model': model_dropdown,
        'Age': year_dropdown,
        "KM's driven": kms_driven_slider,
        'Price': price_slider,
        'Fuel': fuel_dropdown,
        'Transmission': transmission_dropdown,
        'Car Documents': car_documents_dropdown,
        'Assembly': assembly_dropdown,
        'Air Conditioning': air_conditioning_checkbox,
        'AM/FM Radio': am_fm_radio_checkbox,
        'Power Steering': power_steering_checkbox,
        'Front Speakers': front_speakers_checkbox,
        'Power Locks': power_locks_checkbox
    }

    st.subheader(f"Top {recommendations_number_input} Gợi ý Dựa trên Lựa chọn của Bạn:")

    recommendations = get_top_similar_cars_user_input(user_input, similarity_matrix, N_recommendations=recommendations_number_input)
    if not recommendations.empty:
        display_cols = ['Make', 'Model', 'Age', "KM's driven", 'Price', 'Fuel', 'Transmission', 'Similarity Score']
        st.dataframe(recommendations[display_cols].sort_values(by='Similarity Score', ascending=False))
        st.success("Gợi ý thành công!")
    else:
        st.info("Không có gợi ý nào được tìm thấy dựa trên tiêu chí của bạn.")
    
