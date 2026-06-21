"""
streamlit run deepfm_app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import seaborn as sns

# --- 导入序列化注册工具 ---
from tensorflow.keras.utils import register_keras_serializable, get_custom_objects
from tensorflow.keras.layers import Layer

# --- 页面配置 ---
st.set_page_config(page_title="DeepFM 视频推荐系统", layout="wide", initial_sidebar_state="expanded")
st.title("🎬 基于 DeepFM 的视频推荐系统")

# 自定义CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1e3a8a; text-align: center; margin-bottom: 2rem; }
    .sub-header { font-size: 1.5rem; color: #374151; margin-top: 1.5rem; margin-bottom: 1rem; }
    .metric-card { background-color: #f8fafc; border-radius: 0.5rem; padding: 1rem; margin: 0.5rem; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    .metric-value { font-size: 1.8rem; font-weight: bold; color: #2563eb; }
    .metric-label { font-size: 0.9rem; color: #64748b; }
    .stButton>button { width: 100%; height: 3rem; font-size: 1rem; }
</style>
""", unsafe_allow_html=True)

# --- 固定数据路径 ---
DATA_PATH = r"D:\计算智能\youtube_data.csv"
FEATURES_PKL = "feature_eng_objects.pkl"

# ===================== 自定义层与函数（用于加载实验组1模型） =====================

@register_keras_serializable(package="Custom")
class SqueezeLayer(Layer):
    def __init__(self, axis=1, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
    def call(self, inputs):
        return tf.squeeze(inputs, axis=self.axis)
    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis})
        return config

@register_keras_serializable(package="Custom")
class ReduceSumLayer(Layer):
    def __init__(self, axis=1, keepdims=True, **kwargs):
        super().__init__(**kwargs)
        self.axis = axis
        self.keepdims = keepdims
    def call(self, inputs):
        return tf.reduce_sum(inputs, axis=self.axis, keepdims=self.keepdims)
    def get_config(self):
        config = super().get_config()
        config.update({"axis": self.axis, "keepdims": self.keepdims})
        return config

@register_keras_serializable(package="Custom")
class FMInteractionLayer(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    def call(self, inputs):
        stacked = tf.stack(inputs, axis=1)
        sum_embed = tf.reduce_sum(stacked, axis=1)
        square_sum = tf.square(sum_embed)
        sum_square = tf.reduce_sum(tf.square(stacked), axis=1)
        return 0.5 * tf.reduce_sum(square_sum - sum_square, axis=1, keepdims=True)
    def get_config(self):
        return super().get_config()

@register_keras_serializable(package="Custom", name="fm_interaction")
def fm_interaction(x):
    sum_embed = tf.reduce_sum(x, axis=1)
    sq_sum = tf.square(sum_embed)
    sum_sq = tf.reduce_sum(tf.square(x), axis=1)
    return 0.5 * tf.reduce_sum(sq_sum - sum_sq, axis=1, keepdims=True)

@register_keras_serializable(package="Custom", name="gaussian_noise_function")
def gaussian_noise_function(x, stddev=0.01):
    return x + tf.random.normal(tf.shape(x), mean=0.0, stddev=stddev)

# ===================== 特征工程缓存 =====================
@st.cache_resource
def load_or_train_feature_eng(data_path):
    if os.path.exists(FEATURES_PKL):
        with open(FEATURES_PKL, 'rb') as f:
            objs = pickle.load(f)
        if len(objs['cat_features']) != 3:
            st.warning("检测到旧版本特征工程对象，正在重新生成...")
            os.remove(FEATURES_PKL)
            return load_or_train_feature_eng(data_path)
        return objs

    data = pd.read_csv(data_path, encoding='utf-8')
    data['published_date'] = pd.to_datetime(data['published_date'], errors='coerce')
    if data['published_date'].dt.tz is not None:
        current_time = pd.Timestamp.now(tz='UTC')
        data['published_date'] = data['published_date'].dt.tz_convert('UTC')
    else:
        current_time = pd.Timestamp.now()
        data['published_date'] = data['published_date'].dt.tz_localize(None)
    data['days_since_publish'] = (current_time - data['published_date']).dt.total_seconds() / (24*3600)
    data['days_since_publish'] = data['days_since_publish'].fillna(0).clip(lower=0)
    data['view_count'] = pd.to_numeric(data['view_count'], errors='coerce').fillna(0)
    data['like_count'] = pd.to_numeric(data['like_count'], errors='coerce').fillna(0)
    data['like_rate'] = data['like_count'] / (data['view_count'] + 1)
    median_views = data['view_count'].median()
    data['watched'] = ((data['like_rate'] > 0.03) & (data['view_count'] > median_views)).astype(int)

    if 'channel_id' not in data.columns:
        if 'channel_title' in data.columns:
            data['channel_id'] = data['channel_title'].astype('category').cat.codes
        else:
            data['channel_id'] = data['video_id']

    data['combined_text'] = data['title'].fillna('') + " " + data['tags'].fillna('')
    stat_features = ['view_count', 'like_count', 'days_since_publish']
    cat_features = ['video_id', 'channel_id', 'category_id']

    for col in cat_features:
        data[col] = data[col].astype(str)

    idx_train, _ = train_test_split(np.arange(len(data)), test_size=0.3, random_state=42)
    train_data = data.iloc[idx_train]

    scaler = StandardScaler()
    scaler.fit(train_data[stat_features])

    cat_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    cat_encoder.fit(train_data[cat_features])

    vectorizer = TfidfVectorizer(max_features=50, stop_words='english', max_df=0.9, min_df=2)
    vectorizer.fit(train_data['combined_text'].fillna("").astype(str))

    objs = {
        'scaler': scaler,
        'cat_encoder': cat_encoder,
        'vectorizer': vectorizer,
        'cat_features': cat_features,
        'stat_features': stat_features,
        'full_data': data
    }
    with open(FEATURES_PKL, 'wb') as f:
        pickle.dump(objs, f)
    return objs

# ===================== 模型构建与训练函数 =====================
def build_deepfm_model(cat_dims, num_numerical, embedding_dim=8, dnn_units=[32,16], dropout_rate=0.3, l2_reg=0.001):
    inputs = []
    cat_embeds_for_fm = []
    cat_embeds_flat = []
    categorical_features = list(cat_dims.keys())
    for name in categorical_features:
        dim = cat_dims[name]
        inp = tf.keras.layers.Input(shape=(1,), name=f'inp_{name}', dtype='int32')
        inputs.append(inp)
        emb = tf.keras.layers.Embedding(input_dim=dim, output_dim=embedding_dim,
                                        embeddings_regularizer=tf.keras.regularizers.l2(l2_reg))(inp)
        cat_embeds_for_fm.append(emb)
        cat_embeds_flat.append(tf.keras.layers.Flatten()(emb))

    num_inp = tf.keras.layers.Input(shape=(num_numerical,), name='inp_numerical')
    inputs.append(num_inp)
    dnn_input = tf.keras.layers.Concatenate()(cat_embeds_flat + [num_inp])

    linear_logit = tf.keras.layers.Dense(1, use_bias=False,
                                         kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(dnn_input)

    if len(cat_embeds_for_fm) > 0:
        concat_for_fm = tf.keras.layers.Concatenate(axis=1)(cat_embeds_for_fm)
        fm_logit = tf.keras.layers.Lambda(fm_interaction)(concat_for_fm)
    else:
        fm_logit = tf.keras.layers.Lambda(lambda x: tf.zeros_like(x))(linear_logit)

    dnn_hidden = dnn_input
    for units in dnn_units:
        dnn_hidden = tf.keras.layers.Dense(units, activation='relu',
                                           kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(dnn_hidden)
        dnn_hidden = tf.keras.layers.Dropout(dropout_rate)(dnn_hidden)
    dnn_logit = tf.keras.layers.Dense(1, activation=None,
                                      kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(dnn_hidden)

    final_logit = tf.keras.layers.Add()([linear_logit, fm_logit, dnn_logit])
    output = tf.keras.layers.Activation('sigmoid')(final_logit)
    model = tf.keras.Model(inputs=inputs, outputs=output)
    return model

def prepare_data_for_training(objs, test_size=0.2, val_size=0.1):
    data = objs['full_data']
    scaler = objs['scaler']
    cat_encoder = objs['cat_encoder']
    vectorizer = objs['vectorizer']
    cat_features = objs['cat_features']
    stat_features = objs['stat_features']

    num_data = scaler.transform(data[stat_features])
    cat_data = cat_encoder.transform(data[cat_features])
    cat_data[cat_data == -1] = 0
    tfidf_data = vectorizer.transform(data['combined_text'].fillna("").astype(str)).toarray()
    num_all = np.hstack([num_data, tfidf_data])
    y = data['watched'].values

    idx = np.arange(len(data))
    idx_train, idx_temp = train_test_split(idx, test_size=test_size+val_size, random_state=42)
    idx_val, idx_test = train_test_split(idx_temp, test_size=test_size/(test_size+val_size), random_state=42)

    cat_train, cat_val, cat_test = cat_data[idx_train], cat_data[idx_val], cat_data[idx_test]
    num_train, num_val, num_test = num_all[idx_train], num_all[idx_val], num_all[idx_test]
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]

    def to_inputs(cat, num):
        return [cat[:, i] for i in range(cat.shape[1])] + [num.astype(np.float32)]

    train_inputs = to_inputs(cat_train, num_train)
    val_inputs = to_inputs(cat_val, num_val)
    test_inputs = to_inputs(cat_test, num_test)

    cat_dims = {col: len(np.unique(cat_data[:, i])) for i, col in enumerate(cat_features)}
    num_feat_count = num_all.shape[1]
    return train_inputs, y_train, val_inputs, y_val, test_inputs, y_test, cat_dims, num_feat_count

def train_model(cat_dims, num_feat_count, embedding_dim, dnn_units, dropout_rate, l2_reg, learning_rate,
                train_inputs, y_train, val_inputs, y_val, epochs=20, batch_size=512):
    model = build_deepfm_model(cat_dims, num_feat_count, embedding_dim, dnn_units, dropout_rate, l2_reg)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy', metrics=[tf.keras.metrics.AUC()])
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=3, mode='max', restore_best_weights=True)
    history = model.fit(train_inputs, y_train,
                        validation_data=(val_inputs, y_val),
                        epochs=epochs,
                        batch_size=batch_size,
                        callbacks=[early_stop],
                        verbose=0)
    val_pred = model.predict(val_inputs).flatten()
    val_auc = roc_auc_score(y_val, val_pred)
    return model, history, val_auc

# ===================== 模型加载（兼容两种模型） =====================
def load_model_safely(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    file_size = os.path.getsize(model_path)
    if file_size < 1024:
        raise ValueError(f"模型文件可能已损坏，大小: {file_size} 字节")

    custom_objects = {
        'fm_interaction': fm_interaction,
        'gaussian_noise_function': gaussian_noise_function,
        'Custom>gaussian_noise_function': gaussian_noise_function,
        'SqueezeLayer': SqueezeLayer,
        'ReduceSumLayer': ReduceSumLayer,
        'FMInteractionLayer': FMInteractionLayer,
        'Custom>SqueezeLayer': SqueezeLayer,
        'Custom>ReduceSumLayer': ReduceSumLayer,
        'Custom>FMInteractionLayer': FMInteractionLayer,
    }

    # 策略1：标准加载
    try:
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=True)
        st.success("✅ 模型加载成功（标准模式）")
        return model
    except Exception as e1:
        st.warning(f"标准加载失败: {str(e1)[:200]}...")
        try:
            model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=True, safe_mode=False)
            st.success("✅ 模型加载成功（非安全模式）")
            return model
        except Exception as e2:
            st.warning(f"非安全模式加载失败: {str(e2)[:200]}...")
            try:
                model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=False, safe_mode=False)
                model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
                st.success("✅ 模型加载成功（手动编译模式）")
                return model
            except Exception as e3:
                st.error(f"所有加载策略均失败。最后错误: {str(e3)}")
                return None

# --- 辅助函数：模型是否兼容当前特征工程（3个类别特征） ---
def is_model_compatible(model):
    """判断模型是否只包含 video_id, channel_id, category_id 三个类别特征"""
    expected_cat = set(objs['cat_features'])  # ['video_id', 'channel_id', 'category_id']
    model_cat = set()
    for inp in model.inputs:
        if inp.name.startswith('inp_') and inp.name != 'inp_numerical' and inp.name != 'numerical_input':
            cat_name = inp.name[4:]  # 去掉 'inp_'
            model_cat.add(cat_name)
    return model_cat == expected_cat

# ===================== 界面 =====================
tabs = st.tabs(["📊 数据概览", "⚙️ 模型管理", "🔧 超参数调整", "🔍 模型验证", "🎯 单样本预测"])

with st.spinner("正在加载特征工程对象..."):
    objs = load_or_train_feature_eng(DATA_PATH)

# ---- Tab 1: 数据概览 ----
with tabs[0]:
    st.markdown('<div class="sub-header">📊 数据概览</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("数据基本信息")
        data_info = pd.DataFrame({
            '特征类型': ['数值特征', '类别特征', '文本特征'],
            '数量': [len(objs['stat_features']), len(objs['cat_features']), 1]
        })
        st.table(data_info)
        st.subheader("类别特征统计")
        for feature in objs['cat_features']:
            unique_count = objs['full_data'][feature].nunique()
            st.write(f"**{feature}**: {unique_count} 个唯一值")
    with col2:
        st.subheader("目标变量分布")
        watched_counts = objs['full_data']['watched'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.pie(watched_counts.values, labels=['未观看', '已观看'], autopct='%1.1f%%', startangle=90)
        ax.set_title('目标变量分布')
        st.pyplot(fig)
        st.subheader("数值特征分布")
        stat_data = objs['full_data'][objs['stat_features']]
        fig, ax = plt.subplots(figsize=(10, 6))
        stat_data.hist(bins=20, ax=ax)
        plt.tight_layout()
        st.pyplot(fig)

# ---- Tab 2: 模型管理 ----
with tabs[1]:
    st.markdown('<div class="sub-header">⚙️ 模型管理</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("模型加载")
        default_paths = [
            r"D:\计算智能\robust_deepfm_youtube_recommender.keras",
            r"D:\计算智能\best_pso_deepfm_model.keras",
            "retrained_model.keras"
        ]
        selected_path = st.selectbox(
            "选择模型文件路径", 
            options=default_paths,
            index=0,
            format_func=lambda x: x.split('\\')[-1] if '\\' in x else x.split('/')[-1]
        )
        custom_path = st.text_input("或输入自定义模型路径", value=selected_path)
        
        if st.button("📥 加载模型"):
            if os.path.exists(custom_path):
                with st.spinner(f"正在加载模型 {custom_path}..."):
                    model = load_model_safely(custom_path)
                    if model is not None:
                        st.session_state['loaded_model'] = model
                        st.success(f"✅ 已成功加载模型: {custom_path}")
                        with st.expander("模型架构详情"):
                            model.summary(print_fn=lambda x: st.text(x))
                    else:
                        st.error("❌ 模型加载失败，请尝试使用 retrained_model.keras 或重新训练模型。")
            else:
                st.error(f"❌ 未找到模型文件: {custom_path}")
                
        if st.button("🔍 验证模型文件"):
            if os.path.exists(custom_path):
                file_size = os.path.getsize(custom_path)
                st.info(f"✅ 文件存在，大小: {file_size / (1024*1024):.2f} MB")
                try:
                    import h5py
                    with h5py.File(custom_path, 'r') as f:
                        if 'model_config' in f.attrs:
                            st.success("✅ 文件格式正确")
                except Exception as e:
                    st.warning(f"⚠️ 无法验证: {e}")
            else:
                st.error(f"❌ 文件不存在: {custom_path}")
    
    with col2:
        st.subheader("模型状态")
        if 'loaded_model' in st.session_state:
            st.success("✅ 模型已加载")
            model = st.session_state['loaded_model']
            st.write("**模型输入:**")
            for inp in model.inputs:
                st.write(f"- {inp.name} : {inp.shape}")
            st.write("**兼容性:**")
            if is_model_compatible(model):
                st.success("✅ 与当前特征工程兼容，可进行验证和预测")
            else:
                st.warning("⚠️ 该模型使用了不同特征集（如 user_id、时间特征），当前特征工程无法提供。建议使用 retrained_model.keras 进行验证和预测。")
        else:
            st.warning("❌ 未加载模型")

# ---- Tab 3: 超参数调整 ----
with tabs[2]:
    st.markdown('<div class="sub-header">🔧 超参数调整</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("模型架构参数")
        embedding_dim = st.slider("Embedding维度", 4, 32, 10)
        dnn_units_0 = st.slider("DNN第一层单元数", 8, 128, 36)
        dnn_units_1 = st.slider("DNN第二层单元数", 4, 64, 14)
        dropout_rate = st.slider("Dropout比率", 0.1, 0.6, 0.2)
    with col2:
        st.subheader("训练参数")
        l2_reg = st.number_input("L2正则化系数", min_value=1e-5, max_value=0.1, value=0.001, format="%.5f")
        learning_rate = st.number_input("学习率", min_value=1e-4, max_value=0.1, value=0.001, format="%.4f")
        epochs = st.number_input("训练轮数", min_value=5, max_value=50, value=20)
        batch_size = st.selectbox("批次大小", [128, 256, 512], index=1)
    
    if st.button("🚀 开始重新训练"):
        with st.spinner("正在准备数据..."):
            train_inputs, y_train, val_inputs, y_val, test_inputs, y_test, cat_dims, num_feat_count = prepare_data_for_training(objs)
        with st.spinner("训练中..."):
            new_model, history, val_auc = train_model(
                cat_dims, num_feat_count, embedding_dim, [dnn_units_0, dnn_units_1],
                dropout_rate, l2_reg, learning_rate,
                train_inputs, y_train, val_inputs, y_val, int(epochs), int(batch_size)
            )
        test_pred = new_model.predict(test_inputs).flatten()
        test_auc = roc_auc_score(y_test, test_pred)
        
        st.session_state['trained_model'] = new_model
        st.session_state['history'] = history
        st.session_state['val_auc'] = val_auc
        st.session_state['test_auc'] = test_auc
        
        test_pred_binary = (test_pred > 0.5).astype(int)
        test_accuracy = accuracy_score(y_test, test_pred_binary)
        st.success(f"✅ 训练完成！")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("验证集AUC", f"{val_auc:.4f}")
        with col2:
            st.metric("测试集AUC", f"{test_auc:.4f}")
        with col3:
            st.metric("测试集准确率", f"{test_accuracy:.4f}")
        
        new_model.save("retrained_model.keras")
        st.info("🆕 新模型已保存为 retrained_model.keras")

# ---- Tab 4: 模型验证 ----
with tabs[3]:
    st.markdown('<div class="sub-header">🔍 模型验证</div>', unsafe_allow_html=True)
    if 'trained_model' in st.session_state or 'loaded_model' in st.session_state:
        active_model = st.session_state.get('trained_model') or st.session_state.get('loaded_model')
        
        if not is_model_compatible(active_model):
            st.error("❌ 当前加载的模型与现有特征工程不兼容（实验组1模型），无法进行验证。请加载 retrained_model.keras 或使用本界面重新训练。")
        else:
            if st.button("📊 开始模型验证"):
                with st.spinner("正在准备验证数据..."):
                    train_inputs, y_train, val_inputs, y_val, test_inputs, y_test, cat_dims, num_feat_count = prepare_data_for_training(objs)
                with st.spinner("正在进行模型验证..."):
                    train_pred = active_model.predict(train_inputs, verbose=0).flatten()
                    val_pred = active_model.predict(val_inputs, verbose=0).flatten()
                    test_pred = active_model.predict(test_inputs, verbose=0).flatten()
                    
                    train_auc = roc_auc_score(y_train, train_pred)
                    val_auc = roc_auc_score(y_val, val_pred)
                    test_auc = roc_auc_score(y_test, test_pred)
                    test_pred_binary = (test_pred > 0.5).astype(int)
                    test_acc = accuracy_score(y_test, test_pred_binary)
                    test_f1 = f1_score(y_test, test_pred_binary, zero_division=0)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("训练集AUC", f"{train_auc:.4f}")
                    with col2:
                        st.metric("验证集AUC", f"{val_auc:.4f}")
                    with col3:
                        st.metric("测试集AUC", f"{test_auc:.4f}")
                    st.info(f"过拟合程度: {train_auc - val_auc:.4f}")
                    
                    from sklearn.metrics import confusion_matrix, roc_curve
                    cm = confusion_matrix(y_test, test_pred_binary)
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                    ax.set_title('混淆矩阵')
                    st.pyplot(fig)
                    
                    fpr, tpr, _ = roc_curve(y_test, test_pred)
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(fpr, tpr, label=f'ROC (AUC={test_auc:.4f})')
                    ax.plot([0,1], [0,1], 'k--')
                    ax.legend(); ax.grid(True)
                    st.pyplot(fig)
    else:
        st.warning("⚠️ 请先加载或训练一个模型")

# ---- Tab 5: 单样本预测 ----
with tabs[4]:
    st.markdown('<div class="sub-header">🎯 单样本预测</div>', unsafe_allow_html=True)
    data_full = objs['full_data']
    video_ids = sorted(data_full['video_id'].unique().astype(str)[:100])
    channel_ids = sorted(data_full['channel_id'].unique().astype(str)[:100])
    category_ids = sorted(data_full['category_id'].unique().astype(str)[:100])

    col1, col2 = st.columns(2)
    with col1:
        video_id = st.selectbox("视频ID (video_id)", video_ids)
        channel_id = st.selectbox("频道ID (channel_id)", channel_ids)
        category_id = st.selectbox("类别ID (category_id)", category_ids)
    with col2:
        view_count = st.number_input("观看次数 (view_count)", min_value=0, value=1000)
        like_count = st.number_input("点赞数 (like_count)", min_value=0, value=100)
        days_since_publish = st.number_input("发布天数 (days_since_publish)", min_value=0, value=30)
    
    st.warning("⚠️ 文本特征使用零填充。")
    
    if st.button("📊 预测观看概率"):
        active_model = st.session_state.get('trained_model') or st.session_state.get('loaded_model')
        if active_model is None:
            st.error("❌ 请先加载或训练一个模型")
        elif not is_model_compatible(active_model):
            st.error("❌ 当前模型与特征工程不兼容（实验组1模型），无法预测。请加载 retrained_model.keras 或重新训练。")
        else:
            with st.spinner("正在进行预测..."):
                scaler = objs['scaler']
                cat_encoder = objs['cat_encoder']
                known_categories = cat_encoder.categories_

                raw_cat_values = [video_id, channel_id, category_id]
                processed_cat_values = []
                for i, val in enumerate(raw_cat_values):
                    known_vals = known_categories[i]
                    if val in known_vals:
                        processed_cat_values.append(val)
                    else:
                        st.warning(f"特征 '{objs['cat_features'][i]}' 的值 {val} 不在训练集中，替换为 {known_vals[0]}")
                        processed_cat_values.append(known_vals[0])

                raw_num = np.array([[view_count, like_count, days_since_publish]])
                num_scaled = scaler.transform(raw_num)
                tfidf_dim = objs['vectorizer'].max_features
                tfidf_vec = np.zeros((1, tfidf_dim))
                num_full = np.hstack([num_scaled, tfidf_vec])

                cat_raw = np.array([processed_cat_values])
                cat_encoded = cat_encoder.transform(cat_raw)
                cat_encoded[cat_encoded == -1] = 0

                input_dict = {}
                for i, col in enumerate(objs['cat_features']):
                    input_dict[f'inp_{col}'] = cat_encoded[:, i]

                # 智能适配数值输入名称
                if any('numerical_input' in inp.name for inp in active_model.inputs):
                    input_dict['numerical_input'] = num_full.astype(np.float32)
                else:
                    input_dict['inp_numerical'] = num_full.astype(np.float32)

                prob = active_model.predict(input_dict, verbose=0)[0][0]
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("预测观看概率", f"{prob:.4f}")
                with col2:
                    if prob > 0.7: recommendation, color = "🟢 强烈推荐", "#10B981"
                    elif prob > 0.5: recommendation, color = "🟡 推荐", "#F59E0B"
                    elif prob > 0.3: recommendation, color = "🟠 不太推荐", "#F97316"
                    else: recommendation, color = "🔴 不推荐", "#EF4444"
                    st.markdown(f'<span style="color:{color}; font-size:1.5rem;">{recommendation}</span>', unsafe_allow_html=True)
                
                fig, ax = plt.subplots(figsize=(10, 2))
                ax.barh(0, prob, color='#3B82F6', alpha=0.7, height=0.5)
                ax.set_xlim(0, 1)
                ax.set_yticks([0])
                ax.set_yticklabels(['观看概率'])
                ax.set_xlabel('概率值')
                ax.grid(axis='x', alpha=0.3)
                st.pyplot(fig)
                st.success(f"✅ 预测完成！该视频的观看概率为 {prob:.4f}")

# ---- 底部 ----
st.markdown("---")
st.markdown("<p style='text-align: center; color: #64748b;'>🎬 DeepFM视频推荐系统 | 计算智能项目</p>", unsafe_allow_html=True)

with st.expander("🔧 调试信息"):
    st.write(f"- Python 版本: {st.__version__}")
    st.write(f"- TensorFlow 版本: {tf.__version__}")
    st.write(f"- 当前工作目录: {os.getcwd()}")
    model_files = [f for f in os.listdir('.') if f.endswith('.keras') or f.endswith('.h5')]
    st.write("当前目录下的模型文件:")
    for f in model_files:
        size = os.path.getsize(f)
        st.write(f"- {f} ({size / (1024*1024):.2f} MB)")