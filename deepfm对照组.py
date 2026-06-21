"""
DeepFM Baseline Model for YouTube Video Recommendation
对比实验：仅使用标准DeepFM + Adam优化器
数据源: D:\计算智能\youtube_data.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

# 设置随机种子
np.random.seed(42)
tf.random.set_seed(42)

print(f"TensorFlow 版本: {tf.__version__}")

# ----------------------------- 1. 数据加载与预处理 -----------------------------
def load_real_youtube_data(file_path):
    """加载YouTube CSV数据集并进行清洗（与主程序完全一致）"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")

    print(f"正在加载数据: {file_path} ...")
    df = None
    encodings = ['utf-8', 'latin-1', 'gbk']
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"成功使用 {enc} 编码读取文件。")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError("无法读取文件，请检查文件编码或格式。")

    print(f"原始数据形状: {df.shape}")
    print(f"原始列名: {list(df.columns)}")

    # 列名标准化
    col_map = {}
    if 'video_id' in df.columns: col_map['video_id'] = 'video_id'
    if 'title' in df.columns: col_map['title'] = 'title'
    if 'description' in df.columns: col_map['description'] = 'description'
    if 'tags' in df.columns: col_map['tags'] = 'tags'
    if 'category_id' in df.columns: col_map['category_id'] = 'category_id'
    if 'views' in df.columns: col_map['views'] = 'view_count'
    elif 'view_count' in df.columns: col_map['view_count'] = 'view_count'
    if 'likes' in df.columns: col_map['likes'] = 'like_count'
    elif 'like_count' in df.columns: col_map['like_count'] = 'like_count'
    if 'published_at' in df.columns: col_map['published_at'] = 'published_date'
    elif 'publish_time' in df.columns: col_map['publish_time'] = 'published_date'
    elif 'published_date' in df.columns: col_map['published_date'] = 'published_date'
    df = df.rename(columns=col_map)

    # 必要列检查
    required_cols = ['video_id', 'title', 'category_id', 'view_count', 'like_count']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"数据集中缺少关键列: {missing}。")

    # 填充可选列
    if 'description' not in df.columns:
        df['description'] = ""
    if 'tags' not in df.columns:
        df['tags'] = ""
    if 'published_date' not in df.columns:
        df['published_date'] = datetime.now()

    # 清洗
    df['tags'] = df['tags'].apply(lambda x: x.replace('|', ',') if isinstance(x, str) else "")
    df['published_date'] = pd.to_datetime(df['published_date'], errors='coerce')
    if df['published_date'].dt.tz is not None:
        from datetime import timezone
        current_time = pd.Timestamp.now(timezone.utc)
        date_series = df['published_date'].dt.tz_convert('UTC')
    else:
        current_time = pd.Timestamp.now()
        date_series = df['published_date'].dt.tz_localize(None)
    time_diff_seconds = (current_time - date_series).dt.total_seconds()
    df['days_since_publish'] = time_diff_seconds / (24 * 3600)
    df['days_since_publish'] = df['days_since_publish'].fillna(0).clip(lower=0)

    df['view_count'] = pd.to_numeric(df['view_count'], errors='coerce').fillna(0)
    df['like_count'] = pd.to_numeric(df['like_count'], errors='coerce').fillna(0)

    # 构造虚拟user_id和channel_id
    df['user_id'] = range(1, len(df) + 1)
    if 'channel_id' not in df.columns:
        if 'channel_title' in df.columns:
            le_ch = LabelEncoder()
            df['channel_id'] = le_ch.fit_transform(df['channel_title'].astype(str))
        else:
            df['channel_id'] = df['video_id']

    # 构造标签
    df['like_rate'] = df['like_count'] / (df['view_count'] + 1)
    median_views = df['view_count'].median()
    df['watched'] = ((df['like_rate'] > 0.03) & (df['view_count'] > median_views)).astype(int)
    print(f"正样本 ('watched'=1) 比例: {df['watched'].mean():.2%}")

    if len(df) > 50000:
        print("数据量较大，随机采样 50,000 条...")
        df = df.sample(n=50000, random_state=42).reset_index(drop=True)
    return df

# ================= 主程序 =================
FILE_PATH = r"D:\计算智能\youtube_data.csv"
try:
    data = load_real_youtube_data(FILE_PATH)
except Exception as e:
    print(f"错误: {e}")
    import sys
    sys.exit(1)

# ----------------------------- 2. 特征工程（与主程序完全一致） -----------------------------
print("正在进行特征工程...")
data['publish_year'] = data['published_date'].dt.year
data['publish_month'] = data['published_date'].dt.month

text_cols = ['title', 'tags']
if 'description' in data.columns and data['description'].str.len().sum() > 0:
    text_cols.append('description')
data['combined_text'] = data[text_cols].apply(lambda x: ' '.join(x.dropna().astype(str)), axis=1)

stat_features = ['view_count', 'like_count', 'days_since_publish']
categorical_features = ['user_id', 'video_id', 'channel_id', 'category_id']

# 划分索引
idx = np.arange(len(data))
idx_train, idx_temp = train_test_split(idx, test_size=0.3, random_state=42)
idx_val, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=42)

train_data = data.iloc[idx_train]
val_data = data.iloc[idx_val]
test_data = data.iloc[idx_test]

# 数值特征标准化
scaler_stats = StandardScaler()
train_num = train_data[stat_features].copy()
val_num = val_data[stat_features].copy()
test_num = test_data[stat_features].copy()
train_num_scaled = scaler_stats.fit_transform(train_num)
val_num_scaled = scaler_stats.transform(val_num)
test_num_scaled = scaler_stats.transform(test_num)
train_num_scaled = pd.DataFrame(train_num_scaled, columns=stat_features, index=train_data.index)
val_num_scaled = pd.DataFrame(val_num_scaled, columns=stat_features, index=val_data.index)
test_num_scaled = pd.DataFrame(test_num_scaled, columns=stat_features, index=test_data.index)

# TF-IDF 特征
valid_mask_train = train_data['combined_text'].str.strip().str.len() > 0
if valid_mask_train.sum() > 0:
    vectorizer = TfidfVectorizer(max_features=200, stop_words='english', lowercase=True,
                                 max_df=0.9, min_df=2)
    tfidf_train = vectorizer.fit_transform(train_data.loc[valid_mask_train, 'combined_text'].fillna("").astype(str))
    tfidf_train_df = pd.DataFrame(tfidf_train.toarray(),
                                  columns=[f'tfidf_{i}' for i in range(tfidf_train.shape[1])],
                                  index=train_data.index[valid_mask_train])
    train_tfidf = pd.DataFrame(0, index=train_data.index, columns=tfidf_train_df.columns)
    train_tfidf.loc[tfidf_train_df.index] = tfidf_train_df
    train_num_scaled = pd.concat([train_num_scaled, train_tfidf], axis=1)

    val_text = val_data['combined_text'].fillna("").astype(str)
    tfidf_val = vectorizer.transform(val_text)
    tfidf_val_df = pd.DataFrame(tfidf_val.toarray(), columns=tfidf_train_df.columns, index=val_data.index)
    val_num_scaled = pd.concat([val_num_scaled, tfidf_val_df], axis=1)

    test_text = test_data['combined_text'].fillna("").astype(str)
    tfidf_test = vectorizer.transform(test_text)
    tfidf_test_df = pd.DataFrame(tfidf_test.toarray(), columns=tfidf_train_df.columns, index=test_data.index)
    test_num_scaled = pd.concat([test_num_scaled, tfidf_test_df], axis=1)
    print(f"TF-IDF 特征提取成功，新增特征数量: {len(tfidf_train_df.columns)}")
else:
    print("警告: 没有有效文本内容，跳过 TF-IDF。")

# 类别特征编码
cat_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
train_cat = train_data[categorical_features]
val_cat = val_data[categorical_features]
test_cat = test_data[categorical_features]
train_cat_encoded = cat_encoder.fit_transform(train_cat).astype(np.int32)
val_cat_encoded = cat_encoder.transform(val_cat).astype(np.int32)
test_cat_encoded = cat_encoder.transform(test_cat).astype(np.int32)
train_cat_encoded[train_cat_encoded == -1] = 0
val_cat_encoded[val_cat_encoded == -1] = 0
test_cat_encoded[test_cat_encoded == -1] = 0

train_cat_df = pd.DataFrame(train_cat_encoded, columns=categorical_features, index=train_data.index)
val_cat_df = pd.DataFrame(val_cat_encoded, columns=categorical_features, index=val_data.index)
test_cat_df = pd.DataFrame(test_cat_encoded, columns=categorical_features, index=test_data.index)

y_train = train_data['watched'].values
y_val = val_data['watched'].values
y_test = test_data['watched'].values

print(f"训练集大小: {len(train_data)}")
print(f"验证集大小: {len(val_data)}")
print(f"测试集大小: {len(test_data)}")

cat_dims = {col: len(np.unique(train_cat_encoded[:, i])) for i, col in enumerate(categorical_features)}
num_feat_count = train_num_scaled.shape[1]
print(f"类别特征维度: {cat_dims}")
print(f"数值特征数量: {num_feat_count}")

# 打包输入函数
def pack_inputs(cat_df, num_df):
    inputs = [cat_df[col].values for col in categorical_features]
    inputs.append(num_df.values.astype(np.float32))
    return inputs

train_inputs = pack_inputs(train_cat_df, train_num_scaled)
val_inputs = pack_inputs(val_cat_df, val_num_scaled)
test_inputs = pack_inputs(test_cat_df, test_num_scaled)

# ----------------------------- 3. DeepFM 模型构建 -----------------------------
def build_deepfm_model(cat_dims, num_numerical, embedding_dim=8,
                       dnn_units=[32, 16], dropout_rate=0.3, l2_reg=0.001):
    inputs = []
    cat_embeds_for_fm = []
    cat_embeds_flat = []
    for name in categorical_features:
        dim = cat_dims[name]
        inp = layers.Input(shape=(1,), name=f'inp_{name}', dtype='int32')
        inputs.append(inp)
        emb = layers.Embedding(input_dim=dim, output_dim=embedding_dim,
                               embeddings_regularizer=tf.keras.regularizers.l2(l2_reg))(inp)
        cat_embeds_for_fm.append(emb)
        emb_flat = layers.Flatten()(emb)
        cat_embeds_flat.append(emb_flat)

    num_inp = layers.Input(shape=(num_numerical,), name='inp_numerical')
    inputs.append(num_inp)
    dnn_input = layers.Concatenate()(cat_embeds_flat + [num_inp])

    # 一阶线性部分
    linear_logit = layers.Dense(1, use_bias=False,
                                kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(dnn_input)

    # 二阶FM部分
    if len(cat_embeds_for_fm) > 0:
        concat_for_fm = layers.Concatenate(axis=1)(cat_embeds_for_fm)
        def fm_interaction(x):
            sum_embed = tf.reduce_sum(x, axis=1)
            sq_sum = tf.square(sum_embed)
            sum_sq = tf.reduce_sum(tf.square(x), axis=1)
            return 0.5 * tf.reduce_sum(sq_sum - sum_sq, axis=1, keepdims=True)
        fm_logit = layers.Lambda(fm_interaction)(concat_for_fm)
    else:
        fm_logit = layers.Lambda(lambda x: tf.zeros_like(x))(linear_logit)

    # DNN部分
    dnn_hidden = dnn_input
    for units in dnn_units:
        dnn_hidden = layers.Dense(units, activation='relu',
                                  kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(dnn_hidden)
        dnn_hidden = layers.Dropout(dropout_rate)(dnn_hidden)
    dnn_logit = layers.Dense(1, activation=None,
                             kernel_regularizer=tf.keras.regularizers.l2(l2_reg))(dnn_hidden)

    final_logit = layers.Add()([linear_logit, fm_logit, dnn_logit])
    output = layers.Activation('sigmoid')(final_logit)
    model = Model(inputs=inputs, outputs=output)
    return model

# ----------------------------- 4. 训练与评估 -----------------------------

embedding_dim = 10
dnn_units = [36, 14]
dropout_rate = 0.17
l2_reg = 0.0036
learning_rate = 0.039

print("\n构建 DeepFM 模型（对照组）...")
model = build_deepfm_model(cat_dims, num_feat_count,
                           embedding_dim=embedding_dim,
                           dnn_units=dnn_units,
                           dropout_rate=dropout_rate,
                           l2_reg=l2_reg)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
              loss='binary_crossentropy', metrics=[tf.keras.metrics.AUC()])

# 训练
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=3, mode='max', restore_best_weights=True)
history = model.fit(train_inputs, y_train,
                    validation_data=(val_inputs, y_val),
                    epochs=20,
                    batch_size=512,
                    callbacks=[early_stop],
                    verbose=1)

# 测试集评估
test_pred = model.predict(test_inputs).flatten()
test_auc = roc_auc_score(y_test, test_pred)
print(f"\n=== 对照组 DeepFM 测试结果 ===")
print(f"测试集 AUC: {test_auc:.6f}")

# 绘图
auc_key = None
val_auc_key = None
for key in history.history.keys():
    if key.startswith('auc') and auc_key is None:
        auc_key = key
    if key.startswith('val_auc') and val_auc_key is None:
        val_auc_key = key

if auc_key and val_auc_key:
    plt.figure(figsize=(10, 5))
    plt.plot(history.history[auc_key], label='Train AUC')
    plt.plot(history.history[val_auc_key], label='Val AUC')
    plt.title(f'DeepFM Baseline (Test AUC: {test_auc:.4f})')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True)
    plt.show()
else:
    print("无法找到 AUC 历史键，跳过绘图。")