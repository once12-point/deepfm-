import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import tensorflow as tf
import keras
from keras import Model
from keras.layers import (Input, Embedding, Dense, Dropout, Concatenate, Add, Multiply,
                          Lambda, BatchNormalization, Layer, Flatten)
from keras.regularizers import l2
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings('ignore')
np.random.seed(42)
tf.random.set_seed(42)

print("Keras 版本:", keras.__version__)
print("TensorFlow版本:", tf.__version__)

gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"使用GPU: {gpus}")
    except RuntimeError as e:
        print(f"GPU配置失败: {e}")
else:
    print("未检测到GPU，使用CPU进行训练")

# ===================== 自定义可序列化层 =====================
@keras.saving.register_keras_serializable(package="Custom")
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

@keras.saving.register_keras_serializable(package="Custom")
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

@keras.saving.register_keras_serializable(package="Custom")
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

@keras.saving.register_keras_serializable(package="Custom", name="gaussian_noise_function")
def gaussian_noise_function(x, stddev=0.01):
    return x + tf.random.normal(tf.shape(x), mean=0.0, stddev=stddev)

# ===================== 1. 数据加载与预处理（对齐 ） =====================
def load_real_youtube_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到文件: {file_path}")
    print(f"正在加载数据: {file_path} ...")
    df = pd.read_csv(file_path, encoding='utf-8')
    print(f"原始数据形状: {df.shape}")

    col_map = {}
    if 'video_id' in df.columns: col_map['video_id'] = 'video_id'
    if 'title' in df.columns: col_map['title'] = 'title'
    if 'category_id' in df.columns: col_map['category_id'] = 'category_id'
    if 'views' in df.columns: col_map['views'] = 'view_count'
    elif 'view_count' in df.columns: col_map['view_count'] = 'view_count'
    if 'likes' in df.columns: col_map['likes'] = 'like_count'
    elif 'like_count' in df.columns: col_map['like_count'] = 'like_count'
    if 'published_at' in df.columns: col_map['published_at'] = 'published_date'
    elif 'published_date' in df.columns: col_map['published_date'] = 'published_date'
    df = df.rename(columns=col_map)

    if 'description' not in df.columns: df['description'] = ""
    if 'tags' not in df.columns: df['tags'] = ""
    if 'published_date' not in df.columns: df['published_date'] = datetime.now()

    df['tags'] = df['tags'].apply(lambda x: x.replace('|', ',') if isinstance(x, str) else "")
    df['published_date'] = pd.to_datetime(df['published_date'], errors='coerce')
    now = pd.Timestamp.now(tz='UTC') if df['published_date'].dt.tz is not None else pd.Timestamp.now()
    if df['published_date'].dt.tz is not None:
        df['published_date'] = df['published_date'].dt.tz_convert('UTC')
    else:
        df['published_date'] = df['published_date'].dt.tz_localize(None)
    time_diff = (now - df['published_date']).dt.total_seconds()
    df['days_since_publish'] = time_diff / (24 * 3600)
    df['days_since_publish'] = df['days_since_publish'].fillna(0).clip(lower=0)

    df['view_count'] = pd.to_numeric(df['view_count'], errors='coerce').fillna(0)
    df['like_count'] = pd.to_numeric(df['like_count'], errors='coerce').fillna(0)

    if 'channel_id' not in df.columns:
        if 'channel_title' in df.columns:
            le_ch = LabelEncoder()
            df['channel_id'] = le_ch.fit_transform(df['channel_title'].astype(str))
        else:
            df['channel_id'] = df['video_id']

    df['like_rate'] = df['like_count'] / (df['view_count'] + 1)
    median_views = df['view_count'].median()
    df['watched'] = ((df['like_rate'] > 0.03) & (df['view_count'] > median_views)).astype(int)
    print(f"正样本比例: {df['watched'].mean():.2%}")

    if len(df) > 50000:
        print("数据量较大，随机采样 10,000 条...")
        df = df.sample(n=10000, random_state=42).reset_index(drop=True)
    return df

# ===================== 2. 特征工程 =====================
def feature_engineering(data):
    stat_features = ['view_count', 'like_count', 'days_since_publish']
    text_cols = ['title', 'tags']
    if 'description' in data.columns and data['description'].str.len().sum() > 0:
        text_cols.append('description')
    data['combined_text'] = data[text_cols].apply(lambda x: ' '.join(x.dropna().astype(str)), axis=1)

    categorical_features = ['video_id', 'channel_id', 'category_id']
    for col in categorical_features:
        data[col] = data[col].astype(str)

    idx = np.arange(len(data))
    idx_train, idx_temp = train_test_split(idx, test_size=0.3, random_state=42)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=42)

    train_data = data.iloc[idx_train]
    val_data = data.iloc[idx_val]
    test_data = data.iloc[idx_test]

    scaler_stats = StandardScaler()
    train_num_scaled = scaler_stats.fit_transform(train_data[stat_features])
    val_num_scaled = scaler_stats.transform(val_data[stat_features])
    test_num_scaled = scaler_stats.transform(test_data[stat_features])

    vectorizer = TfidfVectorizer(max_features=50, stop_words='english', max_df=0.9, min_df=2)
    train_tfidf = vectorizer.fit_transform(train_data['combined_text'].fillna("").astype(str)).toarray()
    val_tfidf = vectorizer.transform(val_data['combined_text'].fillna("").astype(str)).toarray()
    test_tfidf = vectorizer.transform(test_data['combined_text'].fillna("").astype(str)).toarray()

    train_num_full = np.hstack([train_num_scaled, train_tfidf])
    val_num_full = np.hstack([val_num_scaled, val_tfidf])
    test_num_full = np.hstack([test_num_scaled, test_tfidf])

    print(f"TF-IDF 特征数量: {train_tfidf.shape[1]}, 总数值特征: {train_num_full.shape[1]}")

    cat_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    train_cat_encoded = cat_encoder.fit_transform(train_data[categorical_features]).astype(np.int32)
    val_cat_encoded = cat_encoder.transform(val_data[categorical_features]).astype(np.int32)
    test_cat_encoded = cat_encoder.transform(test_data[categorical_features]).astype(np.int32)

    # 预留0给未知值，训练集中已知类别整体+1，减少线上未知类别冲突
    train_cat_encoded = train_cat_encoded + 1
    val_cat_encoded[val_cat_encoded == -1] = 0
    test_cat_encoded[test_cat_encoded == -1] = 0
    val_cat_encoded[val_cat_encoded != 0] = val_cat_encoded[val_cat_encoded != 0] + 1
    test_cat_encoded[test_cat_encoded != 0] = test_cat_encoded[test_cat_encoded != 0] + 1

    train_cat_df = pd.DataFrame(train_cat_encoded, columns=categorical_features, index=train_data.index)
    val_cat_df = pd.DataFrame(val_cat_encoded, columns=categorical_features, index=val_data.index)
    test_cat_df = pd.DataFrame(test_cat_encoded, columns=categorical_features, index=test_data.index)

    y_train = train_data['watched'].values
    y_val = val_data['watched'].values
    y_test = test_data['watched'].values

    cat_dims = {col: int(np.max(train_cat_encoded[:, i])) + 1 for i, col in enumerate(categorical_features)}
    num_feat_count = train_num_full.shape[1]

    print(f"类别特征维度: {cat_dims}, 数值特征数量: {num_feat_count}")
    return (train_cat_df, val_cat_df, test_cat_df,
            train_num_full, val_num_full, test_num_full,
            y_train, y_val, y_test, cat_dims, num_feat_count)

# ===================== 3. DeepFM模型构建（使用自定义层） =====================
def build_deepfm_model(cat_dims, num_numerical, embedding_dim=16, dnn_units=[64,32],
                       dropout_rate=0.4, l2_reg=0.001):
    inputs = []
    cat_embeds_for_fm = []
    cat_embeds_flat = []

    for name, dim in cat_dims.items():
        inp = Input(shape=(1,), name=f'inp_{name}', dtype='int32')
        inputs.append(inp)
        embed = Embedding(input_dim=dim, output_dim=embedding_dim,
                          embeddings_regularizer=l2(l2_reg), name=f'embed_{name}')(inp)
        embed_squeezed = SqueezeLayer(axis=1, name=f'squeeze_{name}')(embed)
        cat_embeds_for_fm.append(embed_squeezed)
        cat_embeds_flat.append(embed_squeezed)

    if num_numerical > 0:
        numerical_input = Input(shape=(num_numerical,), name='numerical_input')
        inputs.append(numerical_input)
        noisy_num = Lambda(gaussian_noise_function, name='noise_numerical')(numerical_input)
        numerical_processed = Dense(embedding_dim, activation='relu',
                                    kernel_regularizer=l2(l2_reg), name='numerical_dense')(noisy_num)
        cat_embeds_for_fm.append(numerical_processed)
        cat_embeds_flat.append(numerical_processed)

    # FM一阶项
    first_order_sum = Add(name='fm_first_sum')(cat_embeds_for_fm)
    first_order_sum = ReduceSumLayer(axis=1, keepdims=True, name='fm_first_sum_agg')(first_order_sum)

    # FM二阶项
    fm_second = FMInteractionLayer(name='fm_interaction')(cat_embeds_for_fm)

    # Deep部分
    deep_input = Concatenate(axis=1, name='deep_concat')(cat_embeds_flat)
    deep_output = deep_input
    for i, units in enumerate(dnn_units):
        deep_output = Dense(units, activation='relu',
                            kernel_regularizer=l2(l2_reg), name=f'deep_dense_{i}')(deep_output)
        deep_output = BatchNormalization(name=f'bn_{i}')(deep_output)
        deep_output = Dropout(dropout_rate, name=f'dropout_{i}')(deep_output)
    deep_out = Dense(1, activation=None, kernel_regularizer=l2(l2_reg), name='deep_output')(deep_output)

    concat_final = Concatenate(axis=1, name='final_concat')([first_order_sum, fm_second, deep_out])
    output = Dense(1, activation='sigmoid',
                   kernel_regularizer=l2(l2_reg * 2),
                   bias_regularizer=l2(l2_reg * 2),
                   name='output')(concat_final)

    model = Model(inputs=inputs, outputs=output)
    return model

# ===================== 4. 适应度函数（用于PSO） =====================
def _build_fitness_cache_key(params):
    emb_dim = int(round(params[0]))
    dnn0 = int(round(params[1]))
    dnn1 = int(round(params[2]))
    dropout = round(float(params[3]), 4)
    l2_log = round(float(params[4]), 4)
    lr_log = round(float(params[5]), 4)
    return (emb_dim, dnn0, dnn1, dropout, l2_log, lr_log)

def fitness(params, train_cat, train_num, y_train, cat_dims, num_feat_count,
            n_splits=3, fitness_cache=None):
    """ params: [emb_dim, dnn0, dnn1, dropout, l2_reg_log, lr_log] """
    emb_dim = int(round(params[0]))
    dnn0 = int(round(params[1]))
    dnn1 = int(round(params[2]))
    dropout = params[3]
    l2_reg = 10 ** params[4]   # params[4] 存放的是 log10(l2_reg)
    lr = 10 ** params[5]       # params[5] 存放的是 log10(learning_rate)

    # 边界检查
    if emb_dim < 4 or emb_dim > 32: return 0.0
    if dnn0 < 8 or dnn0 > 128: return 0.0
    if dnn1 < 8 or dnn1 > 128: return 0.0
    if dropout < 0.1 or dropout > 0.6: return 0.0

    cache_key = _build_fitness_cache_key(params)
    if fitness_cache is not None and cache_key in fitness_cache:
        return fitness_cache[cache_key]

    train_cat_df = pd.DataFrame(train_cat) if not isinstance(train_cat, pd.DataFrame) else train_cat
    train_num_arr = train_num.values if isinstance(train_num, pd.DataFrame) else train_num
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_aucs = []

    for tr_idx, val_idx in skf.split(train_cat_df, y_train):
        X_cat_tr = train_cat_df.iloc[tr_idx]
        X_cat_val = train_cat_df.iloc[val_idx]
        X_num_tr = train_num_arr[tr_idx]
        X_num_val = train_num_arr[val_idx]
        y_tr = y_train[tr_idx]
        y_val = y_train[val_idx]

        model = build_deepfm_model(cat_dims, num_feat_count,
                                   embedding_dim=emb_dim,
                                   dnn_units=[dnn0, dnn1],
                                   dropout_rate=dropout,
                                   l2_reg=l2_reg)
        model.compile(
            optimizer=Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=[tf.keras.metrics.AUC(name='auc')]
        )

        inputs_tr = {f'inp_{col}': X_cat_tr[col].values for col in X_cat_tr.columns}
        inputs_tr['numerical_input'] = X_num_tr
        inputs_val = {f'inp_{col}': X_cat_val[col].values for col in X_cat_val.columns}
        inputs_val['numerical_input'] = X_num_val

        model.fit(
            inputs_tr, y_tr,
            validation_data=(inputs_val, y_val),
            epochs=20,
            batch_size=32,
            verbose=0,
            callbacks=[EarlyStopping(monitor='val_auc', patience=3, mode='max', restore_best_weights=True)]
        )
        y_pred = model.predict(inputs_val, verbose=0).flatten()
        fold_aucs.append(roc_auc_score(y_val, y_pred))

    auc = float(np.mean(fold_aucs))

    if fitness_cache is not None:
        fitness_cache[cache_key] = auc
    return auc

# ===================== 5. 动态粒子群优化器 =====================
class DynamicPSO:
    def __init__(self, n_particles=20, n_iterations=30,
                 w_start=0.9, w_end=0.4, c1=2.0, c2=2.0,
                 bounds=None):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w_start = w_start
        self.w_end = w_end
        self.c1 = c1
        self.c2 = c2
        self.bounds = bounds          # list of (min, max) for each dim
        self.dim = len(bounds)
        self.positions = None
        self.velocities = None
        self.pbest_pos = None
        self.pbest_val = None
        self.gbest_pos = None
        self.gbest_val = -np.inf

    def _init_particles(self):
        self.positions = np.zeros((self.n_particles, self.dim))
        self.velocities = np.zeros_like(self.positions)
        for d in range(self.dim):
            low, high = self.bounds[d]
            self.positions[:, d] = np.random.uniform(low, high, self.n_particles)
            # 速度初始化为范围的一定比例
            scale = high - low
            self.velocities[:, d] = np.random.uniform(-0.1*scale, 0.1*scale, self.n_particles)
        self.pbest_pos = self.positions.copy()
        self.pbest_val = np.full(self.n_particles, -np.inf)
        self.gbest_pos = np.zeros(self.dim)
        self.gbest_val = -np.inf

    def _bound_and_reflect(self):
        for d in range(self.dim):
            low, high = self.bounds[d]
            # 位置边界处理
            mask_low = self.positions[:, d] < low
            mask_high = self.positions[:, d] > high
            self.positions[mask_low, d] = low + (low - self.positions[mask_low, d])
            self.positions[mask_high, d] = high - (self.positions[mask_high, d] - high)
            # 再次裁剪防止超出
            self.positions[:, d] = np.clip(self.positions[:, d], low, high)
            # 速度限制在范围的 20% 以内
            max_vel = 0.2 * (high - low)
            self.velocities[:, d] = np.clip(self.velocities[:, d], -max_vel, max_vel)

    def optimize(self, fitness_func, *fitness_args):
        self._init_particles()
        global_best_hist = []

        for it in range(self.n_iterations):
            # 计算惯性权重（线性递减）
            w = self.w_start - (self.w_start - self.w_end) * (it / self.n_iterations)

            # 评估所有粒子
            for i in range(self.n_particles):
                val = fitness_func(self.positions[i], *fitness_args)
                if val > self.pbest_val[i]:
                    self.pbest_val[i] = val
                    self.pbest_pos[i] = self.positions[i].copy()
                if val > self.gbest_val:
                    self.gbest_val = val
                    self.gbest_pos = self.positions[i].copy()

            # 更新速度和位置
            r1 = np.random.rand(self.n_particles, self.dim)
            r2 = np.random.rand(self.n_particles, self.dim)
            self.velocities = (w * self.velocities +
                               self.c1 * r1 * (self.pbest_pos - self.positions) +
                               self.c2 * r2 * (self.gbest_pos - self.positions))
            self.positions += self.velocities
            self._bound_and_reflect()

            global_best_hist.append(self.gbest_val)
            print(f"Iter {it+1}/{self.n_iterations} | w={w:.3f} | Best AUC={self.gbest_val:.4f}")

        return self.gbest_pos, self.gbest_val, global_best_hist

# ===================== 6. 使用PSO进行超参数优化 =====================
def pso_optimize(train_cat, train_num, y_train, cat_dims, num_feat_count):
    # 参数顺序：[emb_dim, dnn0, dnn1, dropout, log10(l2_reg), log10(lr)]
    bounds = [
        (4, 32),        # embedding_dim
        (8, 128),       # dnn_units_0
        (8, 64),        # dnn_units_1
        (0.1, 0.6),     # dropout
        (-5, -1),       # log10(l2_reg), 对应 1e-5 ~ 0.1
        (-4, -2)        # log10(lr), 对应 1e-4 ~ 0.01
    ]
    print("启动动态粒子群优化...")
    pso = DynamicPSO(n_particles=20, n_iterations=25, w_start=0.9, w_end=0.4, bounds=bounds)
    fitness_cache = {}

    best_pos, best_auc, hist = pso.optimize(
        fitness, train_cat, train_num, y_train, cat_dims, num_feat_count, 3, fitness_cache
    )

    # 解码最优参数
    emb_dim = int(round(best_pos[0]))
    dnn0 = int(round(best_pos[1]))
    dnn1 = int(round(best_pos[2]))
    dropout = best_pos[3]
    l2_reg = 10 ** best_pos[4]
    lr = 10 ** best_pos[5]

    print(f"\nPSO优化完成！最优参数:")
    print(f"embedding_dim={emb_dim}, dnn_units=[{dnn0},{dnn1}], dropout={dropout:.3f}, l2_reg={l2_reg:.5f}, lr={lr:.5f}")
    print(f"对应平均AUC: {best_auc:.4f}")

    # 绘制PSO迭代曲线
    plt.figure(figsize=(8,4))
    plt.plot(hist, marker='o')
    plt.xlabel('Iteration')
    plt.ylabel('Best AUC')
    plt.title('PSO Optimization Process')
    plt.grid(True)
    plt.savefig('pso_history.png')
    plt.show()
    return [emb_dim, dnn0, dnn1, dropout, l2_reg, lr]

# ===================== 7. 最终模型训练与评估 =====================
def train_and_evaluate(best_params, train_cat, val_cat, test_cat,
                       train_num, val_num, test_num,
                       y_train, y_val, y_test, cat_dims, num_feat_count):
    emb_dim, dnn0, dnn1, dropout, l2_reg, lr = best_params
    print(f"使用PSO最优参数训练最终模型...")
    model = build_deepfm_model(cat_dims, num_feat_count,
                               embedding_dim=emb_dim,
                               dnn_units=[dnn0, dnn1],
                               dropout_rate=dropout,
                               l2_reg=l2_reg)
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    model.summary()

    X_train_dict = {f'inp_{col}': train_cat[col].values for col in train_cat.columns}
    X_train_dict['numerical_input'] = train_num.values if isinstance(train_num, pd.DataFrame) else train_num
    X_val_dict = {f'inp_{col}': val_cat[col].values for col in val_cat.columns}
    X_val_dict['numerical_input'] = val_num.values if isinstance(val_num, pd.DataFrame) else val_num
    X_test_dict = {f'inp_{col}': test_cat[col].values for col in test_cat.columns}
    X_test_dict['numerical_input'] = test_num.values if isinstance(test_num, pd.DataFrame) else test_num

    early_stop = EarlyStopping(monitor='val_auc', mode='max', patience=10, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)

    history = model.fit(X_train_dict, y_train,
                        validation_data=(X_val_dict, y_val),
                        epochs=100, batch_size=32, verbose=1,
                        callbacks=[early_stop, reduce_lr])

    # 评估
    train_pred = model.predict(X_train_dict, verbose=0).flatten()
    val_pred = model.predict(X_val_dict, verbose=0).flatten()
    test_pred = model.predict(X_test_dict, verbose=0).flatten()
    test_pred_bin = (test_pred > 0.5).astype(int)

    train_auc = roc_auc_score(y_train, train_pred)
    val_auc = roc_auc_score(y_val, val_pred)
    test_auc = roc_auc_score(y_test, test_pred)
    acc = accuracy_score(y_test, test_pred_bin)
    f1 = f1_score(y_test, test_pred_bin)

    print(f"\nTrain AUC: {train_auc:.4f}, Val AUC: {val_auc:.4f}, Test AUC: {test_auc:.4f}")
    print(f"Test Accuracy: {acc:.4f}, Test F1: {f1:.4f}")

    model.save('robust_deepfm_youtube_recommender.keras')
    print("模型已保存为 robust_deepfm_youtube_recommender.keras")

    # 绘图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes[0, 0].plot(history.history['loss'], label='Train Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Loss'); axes[0, 0].legend()

    axes[0, 1].plot(history.history['accuracy'], label='Train Acc')
    axes[0, 1].plot(history.history['val_accuracy'], label='Val Acc')
    axes[0, 1].set_title('Accuracy'); axes[0, 1].legend()

    if 'val_auc' in history.history:
        axes[1, 0].plot(history.history['val_auc'], label='Val AUC', color='green')
    axes[1, 0].set_title('Validation AUC'); axes[1, 0].legend()

    axes[1, 1].bar(['Train', 'Val', 'Test'], [train_auc, val_auc, test_auc], color=['blue','orange','red'])
    axes[1, 1].set_title(f'AUC Comparison (Overfit: {train_auc-val_auc:.4f})')

    plt.tight_layout()
    plt.savefig('training_results.png')
    plt.show()
    return model

# ===================== 8. 主程序 =====================
def main():
    data_path = r"D:\计算智能\youtube_data.csv"
    try:
        df = load_real_youtube_data(data_path)
        (train_cat, val_cat, test_cat,
         train_num, val_num, test_num,
         y_train, y_val, y_test,
         cat_dims, num_feat_count) = feature_engineering(df)

        best_params = pso_optimize(train_cat, train_num, y_train, cat_dims, num_feat_count)
        model = train_and_evaluate(best_params, train_cat, val_cat, test_cat,
                                   train_num, val_num, test_num,
                                   y_train, y_val, y_test, cat_dims, num_feat_count)
        print("YouTube视频推荐系统训练完成！")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()