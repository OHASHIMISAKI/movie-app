from flask import Flask, render_template, jsonify, request
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix

app = Flask(__name__)

# 1. データの読み込みと前処理
try:
    movies = pd.read_csv('movies_100k.csv', sep='|', encoding='latin-1')
except Exception as e:
    print(f"movies_100k.csv の読み込みに失敗しました: {e}")
    # 失敗した場合、区切り文字なし(カンマ)で再試行
    movies = pd.read_csv('movies_100k.csv', encoding='latin-1')

# 評価データの読み込み
ratings = pd.read_csv('ratings_100k.csv')

# カラム名（列名）を統一
if 'movie_id' in movies.columns:
    movies = movies.rename(columns={'movie_id': 'movieId'})

# 必要な列だけ残す（タイトルとID）
movies = movies[['movieId', 'movie_title']]

# データを結合
df = pd.merge(ratings, movies, on='movieId')

# 計算用の行列を作成（行：映画、列：ユーザー、値：評価点）
movie_user_matrix = df.pivot_table(index='movie_title', columns='userId', values='rating').fillna(0)
movie_user_matrix_sparse = csr_matrix(movie_user_matrix.values)

# AIモデルの作成（近傍法：似ている映画を探す計算式）
model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
model_knn.fit(movie_user_matrix_sparse)


# 2. 推薦ロジック
def get_popular_movies(n=5):
    """
    【未選択時】人気ランキングを返す
    評価数が50件以上ある映画の中で、平均点が高い順に表示
    """
    rating_counts = df.groupby('movie_title')['rating'].count()
    avg_ratings = df.groupby('movie_title')['rating'].mean()
    
    popular_df = pd.DataFrame({'mean_rating': avg_ratings, 'count': rating_counts})
    
    # 信頼性を担保するため、評価数が50件以上のものに絞る
    popular_df = popular_df[popular_df['count'] > 50]
    
    # 平均点が高い順に並び替え
    top_movies = popular_df.sort_values(by='mean_rating', ascending=False).head(n)
    
    return top_movies.index.tolist()

def get_recommendations(selected_movies, n=5):
    """
    【選択時】選んだ映画と似ている映画を探す
    """
    candidates = {}
    
    for movie_title in selected_movies:
        # データに存在しない映画名が来た場合はスキップ
        if movie_title not in movie_user_matrix.index:
            continue
            
        # その映画のデータ上の場所（インデックス）を取得
        query_index = movie_user_matrix.index.get_loc(movie_title)
        
        # 似ている映画を10個探す
        distances, indices = model_knn.kneighbors(
            movie_user_matrix.iloc[query_index, :].values.reshape(1, -1), 
            n_neighbors=10
        )
        
        # 候補リストに追加
        # 0番目は自分自身なので1番目からスタート
        for i in range(1, len(distances.flatten())):
            idx = indices.flatten()[i]
            dist = distances.flatten()[i]
            title = movie_user_matrix.index[idx]
            
            # すでに選んだ映画は候補に入れない
            if title in selected_movies:
                continue
            
            # 候補に追加（距離が近いもの優先）
            if title not in candidates:
                candidates[title] = dist
            else:
                candidates[title] = min(candidates[title], dist)

    # 類似度が高い順（距離が小さい順）に並び替えて、上位を返す
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1])
    return [item[0] for item in sorted_candidates[:n]]

# 3. Webページとの通信部分
@app.route('/')
def index():
    # トップページを表示
    return render_template('index.html')

@app.route('/api/movies')
def api_movies():
    # プルダウン用の映画リストを返す
    titles = sorted(movies['movie_title'].unique().tolist())
    return jsonify(titles)

@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    # フロントエンドから送られてきたデータを受け取る
    data = request.json
    selected = [m for m in data.get('movies', []) if m] # 空文字を除去
    
    if not selected:
        # 未選択の場合：人気上位5作品を表示
        recommendations = get_popular_movies()
        message = "おすすめ映画です！まずはこちらから！"
    else:
        # 選択済みの場合：類似映画を表示
        recommendations = get_recommendations(selected)
        message = "あなたが選んだ映画の傾向から、おすすめを表示しています！"
        
    return jsonify({"movies": recommendations, "message": message})

if __name__ == '__main__':
    app.run(debug=True, port=5000)