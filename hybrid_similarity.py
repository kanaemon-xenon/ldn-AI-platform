import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import jieba
import json

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_BERT_AVAILABLE = True
except ImportError:
    SENTENCE_BERT_AVAILABLE = False
    print("Sentence-BERT 未安装，将使用TF-IDF模式")

class HybridSimilarityCalculator:
    def __init__(self):
        self.cases = []
        self.tfidf_vectorizer = None
        self.tfidf_vectors = None
        self.sbert_model = None
        self.sbert_vectors = None
        self.cluster_model = None
        self.cluster_labels = None
        
        # 初始化Sentence-BERT（如果可用）
        if SENTENCE_BERT_AVAILABLE:
            try:
                print("?? 加载Sentence-BERT模型...")
                self.sbert_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
                print("? Sentence-BERT模型加载成功")
            except Exception as e:
                print(f"?? Sentence-BERT加载失败: {e}")
                self.sbert_model = None
    
    def load_cases(self, database_path='case_database.json'):
        """加载案例数据"""
        try:
            with open(database_path, 'r', encoding='utf-8') as f:
                database = json.load(f)
            self.cases = database.get('cases', [])
            print(f"? 加载 {len(self.cases)} 个案例")
            return True
        except Exception as e:
            print(f"? 案例加载失败: {e}")
            return False
    
    def prepare_texts(self):
        """准备文本数据"""
        texts = []
        for case in self.cases:
            # 组合多个字段
            text_parts = [
                case.get('title', ''),
                case.get('summary', ''),
                ' '.join(case.get('keywords', [])),
                case.get('legal_issue', '')
            ]
            text = ' '.join([part for part in text_parts if part])
            texts.append(text)
        return texts
    
    def build_tfidf_vectors(self):
        """构建TF-IDF向量"""
        if not self.cases:
            return False
            
        texts = self.prepare_texts()
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            min_df=1,
            max_df=0.85,
            stop_words=['的', '了', '在', '是', '有', '和', '与', '及']
        )
        
        self.tfidf_vectors = self.tfidf_vectorizer.fit_transform(texts)
        print(f"? TF-IDF向量构建完成: {self.tfidf_vectors.shape}")
        return True
    
    def build_sbert_vectors(self):
        """构建Sentence-BERT向量"""
        if not self.sbert_model or not self.cases:
            return False
            
        texts = self.prepare_texts()
        
        try:
            self.sbert_vectors = self.sbert_model.encode(texts, normalize_embeddings=True)
            print(f"? Sentence-BERT向量构建完成: {self.sbert_vectors.shape}")
            return True
        except Exception as e:
            print(f"?? Sentence-BERT编码失败: {e}")
            return False
    
    def build_clusters(self, n_clusters=8):
        """构建案例聚类"""
        if self.tfidf_vectors is None:
            return False
            
        n_clusters = min(n_clusters, len(self.cases) // 3)
        if n_clusters < 2:
            return False
            
        self.cluster_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = self.cluster_model.fit_predict(self.tfidf_vectors)
        print(f"? 案例聚类完成: {n_clusters} 个簇")
        return True
    
    def calculate_similarity(self, query_text, top_n=5, method='hybrid'):
        """计算相似度"""
        if not self.cases:
            return []
        
        # 准备查询文本
        query_text_processed = self._preprocess_query(query_text)
        
        if method == 'tfidf':
            return self._tfidf_similarity(query_text_processed, top_n)
        elif method == 'sbert' and self.sbert_model:
            return self._sbert_similarity(query_text_processed, top_n)
        else:
            return self._hybrid_similarity(query_text_processed, top_n)
    
    def _preprocess_query(self, text):
        """预处理查询文本"""
        # 简单的文本清理
        return text.replace('\n', ' ').replace('\r', ' ').strip()
    
    def _tfidf_similarity(self, query_text, top_n):
        """TF-IDF相似度计算"""
        if self.tfidf_vectors is None:
            return []
            
        query_vector = self.tfidf_vectorizer.transform([query_text])
        similarities = cosine_similarity(query_vector, self.tfidf_vectors).flatten()
        
        return self._format_results(similarities, top_n)
    
    def _sbert_similarity(self, query_text, top_n):
        """Sentence-BERT相似度计算"""
        if self.sbert_vectors is None:
            return []
            
        query_vector = self.sbert_model.encode([query_text], normalize_embeddings=True)
        similarities = np.dot(query_vector, self.sbert_vectors.T).flatten()
        
        return self._format_results(similarities, top_n)
    
    def _hybrid_similarity(self, query_text, top_n):
        """混合相似度计算"""
        if self.tfidf_vectors is None:
            return []
            
        # TF-IDF相似度
        query_vector_tfidf = self.tfidf_vectorizer.transform([query_text])
        tfidf_similarities = cosine_similarity(query_vector_tfidf, self.tfidf_vectors).flatten()
        
        # 如果有Sentence-BERT，结合两者
        if self.sbert_vectors is not None:
            query_vector_sbert = self.sbert_model.encode([query_text], normalize_embeddings=True)
            sbert_similarities = np.dot(query_vector_sbert, self.sbert_vectors.T).flatten()
            
            # 加权融合 (TF-IDF 0.4 + SBERT 0.6)
            combined_similarities = (tfidf_similarities * 0.4) + (sbert_similarities * 0.6)
        else:
            combined_similarities = tfidf_similarities
        
        # 聚类增强
        if self.cluster_labels is not None:
            try:
                query_cluster = self.cluster_model.predict(query_vector_tfidf)[0]
                for i, cluster_id in enumerate(self.cluster_labels):
                    if cluster_id == query_cluster:
                        combined_similarities[i] += 0.1  # 同簇案例加分
            except:
                pass
        
        return self._format_results(combined_similarities, top_n)
    
    def _format_results(self, similarities, top_n):
        """格式化结果"""
        # 获取最相似的案例
        similar_indices = similarities.argsort()[-top_n:][::-1]
        results = []
        
        for idx in similar_indices:
            if similarities[idx] > 0.1:  # 相似度阈值
                case = self.cases[idx].copy()
                case['similarity_score'] = float(similarities[idx])
                case['similarity_percent'] = f"{(similarities[idx] * 100):.1f}%"
                
                # 添加聚类信息
                if self.cluster_labels is not None:
                    case['cluster_id'] = int(self.cluster_labels[idx])
                
                results.append(case)
        
        return results[:top_n]

# 全局实例
similarity_calculator = HybridSimilarityCalculator()

def initialize_similarity_system():
    """初始化相似度计算系统"""
    print("初始化相似度计算系统...")
    
    # 加载案例
    if not similarity_calculator.load_cases():
        return False
    
    # 构建TF-IDF向量
    if not similarity_calculator.build_tfidf_vectors():
        return False
    
    # 构建Sentence-BERT向量
    similarity_calculator.build_sbert_vectors()
    
    # 构建聚类
    similarity_calculator.build_clusters()
    
    print("相似度计算系统初始化完成")
    return True