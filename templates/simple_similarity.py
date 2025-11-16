import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class SimpleSimilarity:
    def __init__(self):
        self.cases = []
        self.vectorizer = None
        self.vectors = None
    
    def load_cases(self):
        """加载案例数据"""
        try:
            with open('case_database.json', 'r', encoding='utf-8') as f:
                database = json.load(f)
            self.cases = database.get('cases', [])
            print(f"✅ 加载 {len(self.cases)} 个案例")
            return True
        except:
            print("❌ 案例加载失败")
            return False
    
    def build_vectors(self):
        """构建TF-IDF向量"""
        if not self.cases:
            return False
            
        texts = []
        for case in self.cases:
            text = f"{case.get('title', '')} {case.get('summary', '')} {' '.join(case.get('keywords', []))}"
            texts.append(text)
        
        self.vectorizer = TfidfVectorizer(max_features=500)
        self.vectors = self.vectorizer.fit_transform(texts)
        print("✅ TF-IDF向量构建完成")
        return True
    
    def find_similar(self, query_text, top_n=3):
        """查找相似案例"""
        if not self.vectors:
            return []
            
        query_vec = self.vectorizer.transform([query_text])
        similarities = cosine_similarity(query_vec, self.vectors).flatten()
        
        # 获取最相似的案例
        results = []
        for idx in similarities.argsort()[-top_n:][::-1]:
            if similarities[idx] > 0.1:
                case = self.cases[idx].copy()
                case['similarity_score'] = float(similarities[idx])
                case['similarity_percent'] = f"{(similarities[idx] * 100):.1f}%"
                results.append(case)
        
        return results

# 全局实例
similarity_engine = SimpleSimilarity()

def init_similarity():
    """初始化相似度引擎"""
    if similarity_engine.load_cases():
        return similarity_engine.build_vectors()
    return False
