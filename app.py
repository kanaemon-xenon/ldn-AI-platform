import os
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
import requests
import json
import jieba  
import jieba.analyse
from simple_similarity import init_similarity, similarity_engine
from real_data_loader import initialize_real_data

load_dotenv()

app = Flask(__name__)

# 初始化标志
similarity_initialized = False

print("🔄 启动法律AI分析平台...")

# 初始化真实数据
print("📚 加载真实案例数据...")
data_loaded = initialize_real_data()

# 初始化相似度系统
print("🔧 初始化相似度计算引擎...")
similarity_initialized = init_similarity()

if similarity_initialized:
    print("🎉 系统初始化完成！")
else:
    print("⚠️ 系统初始化失败，使用基础模式")

try:
    from huggingface_loader import initialize_huggingface_data
    from hybrid_similarity import initialize_similarity_system, similarity_calculator
    
    # 在应用启动时初始化
    print("启动增强版法律AI分析平台...")
    
    # 初始化数据
    print("加载HuggingFace法律数据...")
    initialize_huggingface_data()
    
    # 初始化相似度系统
    print("🔧 初始化相似度计算引擎...")
    similarity_initialized = initialize_similarity_system()
    
    if similarity_initialized:
        print("系统初始化完成！")
    else:
        print("相似度系统初始化失败，使用基础模式")
        
except ImportError as e:
    print(f"模块导入失败: {e}")
    print("使用基础功能模式")
    similarity_initialized = False

def find_similar_cases(judgment_text, top_n=3):
    """查找相似案例"""
    if similarity_initialized:
        try:
            return similarity_engine.find_similar(judgment_text, top_n)
        except Exception as e:
            print(f"相似度计算错误: {e}")
            return _fallback_similar_cases(judgment_text, top_n)
    else:
        return _fallback_similar_cases(judgment_text, top_n)

def _fallback_similar_cases(judgment_text, top_n):
    """回退的相似案例查找"""
    try:
        with open('case_database.json', 'r', encoding='utf-8') as f:
            database = json.load(f)
        return database.get('cases', [])[:top_n]
    except:
        return []    
    
    # 从判决书中提取关键词
    user_keywords = extract_keywords(judgment_text)
    
    # 计算每个案例的匹配分数
    scored_cases = []
    for case in database['cases']:
        score = calculate_match_score(user_keywords, case)
        scored_cases.append((score, case))
    
    # 按分数排序并返回前N个
    scored_cases.sort(key=lambda x: x[0], reverse=True)
    return [case for score, case in scored_cases[:top_n] if score > 0]

def extract_keywords(text, top_k=10):
    """
    使用jieba提取关键词
    """
    
    jieba.add_word('社会主义核心价值观')
    jieba.add_word('公序良俗')
    jieba.add_word('诚实信用')
    jieba.add_word('价值平衡')
    jieba.add_word('利益衡量')

    keywords = jieba.analyse.extract_tags(text, topK=top_k)
    return set(keywords)

def calculate_match_score(user_keywords, case):
    """
    计算用户文本与案例的匹配分数
    """
    score = 0
    
    # 关键词匹配
    case_keywords = set(case['keywords'])
    keyword_overlap = len(user_keywords & case_keywords)
    score += keyword_overlap * 2
    
    # 法律依据匹配（如果用户文本中包含相关法条）
    for law in case['legal_basis']:
        if law.split('第')[0] in user_keywords:  # 匹配法律名称
            score += 1
    
    return score

def extract_argument_focus(judgment_text):
    """提取判决书中的核心争议点"""
    prompt = f"""
请从以下判决书中提取3-5个最值得商谈的核心争议点：
{judgment_text[:2000]}
要求：
1.每个争议点用一句话概括，不超过六十个字。
2.争议点应聚焦于法律适用、事实认定或价值判定等方面
3.指明正义涉及的价值冲突（如自由vs安全、效率vs公平）
4.格式：返回纯文本，每个争议点以“-”开头
"""
    
def calculate_legal_validity(moral_score, social_score):
    """基于拉德布鲁赫公式与阿列克西双重本性理论的算法"""
    moral_threshold = 0.2
    if moral_score < moral_threshold:
        return 0.00, "极端不法非法"
    else:
        final_score = 0.3 * moral_score + 0.7 * social_score
        return final_score, "法效力加权计算"

def rule_based_value_analysis(judgment_text):
    """规则引擎快速分析"""
    return analyze_value_sensitivity(judgment_text)

def analyze_value_sensitivity(judgment_text):
    """
    分析判决书的价值敏感性（原道德正确性）
    关注价值论证的深度，而非结论的对错
    """
    argument_indicators = {
        '社会主义核心价值观': 0.25,
        '公序良俗': 0.20,
        '诚实信用': 0.15,
        '公平原则': 0.15,

        '利益衡量': 0.10,
        '价值平衡': 0.10,
        '社会公共利益': 0.10,
        '权利冲突': 0.10,

        '符合': 0.05,
        '不符合': 0.05,
        '违背': 0.05,
        '遵循': 0.05,
        '违反': 0.05,
        '正当性': 0.05,
        '合理性': 0.05
    }
    score = 0.0
    found_indicators = []
    for indicator, weight in argument_indicators.items():
        if indicator in judgment_text:
            score += weight
            found_indicators.append(indicator)
        
        #惩罚纯法条引用（缺乏价值论证）
    law_keywords = ['根据《', '依据《', '依照《', '第条规定']
    law_count = sum(1 for keyword in law_keywords if keyword in judgment_text)
    if law_count >5 and len(found_indicators) < 2:
        score *= 0.7
        
    final_score = min(1.0, max(0.0, score))
    return {
            'value_sensitivity_score': final_score,
            'found_indicators': found_indicators,
            'reasoning': f"发现{len(found_indicators)}个价值论证指标" if found_indicators else "价值论证较为缺乏"
        }

def ai_semantic_analysis(judgment_text):
    """AI深度语义分析 - 真正的价值论证深度评估"""
    
    prompt = f"""
作为法理学专家（精通哈贝马斯、阿列克西、拉德布鲁赫理论），请深度分析以下判决书的价值论证质量：

【判决书片段】
{judgment_text[:3000]}

【分析维度】
请从以下方面评估价值论证的深度：
1. **价值自觉性**：法官是否主动进行价值判断与论证（而非机械适用法条）
2. **论证系统性**：是否构建完整的价值推理链条（前提→推理→结论）
3. **冲突处理**：是否妥善处理不同价值原则之间的张力
4. **商谈开放性**：论证是否为不同立场留出了对话空间

【评分标准】
- 0.9-1.0：体现"内在超越"特征，系统性价值论证，展现法哲学思维
- 0.7-0.9：深度价值权衡，论证充分，处理价值冲突
- 0.5-0.7：有明确价值论证但深度一般
- 0.3-0.5：提及价值概念但论证简略
- 0.1-0.3：价值论证薄弱，主要依赖法条
- 0.0-0.1：几乎无价值论证，纯技术性裁判

请直接返回0-1之间的分数，保留两位小数。不要任何解释。
"""
    
    try:
        api_key = os.getenv('DEEPSEEK_API_KEY')
        if not api_key:
            print("⚠️  API密钥未配置，使用规则引擎分数")
            return 0.5  # 默认中等分数
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,  # 更低随机性，保证评分一致性
            "max_tokens": 50     # 只需要返回一个数字
        }
        
        response = requests.post(
            "https://api.deepseek.com/chat/completions",
            headers=headers,
            json=payload,
            timeout=15  # 更短超时，快速响应
        )
        
        if response.status_code == 200:
            result = response.json()
            ai_score_text = result['choices'][0]['message']['content'].strip()
            # 提取数字
            try:
                ai_score = float(ai_score_text)
                print(f"🎯 AI语义分析分数: {ai_score}")
                return max(0.0, min(1.0, ai_score))  # 确保在0-1范围内
            except ValueError:
                print(f"⚠️  AI返回格式异常: {ai_score_text}")
                return 0.5
        else:
            print(f"⚠️  AI分析API调用失败: {response.status_code}")
            return 0.5  # API失败时使用中等分数
            
    except Exception as e:
        print(f"⚠️  AI分析异常: {str(e)}")
        return 0.5

def analyze_value_sensitivity_hybrid(judgment_text):
    """双层架构价值分析 - 规则引擎 + AI语义理解"""
    
    print("🔍 启动双层价值分析...")
    
    # 第一层：规则引擎快速筛查
    rule_result = rule_based_value_analysis(judgment_text)
    rule_score = rule_result['value_sensitivity_score']
    found_indicators = rule_result.get('found_indicators', [])
    
    print(f"📊 规则引擎分数: {rule_score:.2f}")
    print(f"📝 发现指标: {found_indicators}")
    
    # 智能路由决策
    if rule_score < 0.2:
        # 低价值敏感性：信任规则引擎，不调用AI
        print("🚫 规则明确-低价值，跳过AI分析")
        final_score = rule_score
        method = "rule_low_confidence"
        
    elif rule_score > 0.8:
        # 高价值敏感性：信任规则引擎，轻微增强
        print("✅ 规则明确-高价值，轻微增强")
        final_score = min(1.0, rule_score * 1.1)  # 轻微增强
        method = "rule_high_enhanced"
        
    else:
        # 模糊区间(0.2-0.8)：启动AI深度分析
        print("🔄 模糊区间，启动AI语义分析...")
        ai_score = ai_semantic_analysis(judgment_text)
        
        # 智能融合：AI权重基于规则分数的不确定性
        uncertainty = abs(rule_score - 0.5)  # 离0.5越远，不确定性越低
        ai_weight = 0.3 + (0.4 * uncertainty)  # AI权重在0.3-0.7之间动态调整
        
        final_score = (rule_score * (1 - ai_weight)) + (ai_score * ai_weight)
        method = f"hybrid_ai_dynamic(weight:{ai_weight:.2f})"
    
    print(f"🎯 最终分数: {final_score:.2f} [{method}]")
    
    return {
        'value_sensitivity_score': final_score,
        'analysis_method': method,
        'found_indicators': found_indicators,
        'rule_engine_score': rule_score,
        'is_ai_enhanced': 'ai_semantic' in method
    }

def generate_AI_analysis(judgment_text, questionnaire_answers, moral_score, social_score, final_score):
   
    if not judgment_text.strip() and not any(questionnaire_answers.values()):
        prompt = """
你是一名法理学教授。请为“法律双重本性分析平台”编写一份理论指南，简要说明：
1. 罗伯特·阿列克西“双重本性论”的核心内容
2. “价值敏感性”与“社会实效性”如何操作化衡量
3. 系统如何通过这两个维度评估法律效力
要求：通俗易懂，面向法学本科生，500字以内。
"""
    
    else:
        prompt = f"""
你是一名法理学专家兼法律论证分析师（精通robert alexy，gustav radbruch，jurgen habermas，拉伦茨，德沃金，凯尔森等）请根据以下判决书及其分析结果，生成一段300字左右的结构化法律论证分析报告：
【判决书输入】
{json.dumps(questionnaire_answers, indent=2, ensure_ascii=False)}
【初步法哲学分析】
-价值敏感性分析分数：{moral_score:.2f}
-社会实效性分析分数：{social_score:.2f}
-最终法效力评估：{final_score:.2f}
【你的任务】
请生成一份**论证分析报告**。内容包含以下部分：
1.**核心价值主张**：提取判决书中的主要价值立场
2.**论证逻辑图谱**：分析价值推理的关键步骤
3.**潜在商谈焦点**：提出三个值得进一步辩论的争议点
4.**多元视角模拟**：如果站在原告/被告/社会公众的立场，会如何质疑或补充该论证？
要求：论述严谨，使用法学术语，并适当引用“内在超越”“正确性宣称”等哈贝马斯等现代政治哲学家的概念。用清晰的标记区分各部分，避免简单评价，专注于呈现论证结构。
输出：直接返回报告正文，不要额外说明。
"""
    #调用API并返回结果
    try:
        api_key = os.getenv('DEEPSEEK_API_KEY')
        if not api_key:
            return "错误！API密钥未配置..."
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 2048
        }
        response = requests.post(
            "https://api.deepseek.com/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            return f"API调用失败：{response.status_code}"
    except Exception as e:
        return f"生成分析时出错：{str(e)}"

def calculate_social_efficacy(answers):
    """
    基于问卷答案计算社会实效性分数
    """
    score = 0.5  # 基准分
    
    # 上诉情况（上诉可能意味着初始认同度不高）
    if answers.get('has_appeal') == '是':
        score -= 0.15
    
    # 执行状况
    enforcement = answers.get('enforcement_status', '顺利')
    if enforcement == '顺利':
        score += 0.25
    elif enforcement == '部分':
        score += 0.1
    elif enforcement == '困难':
        score -= 0.2
    
    # 社会舆论
    public_opinion = answers.get('public_opinion', '支持')
    if public_opinion == '支持':
        score += 0.2
    elif public_opinion == '反对':
        score -= 0.15
    # 中立不变
    
    # 案例影响力
    influence = answers.get('case_influence', '中')
    if influence == '高':
        score += 0.2
    elif influence == '低':
        score -= 0.1
    
    return max(0.0, min(1.0, score))  # 确保在0-1范围内

@app.route('/test')
def test_route():
    return jsonify({'status': 'test success!', 'message': '后端服务正常运行'})

@app.route('/api/test', methods=['GET', 'POST'])
def test_api():
    return jsonify({'api_status': 'OK', 'message': 'API路由正常工作'})

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def analyze_judgment():
    try:
        print("=== 开始分析流程 ===")
        print("===收到请求===")
        print("请求头：", request.headers)
        print("请求内容类型：", request.content_type)
        if not request.is_json:
            return jsonify({'success': False, 'error': '请求必须是JSON格式'})

        data = request.json
        print("解析的JSON数据：", data)
        if not data or 'judgment_text' not in data:
            return jsonify({'success': False, 'error':'缺少judgment_text字段'})

        judgment_text = data.get('judgment_text', '')
        questionnaire_answers = data.get('answers', {})

        # 使用双层架构分析
        value_analysis = analyze_value_sensitivity_hybrid(judgment_text)  
        moral_score = value_analysis['value_sensitivity_score']
        
        # 现实维度分数
        social_score = calculate_social_efficacy(questionnaire_answers)

        # 计算最终法律效力
        final_score, reasoning = calculate_legal_validity(moral_score, social_score)
        
        # AI论证报告
        ai_analysis = generate_AI_analysis(judgment_text=judgment_text, questionnaire_answers=questionnaire_answers, moral_score=moral_score, social_score=social_score, final_score=final_score)
        
        similar_cases = find_similar_cases(judgment_text)
        
        print(f"moral_score: {moral_score}")
        print(f"social_score: {social_score}")
        print(f"final_score: {final_score}")

        response_data ={
            'success': True,
            'moral_correctness': float(moral_score),
            'social_efficacy': float(social_score),
            'final_score': float(final_score),
            'reasoning': reasoning,
            'ai_analysis': ai_analysis, 
            'found_indicators': value_analysis.get('found_indicators', []),
            'analysis_method': value_analysis.get('analysis_method', 'unknown'), 
            'is_ai_enhanced': value_analysis.get('is_ai_enhanced', False), 
            'similar_cases': similar_cases
        }

        print("=== 返回数据 ===")
        print(json.dumps(response_data, indent=2, ensure_ascii=False))
        return jsonify(response_data)
            
    except Exception as e:
        print(f"???分析过程出错：{str(e)}")
        return jsonify({'success': False, 'error': str(e)})

print("=== 注册的路由列表 ===")
for rule in app.url_map.iter_rules():
    print(f"{rule.endpoint}: {rule.rule} {list(rule.methods)}")
print("=====================")

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
