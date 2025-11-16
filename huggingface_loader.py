import json
import jieba
import jieba.analyse
from datasets import load_dataset
import os

class HuggingFaceDataLoader:
    def __init__(self):
        self.cases = []
        
    def load_legal_data(self):
        """从多个来源加载法律数据"""
        all_cases = []
        
        # 方法1: 尝试加载中国司法数据集
        print("尝试加载中国司法数据集...")
        cases1 = self._load_chinese_judgment()
        all_cases.extend(cases1)
        print(f"加载 {len(cases1)} 个中国司法案例")
        
        # 方法2: 如果数据不够，加载其他数据集
        if len(all_cases) < 50:
            print("尝试加载LegalBench数据集...")
            cases2 = self._load_legalbench()
            all_cases.extend(cases2)
            print(f"? 加载 {len(cases2)} 个LegalBench案例")
        
        # 方法3: 备用本地数据
        if len(all_cases) < 10:
            print("使用本地备份数据...")
            cases3 = self._load_local_backup()
            all_cases.extend(cases3)
            print(f"加载 {len(cases3)} 个本地备份案例")
            
        return all_cases
    
    def _load_chinese_judgment(self):
        """加载中国司法判决数据集"""
        try:
            # 使用更可靠的数据集
            print("🔍 尝试加载法律数据集...")
            cases = []
        
        # 方法1: 尝试多个可能的数据集
            dataset_names = [
                "lawcompany/Chinese_Law_Cases",  # 更可能存在的数据集
                "lbox/law",  # 备选数据集
            ]
        
            for dataset_name in dataset_names:
                try:
                    print(f"尝试加载数据集: {dataset_name}")
                    dataset = load_dataset(dataset_name, split='train[:50]', trust_remote_code=True)  # 只加载50条测试
                
                    for i, item in enumerate(dataset):
                        # 根据数据集结构提取文本
                        case_text = ""
                        if 'text' in item:
                            case_text = item['text']
                        elif 'content' in item:
                            case_text = item['content']
                        elif 'fact' in item:
                            case_text = item['fact']
                        else:
                        # 尝试获取第一个字符串字段
                            for key, value in item.items():
                                if isinstance(value, str) and len(value) > 100:
                                    case_text = value
                                    break
                    
                        if not case_text or len(case_text) < 50:
                            continue
                        
                        case = {
                            'title': f"案例 {i} - {dataset_name}",
                            'summary': case_text[:200] + '...',
                            'full_text': case_text,
                            'keywords': self._extract_keywords(case_text),
                            'legal_issue': '法律案件',
                            'legal_basis': self._extract_laws(case_text),
                            'value_dimension': self._infer_value_dimension(case_text),
                            'cluster': -1
                        }
                        cases.append(case)
                
                    print(f"✅ 从 {dataset_name} 加载 {len(cases)} 个案例")
                    break  # 成功加载一个数据集就退出
                
                except Exception as e:
                    print(f"⚠️ 数据集 {dataset_name} 加载失败: {e}")
                    continue
                
        # 如果所有数据集都失败，使用本地数据
            if not cases:
                print("📦 所有数据集加载失败，使用本地备份数据")
                cases = self._load_local_backup()
            
            return cases
        
        except Exception as e:
            print(f"❌ 中国司法数据集加载失败: {e}")
            return self._load_local_backup()    
    
    def _load_legalbench(self):
        """加载LegalBench数据集"""
        try:
            dataset = load_dataset("nguha/legalbench", "legal_case_retrieval", split='train[:50]')
            cases = []
            
            for item in dataset:
                query = item.get('query', '')
                document = item.get('document', '')
                
                if query and document:
                    case = {
                        'title': f"LegalBench案例 - {hash(query) % 10000}",
                        'summary': query[:150] + '...',
                        'full_text': document,
                        'keywords': self._extract_keywords(query + ' ' + document),
                        'legal_issue': '法律检索',
                        'legal_basis': ['相关法律'],
                        'value_dimension': '法律适用',
                        'cluster': -1
                    }
                    cases.append(case)
                    
            return cases
            
        except Exception as e:
            print(f"?? LegalBench加载失败: {e}")
            return []
    
    def _load_local_backup(self):
        """本地备份数据"""
        backup_cases = [
            {
                "title": "劳动合同纠纷案例",
                "summary": "员工因公司未足额支付加班费提起劳动仲裁，法院支持员工诉求",
                "full_text": "原告张某诉被告某公司劳动合同纠纷一案。原告主张被告未支付加班费，违反劳动合同法相关规定。法院经审理认为，被告确实存在未足额支付加班费的情形，违反了劳动法关于工作时间与报酬的规定，判决被告支付原告加班费及经济补偿金。",
                "keywords": ["劳动合同", "加班费", "劳动仲裁", "用人单位", "劳动权益"],
                "legal_issue": "劳动争议",
                "legal_basis": ["劳动合同法", "劳动法"],
                "value_dimension": "劳动者权益保护",
                "cluster": -1
            },
            {
                "title": "商品房买卖合同纠纷", 
                "summary": "购房者因开发商延期交房要求解除合同并赔偿损失",
                "full_text": "原告李某购买被告房地产开发公司商品房一套，合同约定交房日期为2022年6月30日。被告逾期交房达90天，原告要求解除合同并赔偿损失。法院认为被告构成根本违约，支持原告诉求，判决解除合同并返还购房款及利息。",
                "keywords": ["商品房买卖", "延期交房", "合同解除", "违约责任", "消费者权益"],
                "legal_issue": "合同纠纷",
                "legal_basis": ["合同法", "消费者权益保护法"], 
                "value_dimension": "诚实信用",
                "cluster": -1
            },
            {
                "title": "交通事故人身损害赔偿",
                "summary": "机动车与行人碰撞，法院判定机动车全责并赔偿",
                "full_text": "被告驾驶小型客车与行人原告王某发生碰撞，造成原告受伤。交警部门认定被告负事故全部责任。原告诉请医疗费、误工费、护理费等损失。法院根据侵权责任法相关规定，支持原告的赔偿请求，判决被告赔偿各项损失共计15万元。",
                "keywords": ["交通事故", "损害赔偿", "机动车责任", "行人保护", "人身损害"],
                "legal_issue": "侵权责任", 
                "legal_basis": ["侵权责任法", "道路交通安全法"],
                "value_dimension": "人身安全保护",
                "cluster": -1
            }
        ]
        return backup_cases
    
    def _extract_keywords(self, text, top_k=8):
        """提取关键词"""
        if not text:
            return []
        try:
            # 添加法律专业词典
            jieba.add_word('社会主义核心价值观')
            jieba.add_word('公序良俗')
            jieba.add_word('诚实信用')
            jieba.add_word('公平原则')
            jieba.add_word('正当程序')
            
            keywords = jieba.analyse.extract_tags(text, topK=top_k)
            return keywords
        except:
            return []
    
    def _extract_laws(self, text):
        """从文本中提取法律依据"""
        law_keywords = ['法', '条例', '规定', '解释', '公约']
        laws = []
        for keyword in law_keywords:
            if keyword in text:
                laws.append(f"相关{keyword}")
        return laws if laws else ['法律法规']
    
    def _infer_value_dimension(self, accusation):
        """推断价值维度"""
        value_mapping = {
            '合同': '诚实信用', '劳动': '劳动者权益', '侵权': '权益保护',
            '婚姻': '家庭伦理', '财产': '财产权保护', '人身': '人格尊严', 
            '交通': '公共安全', '消费': '消费者权益', '环境': '生态保护',
            '贪污': '廉洁公正', '受贿': '廉洁公正', '诈骗': '诚实信用'
        }
        
        if not accusation:
            return "法律适用"
            
        for key, value in value_mapping.items():
            if key in str(accusation):
                return value
        return "法律适用"

def initialize_huggingface_data():
    """初始化HuggingFace数据"""
    loader = HuggingFaceDataLoader()
    cases = loader.load_legal_data()
    
    # 保存到数据库文件
    database = {
        'version': '2.0',
        'source': 'huggingface + local',
        'total_cases': len(cases),
        'cases': cases
    }
    
    with open('case_database.json', 'w', encoding='utf-8') as f:
        json.dump(database, f, ensure_ascii=False, indent=2)
    
    print(f"成功保存 {len(cases)} 个案例到数据库")
    return cases