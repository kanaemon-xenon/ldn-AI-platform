from flask import Flask, jsonify

app = Flask(__name__)

@app.route('/test')
def test():
    return jsonify({'message': '测试成功！'})

@app.route('/api/analyze', methods=['POST'])
def analyze():
    return jsonify({'status': 'analyze路由工作正常'})

if __name__ == '__main__':
    print("=== 路由列表 ===")
    for rule in app.url_map.iter_rules():
        print(f"{rule.rule} -> {rule.endpoint}")
    
    app.run(debug=True, host='0.0.0.0', port=5000)