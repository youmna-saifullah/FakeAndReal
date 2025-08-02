from flask import Flask, request, jsonify
import numpy as np
import tensorflow as tf
import json

app = Flask(__name__)

# Load vectorizer
with open('vectorizer.json', 'r') as f:
    data = json.load(f)
vocab = data['vocabulary']
idf = np.array(data['idf'])

# Rebuild TF-IDF Vectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer(vocabulary=vocab)
vectorizer._tfidf.idf_ = idf

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="fake_news_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

@app.route('/predict', methods=['POST'])
def predict():
    text = request.json['text']
    tfidf_vector = vectorizer.transform([text]).toarray().astype(np.float32)
    
    interpreter.set_tensor(input_details[0]['index'], tfidf_vector)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]

    label = "Real" if output > 0.5 else "Fake"
    return jsonify({'label': label, 'confidence': float(output)})

if __name__ == '__main__':
    app.run(debug=True)
