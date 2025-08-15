from flask import Flask, request, render_template
import pickle

# Load model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vect.pkl', 'rb') as f:
    vect = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')  # Make sure your HTML file is in /templates

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form['user_input'].lower()  # lowercase input
    vec_input = vect.transform([user_input])
    pred = model.predict(vec_input)[0]
    result = "Crime article" if pred == 1 else "Non-crime"
    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3000, debug=True)
