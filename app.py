import gradio as gr
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample training data
texts = [
    "Win money now",
    "Free offer just for you",
    "Call me tomorrow",
    "Let us meet for lunch",
    "Congratulations you won a prize",
    "Are we still meeting today?"
]

labels = [1, 1, 0, 0, 1, 0]  # 1 = spam, 0 = not spam

# Train model
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

# Prediction function
def detect_spam(message):
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    return "🚫 Spam Message" if prediction == 1 else "✅ Not Spam"

# Gradio UI
app = gr.Interface(
    fn=detect_spam,
    inputs=gr.Textbox(lines=2, placeholder="Enter a message"),
    outputs="text",
    title="Spam Detector",
    description="Enter a message to check if it is spam or not"
)

if __name__ == "__main__":
    app.launch()