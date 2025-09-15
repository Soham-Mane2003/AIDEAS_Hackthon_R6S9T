import streamlit as st
from PIL import Image
import pytesseract
from gtts import gTTS
from textblob import TextBlob
import os
from googletrans import Translator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# --- Context-Aware Feature: Training a simple classifier ---
# This is a small, hard-coded training corpus for demonstration purposes.
corpus = {
    'Medical': [
        "Patient name: John Doe, DOB: 01/01/1980. Diagnosis: Common cold. Prescription: Aspirin. Dosage: 2 tablets every 6 hours.",
        "MRI results indicate no significant findings. Patient is advised to follow up with a specialist. Report ID: MR12345.",
        "Medical history includes a past appendectomy. Allergic to penicillin. No family history of heart disease.",
        "Clinical trial participants must meet specific health criteria. Report on blood pressure and cholesterol levels.",
        "The patient's chart shows recent vaccination records and a list of current medications."
    ],
    'Legal': [
        "This contract, hereinafter referred to as 'the Agreement,' is entered into by and between Party A and Party B. Clause 3.2 outlines the terms of service.",
        "The defendant is charged with two counts of larceny. Case number: 2024-CR-567. A court summons has been issued for the next hearing date.",
        "The last will and testament of the deceased states that all assets shall be distributed equally among the heirs.",
        "A formal complaint was filed with the court, alleging a breach of contract. The plaintiff seeks monetary damages.",
        "The attorney advised their client on the potential for a plea bargain to avoid a trial."
    ],
    'Recipe': [
        "Ingredients: 2 cups of flour, 1 teaspoon of baking powder, 1/2 cup of sugar, and 1 egg. Instructions: Mix dry ingredients. Whisk egg and sugar together. Combine wet and dry mixes.",
        "Step 1: Preheat oven to 350°F. Step 2: Sauté the onions until translucent. Step 3: Add the garlic and spices. Cook for two minutes. Enjoy your meal!",
        "For the cake batter, you will need 3 large eggs, 1 cup of milk, and 1/4 cup of vegetable oil. Bake at 180°C for 45 minutes.",
        "Instructions: Combine the beef and vegetables in a large pot. Simmer for 30 minutes. Garnish with parsley.",
        "Recipe for chocolate chip cookies: Ingredients include butter, brown sugar, vanilla extract, and a pinch of salt."
    ],
    'General': [
        "The quick brown fox jumps over the lazy dog.",
        "Meeting agenda: Review Q3 performance, discuss marketing strategies, and plan for the team building event.",
        "The weather forecast for tomorrow is partly cloudy with a chance of light rain in the evening.",
        "This product is sold at various retail locations. For customer support, please visit our website.",
        "A list of upcoming events for the month of October has been posted on the community board.",
        "Welcome to the annual company picnic! We have food, games, and music for everyone."
    ]
}

# Flatten the corpus for training
texts = [text for sublist in corpus.values() for text in sublist]
labels = [category for category, sublist in corpus.items() for _ in sublist]

# Train the classifier
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(texts)
classifier = LinearSVC()
classifier.fit(X_train, labels)

def get_context(text):
    if not text.strip():
        return "Unknown"
    
    # Use the trained classifier to predict the context
    X_test = vectorizer.transform([text])
    prediction = classifier.predict(X_test)
    return prediction[0]

# --- Helper Functions ---
def extract_text_from_image(image, lang='en'):
    try:
        text = pytesseract.image_to_string(image, lang=lang)
        if not text.strip():
            return None, "No text found in the image."
        return text, None
    except pytesseract.TesseractNotFoundError:
        return None, "Tesseract is not installed or not in your PATH. Please install it."
    except Exception as e:
        return None, f"An error occurred during OCR: {e}"

def analyze_sentiment(text):
    blob = TextBlob(text)
    sentiment_score = blob.sentiment.polarity
    if sentiment_score > 0.1:
        return "Positive "
    elif sentiment_score < -0.1:
        return "Negative "
    else:
        return "Neutral "

def text_to_speech(text, lang='en', filename="output.mp3"):
    try:
        tts = gTTS(text=text, lang=lang)
        tts.save(filename)
        return True, None
    except Exception as e:
        return False, f"An error occurred during TTS conversion: {e}"

def translate_text(text, dest_lang):
    try:
        translator = Translator()
        translated_text = translator.translate(text, dest=dest_lang).text
        return translated_text, None
    except Exception as e:
        return None, f"An error occurred during translation: {e}"

# --- Streamlit UI and Logic ---
st.title("Context-Aware Multilingual Image-to-Speech Assistant 🗣️")
st.write("Upload an image, select the languages, and the app will read the translated text and identify its context.")

# Language Options
language_options = {
    'English': 'en',
    'Marathi': 'mr',
    'Spanish': 'es',
    'French': 'fr',
    'German': 'de',
    'Italian': 'it'
}

input_lang_name = st.selectbox("Select the language of the text in the image:", list(language_options.keys()))
output_lang_name = st.selectbox("Select the language for the audio output:", list(language_options.keys()))

tesseract_lang_codes = {
    'English': 'eng', 'Marathi': 'mar', 'Spanish': 'spa',
    'French': 'fra', 'German': 'deu', 'Italian': 'ita'
}
input_lang_code_ocr = tesseract_lang_codes.get(input_lang_name)
output_lang_code_tts = language_options.get(output_lang_name)

# Image Upload Interface
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp", "tiff"])

if uploaded_file is not None:
    if not any(uploaded_file.type.endswith(ext) for ext in ["jpg", "jpeg", "png", "bmp", "tiff"]):
        st.error("Invalid file type. Please upload a valid image file (JPG, PNG, BMP, or TIFF).")
    else:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image', use_column_width=True)

            with st.spinner('Processing...'):
                extracted_text, ocr_error = extract_text_from_image(image, lang=input_lang_code_ocr)

                if ocr_error:
                    st.error(ocr_error)
                elif extracted_text:
                    st.success("Text successfully extracted!")
                    
                    # Get the context of the extracted text
                    context = get_context(extracted_text)
                    st.subheader("Document Context")
                    st.info(f"The content appears to be a **{context}** document.")
                    
                    st.subheader("Original Text")
                    st.text_area("Read-only", extracted_text, height=100)
                    
                    sentiment = analyze_sentiment(extracted_text)
                    st.subheader("Sentiment Analysis")
                    st.write(f"The text has a **{sentiment}** sentiment.")

                    if input_lang_code_ocr != output_lang_code_tts:
                        translated_text, translate_error = translate_text(extracted_text, output_lang_code_tts)
                        if translate_error:
                            st.error(translate_error)
                            translated_text = extracted_text
                        else:
                            st.subheader("Translated Text")
                            st.text_area("Read-only", translated_text, height=100)
                    else:
                        translated_text = extracted_text

                    tts_success, tts_error = text_to_speech(translated_text, lang=output_lang_code_tts)

                    if tts_success:
                        st.subheader("Listen to the Text")
                        audio_file = open("output.mp3", "rb")
                        audio_bytes = audio_file.read()
                        st.audio(audio_bytes, format="audio/mp3")
                        audio_file.close()
                        os.remove("output.mp3")
                    else:
                        st.error(tts_error)
                else:
                    st.warning("No text could be extracted from the image.")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")