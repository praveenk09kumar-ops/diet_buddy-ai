import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="DietBuddy AI", page_icon="🥗")
st.title("🥗 DietBuddy - AI Diet Advisor")
st.caption("Educational nutrition & meal planning assistant powered by NLP (TF-IDF & Cosine Similarity)")

@st.cache_data
def load_knowledge_base(filename):
    with open(filename, "r", encoding="utf-8") as f:
        text = f.read()

    raw_sections = re.split(r"={5,}\s*SECTION\s*\d+\s*/\s*\d+\s*={5,}", text)
    
    parsed_sections = []
    search_corpus = []

    for sec in raw_sections[1:]:
        sec = sec.strip()
        if not sec:
            continue
        
        lines = [line.strip() for line in sec.splitlines() if line.strip()]
        title = lines[0] if lines else "Nutrition Advice"
        
        profile_match = re.search(r"Food profile\s*(.*?)\s*Planning scenario", sec, re.DOTALL)
        scenario_match = re.search(r"Planning scenario\s*(.*?)\s*Planning principle", sec, re.DOTALL)
        check_match = re.search(r"Maintenance check\s*(.*)", sec, re.DOTALL)

        profile = profile_match.group(1).strip() if profile_match else ""
        scenario = scenario_match.group(1).strip() if scenario_match else ""
        check = check_match.group(1).strip() if check_match else ""

        parsed_sections.append({
            "title": title,
            "profile": profile,
            "scenario": scenario,
            "check": check
        })
        
        weighted_text = f"{title} {title} {title} {profile} {scenario}"
        search_corpus.append(weighted_text)

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(search_corpus)
    return parsed_sections, vectorizer, tfidf_matrix

sections, vectorizer, tfidf_matrix = load_knowledge_base("Diet_Advising.txt")

def get_diet_advice(user_query):
    query_vec = vectorizer.transform([user_query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best_idx = scores.argmax()
    best_score = scores[best_idx]

    if best_score < 0.08:
        return (
            "I couldn't find a specific match in my knowledge base. "
            "Try asking about a food (like **rice, chapati, oats, millets, idli, dosa, lentils, chickpeas, tofu, almonds**) "
            "and a scenario (like **school day, sports day, packed lunch, quick preparation, or South Indian meals**)!"
        )

    match = sections[best_idx]
    response = f"### 🍽️ {match['title']}\n\n"
    if match["profile"]:
        response += f"**Food Profile & Pairings:**\n{match['profile']}\n\n"
    if match["scenario"]:
        response += f"**Meal Planning Guidance:**\n{match['scenario']}\n\n"
    if match["check"]:
        response += f"**Maintenance Check:**\n{match['check']}\n\n"
    response += "*Note: Educational reference only—check for individual food allergies and consult a qualified dietitian for medical advice.*"
    return response

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I am **DietBuddy**. Ask me for meal planning ideas! For example: *'Idli for school day'*, *'Oats for sports day'*, or *'Chickpeas for packed lunch'*."
        }
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask about a food or meal scenario (e.g., Dosa for breakfast)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    reply = get_diet_advice(prompt)
    with st.chat_message("assistant"):
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
