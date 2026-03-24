mport streamlit as st
import time
from datetime import datetime
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from openai import AzureOpenAI
import os # Add this at the top if it isn't there

# --- AZURE CONFIGURATION ---
AZURE_OPENAI_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT", "https://YOUR-RESOURCE.openai.azure.com/")
AZURE_OPENAI_KEY = os.environ.get("AZURE_OPENAI_KEY", "dummy_key")
AZURE_SEARCH_ENDPOINT = os.environ.get("AZURE_SEARCH_ENDPOINT", "https://YOUR-SEARCH.search.windows.net")
AZURE_SEARCH_KEY = os.environ.get("AZURE_SEARCH_KEY", "dummy_key")
INDEX_NAME = "diss-replies-index"

# --- INIT CLIENTS ---
openai_client = AzureOpenAI(
    api_key=AZURE_OPENAI_KEY, 
    api_version="2023-05-15", 
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)
search_client = SearchClient(AZURE_SEARCH_ENDPOINT, INDEX_NAME, AzureKeyCredential(AZURE_SEARCH_KEY))

def find_similar_tickets(user_query):
    try:
        # Get vector for the search query
        response = openai_client.embeddings.create(input=user_query, model="text-embedding-ada-002")
        query_vector = response.data[0].embedding
        
        # Search Azure AI Search
        results = search_client.search(
            search_text=user_query,
            vector_queries=[{
                "vector": query_vector,
                "k_nearest_neighbors": 4,
                "fields": "vector"
            }],
            top=4
        )
        
        context_text = ""
        has_results = False
        
        for result in results:
            has_results = True
            if str(result.get('id', '')).startswith("DOC-") or "Source:" in result.get('content', ''):
                context_text += f"--- 📄 MANUAL ---\n{result['content']}\n\n"
            else:
                context_text += (
                    f"--- 🔧 PAST TICKET ---\n"
                    f"Diagnosis: {result.get('diagnosis', 'N/A')}\n"
                    f"Resolution: {result.get('resolution', 'N/A')}\n\n"
                )
                
        if not has_results:
            return None, "No similar tickets or manuals found."
            
        return True, context_text
    except Exception as e:
        return None, f"Search Error: {e}"

def generate_transcript():
    transcript = f"TSC Healthcare - Service Diagnostic Log\n"
    transcript += f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    transcript += "="*50 + "\n\n"
    
    for msg in st.session_state.chat_history:
        role = "Technician" if msg["role"] == "user" else "AI Diagnostic Agent"
        transcript += f"[{role}]:\n{msg['content']}\n\n"
        transcript += "-"*50 + "\n\n"
    return transcript

# --- STATE MANAGEMENT ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "kb_context" not in st.session_state:
    st.session_state.kb_context = ""

# --- UI: SIDEBAR ---
st.set_page_config(page_title="Guided Diagnostics", layout="wide")

with st.sidebar:
    st.header("1. Start Diagnostics")
    symptom_in = st.text_input("Symptom Description", placeholder="e.g., LINAC beam failing")
    error_in = st.text_input("Error Code (Optional)", placeholder="e.g., ERR-404")
    
    if st.button("Load Manuals & Start", type="primary"):
        if symptom_in or error_in:
            with st.spinner("Fetching knowledge base..."):
                query = f"{symptom_in} {error_in}".strip()
                success, ctx = find_similar_tickets(query)
                
                st.session_state.kb_context = ctx
                st.session_state.chat_history = []
                
                system_start_prompt = f"""
You are a Guided Diagnostic AI for medical devices.

REFERENCE KNOWLEDGE:
{st.session_state.kb_context}

RULES FOR THIS INTERACTION:
1. Look at the symptom: {query}.
2. State the most likely diagnosis briefly.
3. Give ONLY THE FIRST STEP of the troubleshooting process.
4. STOP. Do not give the whole list. End your message by asking the user to perform the step and report the outcome.
"""
                max_start_retries = 3
                for attempt in range(max_start_retries):
                    try:
                        # Call Azure OpenAI
                        response = openai_client.chat.completions.create(
                            model="gpt-4", # Or your specific Azure deployment name
                            messages=[{"role": "system", "content": system_start_prompt}]
                        )
                        reply = response.choices[0].message.content
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})
                        break 
                    except Exception as e:
                        if "429" in str(e):
                            if attempt < max_start_retries - 1:
                                st.sidebar.warning(f"Rate limit hit. Pausing 10s... (Attempt {attempt+1})")
                                time.sleep(10) 
                            else:
                                st.sidebar.error("⚠️ Quota exhausted. Please wait 1 minute.")
                        else:
                            st.sidebar.error(f"Failed to start: {e}")
                            break
        else:
            st.error("Please enter a symptom.")
            
    if st.session_state.chat_history:
        st.divider()
        st.header("2. Save Records")
        transcript_text = generate_transcript()
        filename = f"TSC_Service_Log_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
        
        st.download_button(
            label="📥 Download Chat Transcript",
            data=transcript_text,
            file_name=filename,
            mime="text/plain"
        )

# --- UI: MAIN CHAT AREA ---
st.title("🩺 Guided Fault Finding Agent (Azure Edition)")

if not st.session_state.chat_history:
    st.info("👈 Enter the symptoms in the sidebar to begin the guided diagnosis.")

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_outcome := st.chat_input("Enter the outcome of the step..."):
    st.chat_message("user").markdown(user_outcome)
    st.session_state.chat_history.append({"role": "user", "content": user_outcome})
    
    with st.chat_message("assistant"):
        with st.spinner("Analyzing outcome..."):
            
            # Reconstruct history for Azure OpenAI
            messages = [{"role": "system", "content": f"You are a Guided Diagnostic AI.\nREFERENCE KNOWLEDGE:\n{st.session_state.kb_context}\n\nTASK: Evaluate the situation. If resolved, conclude. If not, provide ONLY THE NEXT STEP. Wait for the user's outcome."}]
            for msg in st.session_state.chat_history:
                messages.append({"role": msg["role"], "content": msg["content"]})
                
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = openai_client.chat.completions.create(
                        model="gpt-4", # Or your specific Azure deployment name
                        messages=messages
                    )
                    reply = response.choices[0].message.content
                    st.markdown(reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
                    st.rerun() 
                    break 
                except Exception as e:
                    if "429" in str(e):
                        if attempt < max_retries - 1:
                            time.sleep(6) 
                            continue
                        else:
                            st.error("⚠️ Rate limit reached. Wait 1 min and try again.")
                    else:
                        st.error(f"⚠️ Error: {e}")
                        break
