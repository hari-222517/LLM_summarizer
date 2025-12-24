import chainlit as cl
import requests
import os

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8001/summarize/")
COMPARE_URL = os.environ.get("COMPARE_URL", "http://localhost:8001/compare/")

@cl.set_chat_profiles
async def chat_profile():
    return [
        cl.ChatProfile(
            name="Groq",
            markdown_description="Use Groq model for summarization",
            icon="https://picsum.photos/seed/groq/200/200",
        ),
        cl.ChatProfile(
            name="Gemini", 
            markdown_description="Use Gemini model for summarization",
            icon="https://picsum.photos/seed/gemini/200/200",
        ),
        cl.ChatProfile(
            name="Compare Both",
            markdown_description="Compare responses from both Groq and Gemini models side-by-side",
            icon="https://picsum.photos/seed/compare/200/200",
        ),
    ]

@cl.on_chat_start
async def start():
    # Get the selected chat profile (model)
    chat_profile = cl.user_session.get("chat_profile")
    if chat_profile:
        if chat_profile == "Compare Both":
            cl.user_session.set("comparison_mode", True)
            model = "compare"
        else:
            model = "groq" if chat_profile == "Groq" else "gemini"
            cl.user_session.set("selected_model", model)
            cl.user_session.set("comparison_mode", False)
    else:
        cl.user_session.set("selected_model", "groq")  # Default
        cl.user_session.set("comparison_mode", False)
    
    # Determine mode for welcome message
    comparison_mode = cl.user_session.get("comparison_mode", False)
    selected_model = cl.user_session.get("selected_model", "groq")
    
    if comparison_mode:
        mode_text = "Running both models simultaneously to compare their summaries and performance."
    else:
        mode_text = f"Using {selected_model} model for summarization."
    
    await cl.Message(
        content="Welcome to AI Summarizer.\n\n"
                "This tool summarizes text using either Groq or Google Gemini.\n"
                "You can also run both models simultaneously to compare their summaries and performance.\n\n"
                f"{mode_text}\n\n"
                "How can I assist you?",
        actions=[]
    ).send()

@cl.action_callback("compare_models")
async def handle_compare(action):
    cl.user_session.set("comparison_mode", True)
    await cl.Message(content="🔄 **Comparison Mode Enabled**\n\nProvide text or upload a file to see side-by-side analysis from both AI models.").send()

@cl.on_chat_end
async def on_chat_end():
    # Clean up session
    cl.user_session.clear()

@cl.on_settings_update
async def setup_agent(settings):
    # This handles when user changes the chat profile
    chat_profile = cl.user_session.get("chat_profile")
    if chat_profile:
        if chat_profile == "Compare Both":
            cl.user_session.set("comparison_mode", True)
            await cl.Message(content="🔄 **Comparison Mode Enabled**\n\nProvide text or upload a file to see side-by-side analysis from both AI models.").send()
        else:
            model = "groq" if chat_profile == "Groq" else "gemini"
            cl.user_session.set("selected_model", model)
            cl.user_session.set("comparison_mode", False)
            await cl.Message(content=f"✅ **Switched to {model.upper()} Model**\n\nReady for summarization.").send()

@cl.on_message
async def main(message: cl.Message):
    # Check if user has uploaded a file
    files = []
    if message.elements:
        for element in message.elements:
            if element.type == "file":
                files.append(("file", (element.name, element.content, element.mime)))
    
    # Check if we're in comparison mode (user clicked compare button)
    comparison_mode = cl.user_session.get("comparison_mode", False)
    
    if not message.content.strip() and not files:
        await cl.Message(content="Please provide text or upload a file to summarize. Use the dropdown on the left to switch models or click 'Compare Models' to compare both.").send()
        return
    
    try:
        if comparison_mode:
            # Call comparison endpoint
            response = requests.post(COMPARE_URL, data={"text": message.content}, files=files)
            response.raise_for_status()
            data = response.json()
            
            # Create comparison display
            comparison_content = f"""
## 🤖 AI Model Comparison

| **Groq** | **Gemini**
|------------|-------------
{data['groq_summary']} | {data['gemini_summary']}

---

## 📊 Similarity Analysis: {data['similarity_percentage']}%
"""
            
            await cl.Message(content=comparison_content).send()
            
            # Reset comparison mode
            cl.user_session.set("comparison_mode", False)
            
        else:
            # Normal single model summarization
            model = cl.user_session.get("selected_model", "groq")
            data = {"model": model, "text": message.content}
            
            response = requests.post(BACKEND_URL, data=data, files=files)
            response.raise_for_status()
            summary = response.json().get("summary", "No summary found.")
            await cl.Message(content=f"**Summary ({model.upper()})**:\n\n{summary}").send()
            
    except requests.exceptions.RequestException as e:
        await cl.Message(content=f"Error connecting to the backend: {e}").send()
    except Exception as e:
        await cl.Message(content=f"An error occurred: {e}").send()
