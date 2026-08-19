"""
Sends an image (chart, figure, photo extracted from the PDF) along with
a question directly to a vision-capable LLM, for questions that need
visual understanding rather than text retrieval.
"""
import base64
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from src.config import GROQ_API_KEY, VISION_MODEL


def _get_vision_llm():
    return ChatGroq(groq_api_key=GROQ_API_KEY, model_name=VISION_MODEL, temperature=0)


def ask_image_question(image_bytes: bytes, question: str, image_ext: str = "png") -> dict:
    """
    Sends an image + question to the vision LLM and returns the answer.
    Falls back to a clear unavailable message if the vision model call fails
    (e.g. model not accessible, image format unsupported), so the pipeline
    doesn't crash on an unanswerable visual question.
    """
    try:
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        llm = _get_vision_llm()

        message = HumanMessage(content=[
            {"type": "text", "text": question},
            {"type": "image_url", "image_url": {"url": f"data:image/{image_ext};base64,{b64_image}"}},
        ])

        result = llm.invoke([message])
        return {"answer": result.content.strip(), "success": True}
    except Exception as e:
        return {
            "answer": f"Vision Q&A unavailable right now ({e}). This typically means the "
                      f"vision model isn't accessible with your current API key/tier.",
            "success": False,
        }
