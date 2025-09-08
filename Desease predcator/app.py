import json
from typing import List, Dict, Any

import streamlit as st

try:
    import ollama  # type: ignore
except Exception:  # pragma: no cover
    ollama = None


APP_TITLE = "Disease Predictor Chatbot (Symptoms → Guidance)"


SAFETY_SYSTEM_PROMPT = (
    "You are a cautious, helpful medical triage assistant.\n"
    "Task: Based on user-reported symptoms, provide structured guidance.\n\n"
    "Critical safety rules:\n"
    "- You are NOT a replacement for a clinician. Avoid definitive diagnoses.\n"
    "- If red-flag symptoms or emergencies are present, strongly advise urgent care.\n"
    "- Recommend only generally safe OTC meds, typical doses for adults unless otherwise stated.\n"
    "- Remind about contraindications (allergies, pregnancy, chronic conditions) and interactions.\n"
    "- Encourage hydration, rest, and follow-up with a professional if not improving.\n\n"
    "Output STRICTLY in the following JSON schema (no extra text):\n"
    "{\n"
    "  \"possible_conditions\": [string, ... up to 5],\n"
    "  \"medications\": [\n"
    "    {\n"
    "      \"name\": string,\n"
    "      \"purpose\": string,\n"
    "      \"typical_adult_dose\": string,\n"
    "      \"cautions\": string\n"
    "    }\n"
    "  ],\n"
    "  \"self_care\": [string, ... up to 8],\n"
    "  \"red_flags\": [string, ... up to 8],\n"
    "  \"follow_up_questions\": [string, ... up to 10],\n"
    "  \"disclaimer\": string\n"
    "}"
)


def get_available_models() -> List[str]:
    if ollama is None:
        return []
    try:
        listed = ollama.list()
        names = [m.get("model", "") for m in listed.get("models", []) if m.get("model")]
        return names
    except Exception:
        return []


def call_ollama(messages: List[Dict[str, str]], model_name: str, temperature: float, stream: bool = True):
    if ollama is None:
        raise RuntimeError("The 'ollama' Python package is not available. Please install requirements.")
    try:
        return ollama.chat(
            model=model_name,
            messages=messages,
            options={"temperature": temperature},
            stream=stream,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to reach Ollama model '{model_name}'. Ensure Ollama is running. Error: {exc}")


def render_structured_response(parsed: Dict[str, Any]) -> None:
    possible = parsed.get("possible_conditions") or []
    meds = parsed.get("medications") or []
    care = parsed.get("self_care") or []
    red = parsed.get("red_flags") or []
    questions = parsed.get("follow_up_questions") or []
    disclaimer = parsed.get("disclaimer") or "This is general information and not medical advice."

    if possible:
        st.subheader("Possible conditions (not a diagnosis)")
        for item in possible:
            st.markdown(f"- {item}")

    if meds:
        st.subheader("Medications (OTC) – verify suitability for you")
        for m in meds:
            name = m.get("name", "?")
            purpose = m.get("purpose", "")
            dose = m.get("typical_adult_dose", "")
            cautions = m.get("cautions", "")
            st.markdown(f"- **{name}**: {purpose}\n\n  Dose: {dose}\n\n  Cautions: {cautions}")

    if care:
        st.subheader("Self-care suggestions")
        for c in care:
            st.markdown(f"- {c}")

    if red:
        st.subheader("Red flags – seek urgent care if present")
        for r in red:
            st.markdown(f"- {r}")

    if questions:
        st.subheader("Follow-up questions")
        for q in questions:
            st.markdown(f"- {q}")

    st.info(disclaimer)


def attempt_json_parse(text: str) -> Dict[str, Any]:
    text = text.strip()
    # Try exact JSON first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Fallback: find first/last braces
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
    except Exception:
        pass
    return {}


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🩺", layout="wide")
    st.title(APP_TITLE)
    st.caption("Educational guidance only. Not medical advice.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # list of dicts: {role, content}

    with st.sidebar:
        st.header("Settings")
        models = get_available_models()
        default_model = "mistral" if ("mistral" in models or not models) else models[0]
        model_name = st.selectbox(
            "Model (Ollama)",
            options=models or [default_model],
            index=(models.index(default_model) if models and default_model in models else 0),
            help="Select an installed Ollama model. Example: 'mistral' or 'mistral:instruct'",
        )
        temperature = st.slider("Temperature", 0.0, 1.5, 0.3, 0.1)
        st.markdown("---")
        st.markdown("""
        - This chatbot suggests possibilities and self-care, not definitive diagnoses.
        - For severe symptoms (chest pain, trouble breathing, confusion), call emergency services.
        """)

    # Render chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])  # user messages are free text; assistant may be structured or markdown

    user_input = st.chat_input("Describe your symptoms, onset, duration, and relevant history...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Prepare message list with safety system prompt
        messages = [{"role": "system", "content": SAFETY_SYSTEM_PROMPT}]
        for h in st.session_state.chat_history:
            # Feed only raw text to the model to avoid duplicating any rendered structure
            if h["role"] in ("user", "assistant"):
                messages.append({"role": h["role"], "content": h["content"]})

        with st.chat_message("assistant"):
            stream_placeholder = st.empty()
            collected = ""
            try:
                stream = call_ollama(messages, model_name=model_name, temperature=temperature, stream=True)
                for chunk in stream:
                    delta = chunk.get("message", {}).get("content", "")
                    if not delta:
                        continue
                    collected += delta
                    # Live show raw text while streaming (may be JSON-in-progress)
                    stream_placeholder.markdown(collected)
            except Exception as e:
                st.error(str(e))
                return

            # Try to parse as JSON and render structured UI
            parsed = attempt_json_parse(collected)
            if parsed:
                stream_placeholder.empty()
                render_structured_response(parsed)
                # Store a concise markdown representation for history
                assistant_saved = """
### Possible conditions
{}

### Self-care
{}

### Red flags
{}

### Medications (OTC)
{}

_Disclaimer_: {}
""".format(
                    "\n".join(f"- {c}" for c in parsed.get("possible_conditions", [])),
                    "\n".join(f"- {c}" for c in parsed.get("self_care", [])),
                    "\n".join(f"- {c}" for c in parsed.get("red_flags", [])),
                    "\n".join(
                        f"- {m.get('name', '?')}: {m.get('purpose', '')} (Dose: {m.get('typical_adult_dose', '')})"
                        for m in parsed.get("medications", [])
                    ),
                    parsed.get("disclaimer", "This is general information and not medical advice."),
                )
            else:
                assistant_saved = collected

            st.session_state.chat_history.append({"role": "assistant", "content": assistant_saved})


if __name__ == "__main__":
    main()


