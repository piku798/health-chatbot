# Disease Predictor Chatbot (Streamlit + Ollama Mistral)

A local privacy-friendly symptom guidance chatbot. It sends your prompts to your local Ollama model (e.g., Mistral) and renders structured suggestions: possible conditions, OTC meds, self-care, red flags, and follow-up questions.

Important: This app provides educational information only and is not medical advice.

## Prerequisites
- Windows, macOS, or Linux
- Python 3.9+
- Ollama installed and running ("ollama serve" auto-runs in background on first use)
- A Mistral model pulled, e.g.:

```bash
ollama pull mistral
```

## Install
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

If your model has a different name (e.g., `mistral:instruct`), choose it in the sidebar.

## Notes
- No cloud calls; all model inference happens via your local Ollama server.
- The assistant uses a safety system prompt and requests a strict JSON output, which is then rendered in sections. If parsing fails, the raw model output is shown.
- Always consult a clinician for diagnosis, treatment, or emergencies.

