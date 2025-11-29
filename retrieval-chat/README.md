# Running the LawAI Streamlit App

## Quick Start

### 1. Activate Virtual Environment
```bash
# On Windows
.\.venv\Scripts\activate

# On macOS/Linux
source .venv/bin/activate
```

### 2. Install Dependencies (if needed)
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit App
```bash
streamlit run retrieval-chat/app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

## Features

- ⚖️ **AI-Powered Legal Assistant** - Ask questions about Indian law
- 📚 **Source Citations** - View the legal documents used to generate answers
- 💡 **Example Questions** - Quick-start with pre-made questions
- 📜 **Chat History** - Keep track of your previous questions
- 🎨 **Modern UI** - Premium, gradient-based design with smooth interactions

## Command-Line Options

```bash
# Run on a specific port
streamlit run retrieval-chat/app.py --server.port 8502

# Disable auto-open browser
streamlit run retrieval-chat/app.py --server.headless true

# Run in dark mode
streamlit run retrieval-chat/app.py --theme.base dark
```

## Environment Variables

Make sure you have the following in your `.env` file:
- `LAWAI_GEMINI_KEY` - Your Google Gemini API key
- `SUPABASE_URL` - Your Supabase project URL
- `SUPABASE_KEY` - Your Supabase API key

## Troubleshooting

### Port Already in Use
If port 8501 is already in use:
```bash
streamlit run retrieval-chat/app.py --server.port 8502
```

### Dependencies Missing
```bash
pip install -r requirements.txt
```

### Can't Find Module
Make sure you're in the project root directory (`c:\Python\LawAI`) when running the command.
