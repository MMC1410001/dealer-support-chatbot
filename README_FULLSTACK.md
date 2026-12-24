# Acme Paints Product Assistant - Full-Stack Application

A production-ready RAG chatbot for Acme Paints product knowledge, built with FastAPI backend and Next.js frontend.

## Architecture

```
┌─────────────────┐         ┌─────────────────┐         ┌─────────────────┐
│                 │         │                 │         │                 │
│  Next.js        │◄────────┤  FastAPI        │◄────────┤  LangGraph      │
│  Frontend       │  REST   │  Backend        │         │  Agent          │
│                 │         │                 │         │                 │
└─────────────────┘         └─────────────────┘         └─────────────────┘
                                     │                           │
                                     ▼                           ▼
                            ┌─────────────────┐         ┌─────────────────┐
                            │                 │         │                 │
                            │  MongoDB        │         │  Qdrant         │
                            │  (Sessions)     │         │  (Vectors)      │
                            │                 │         │                 │
                            └─────────────────┘         └─────────────────┘
```

## Project Structure

```
/backend
  /app
    main.py              # FastAPI application
  /routers
    auth.py              # Authentication endpoints
    chat.py              # Chat endpoints
    feedback.py          # Feedback endpoints
  /services
    agent_service.py     # LangGraph agent wrapper
    session_service.py   # Session management
    auth_service.py      # Auth logic
  /models
    requests.py          # Pydantic request models
    responses.py         # Pydantic response models
  requirements.txt       # Backend dependencies

/frontend
  /app
    layout.tsx           # Root layout
    page.tsx             # Login page
    /chat
      page.tsx           # Chat interface
  /components
    /auth
      LoginForm.tsx      # Login component
    /chat
      ChatMessage.tsx    # Message display
      ChatInput.tsx      # Input component
      ChatSidebar.tsx    # Session sidebar
  /lib
    api.ts               # API client
    types.ts             # TypeScript types
  /hooks
    useChat.ts           # Chat management hook
    useSession.ts        # Session management hook
  package.json

/src                     # Existing Python business logic (unchanged)
  /agent                 # LangGraph agentic RAG
  /config                # Settings
  /generation            # LLM service
  /retrieval             # Hybrid search
  /storage               # MongoDB models
```

## Features

- **Separation of Concerns**: Clean separation between UI (Next.js) and business logic (FastAPI)
- **RESTful API**: Well-structured API endpoints for all functionality
- **Agentic RAG**: LangGraph-based intelligent query routing and processing
- **Session Management**: MongoDB-backed chat sessions with full history
- **User Authentication**: Dealer vs Internal access with RBAC
- **Conversation Memory**: Entity tracking for contextual follow-up questions
- **Feedback System**: Thumbs up/down for response quality tracking
- **Cost Tracking**: Token usage and cost analytics for all LLM operations

## Tech Stack

### Backend
- FastAPI - Modern Python web framework
- Pydantic - Data validation and serialization
- LangGraph - Agentic workflow orchestration
- Qdrant - Vector database for semantic search
- MongoDB - Session and analytics storage
- Google Gemini - Embeddings and generation

### Frontend
- Next.js 14 - React framework with App Router
- TypeScript - Type-safe development
- Tailwind CSS - Utility-first styling
- Axios - HTTP client

## Prerequisites

- Python 3.10+
- Node.js 18+
- MongoDB instance (local or Atlas)
- Qdrant instance (local or cloud)
- Google API Key (for Gemini)

## Setup Instructions

### 1. Clone and Setup Environment

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Backend Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install all dependencies (includes existing + FastAPI)
pip install -r requirements.txt
pip install -r backend/requirements.txt

# Copy environment file
cp .env.example .env

# Edit .env with your credentials
# GOOGLE_API_KEY=your_key
# MONGODB_URI=your_mongodb_uri
# QDRANT_URL=your_qdrant_url
```

### 3. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Copy environment file
cp .env.local.example .env.local

# Edit .env.local
# NEXT_PUBLIC_API_URL=http://localhost:8000
```

### 4. Initialize Database (First Time Only)

If you haven't ingested documents yet:

```bash
# From project root
./scripts/build_embeddings.sh /path/to/pdfs
```

## Running the Application

### Start Backend

```bash
# From project root, with venv activated
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Backend will be available at: http://localhost:8000
API docs available at: http://localhost:8000/docs

### Start Frontend

```bash
# In a new terminal
cd frontend
npm run dev
```

Frontend will be available at: http://localhost:3000

### Development Workflow

1. Open http://localhost:3000 in your browser
2. Select "Dealer Access" or "Internal Access"
3. Start chatting with the assistant
4. View API logs in backend terminal
5. View UI logs in frontend terminal

## API Endpoints

### Authentication
- `POST /api/auth/login` - Login with persona
- `POST /api/auth/logout` - Logout

### Chat
- `POST /api/chat/query` - Process a query through the agent
- `GET /api/chat/sessions` - Get user's chat sessions
- `POST /api/chat/sessions` - Create new session
- `GET /api/chat/sessions/{session_id}/messages` - Get session messages
- `DELETE /api/chat/sessions/{session_id}` - Archive session

### Feedback
- `POST /api/feedback/{message_id}` - Submit feedback (helpful/not_helpful)

### Health
- `GET /` - API info
- `GET /health` - Health check

## Testing

### Test Backend

```bash
# From project root
cd backend
pytest
```

### Test Frontend

```bash
cd frontend
npm test
```

### Manual Testing

1. Start both backend and frontend
2. Test login flow (dealer and internal)
3. Test chat functionality
4. Test session management (new chat, load chat, archive)
5. Test feedback submission
6. Verify citations display
7. Check responsive design

## Production Deployment

### Backend Deployment

```bash
# Install production dependencies
pip install -r requirements-prod.txt

# Run with gunicorn
gunicorn backend.app.main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

### Frontend Deployment

```bash
cd frontend
npm run build
npm start
```

Or deploy to Vercel:
```bash
vercel deploy
```

## Environment Variables

### Backend (.env)
```
GOOGLE_API_KEY=your_gemini_api_key
QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_key
QDRANT_COLLECTION_NAME=acme_paints_products
MONGODB_URI=your_mongodb_uri
MONGODB_DB=acme_paints
```

### Frontend (.env.local)
```
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Troubleshooting

### Backend Issues

**Import Errors**
- Ensure you're running from project root with proper PYTHONPATH
- The backend main.py adds project root to sys.path automatically

**MongoDB Connection**
- Verify MONGODB_URI in .env
- Check MongoDB is running and accessible

**Qdrant Connection**
- Verify QDRANT_URL in .env
- Check Qdrant is running and accessible

### Frontend Issues

**API Connection Errors**
- Ensure backend is running on http://localhost:8000
- Check NEXT_PUBLIC_API_URL in .env.local
- Verify CORS is configured correctly in backend

**Build Errors**
- Delete node_modules and package-lock.json
- Run `npm install` again

## Migration from Streamlit

The original Streamlit app has been preserved in `app/streamlit_app.py`. All business logic remains unchanged in the `/src` directory. The new architecture simply wraps this logic with:

- **Backend**: FastAPI REST API
- **Frontend**: Next.js React UI

To run the old Streamlit app:
```bash
streamlit run app/streamlit_app.py
```

## Contributing

1. Keep backend and frontend code separate
2. Use Pydantic models for all API data
3. Follow TypeScript best practices in frontend
4. Add tests for new features
5. Update documentation

## License

Proprietary - Acme Paints
