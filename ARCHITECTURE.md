# Full-Stack Architecture Documentation

## Overview

This document describes the production-ready full-stack architecture for the Acme Paints Product Assistant.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Browser                            │
│                     (http://localhost:3000)                     │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         │ HTTP/REST
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                      Next.js Frontend                           │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  React Components (TSX)                                   │  │
│  │  - LoginForm, ChatMessage, ChatInput, ChatSidebar        │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Custom Hooks (TS)                                        │  │
│  │  - useChat (message management)                          │  │
│  │  - useSession (session management)                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  API Client (Axios)                                       │  │
│  │  - authApi, chatApi, feedbackApi                         │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         │ REST API
                         │ (http://localhost:8000/api)
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                     FastAPI Backend                             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  API Routers                                              │  │
│  │  - /api/auth (login, logout)                             │  │
│  │  - /api/chat (query, sessions, messages)                 │  │
│  │  - /api/feedback (submit feedback)                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Services Layer                                           │  │
│  │  - AuthService (user authentication)                     │  │
│  │  - SessionService (session management)                   │  │
│  │  - AgentService (RAG query processing)                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Pydantic Models                                          │  │
│  │  - Request models (validation)                           │  │
│  │  - Response models (serialization)                       │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         │ Python imports
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                  Business Logic Layer (/src)                    │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  LangGraph Agent (Agentic RAG)                           │  │
│  │  - Query classification (rule + semantic)                │  │
│  │  - Intent-based routing                                  │  │
│  │  - Specialized RAG nodes (brand, product, technical)     │  │
│  │  - Confidence evaluation & retry logic                   │  │
│  │  - Citation validation                                   │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Generation (LLM Service)                                │  │
│  │  - Google Gemini integration                             │  │
│  │  - Prompt templates                                      │  │
│  │  - Cost tracking                                         │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Retrieval                                                │  │
│  │  - Hybrid search (semantic + keyword)                    │  │
│  │  - Query classification                                  │  │
│  │  - Reranking                                             │  │
│  └──────────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Storage                                                  │  │
│  │  - MongoDB models (Pydantic)                             │  │
│  │  - Session store interface                               │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────┬──────────────────────────┬────────────────────────┘
             │                          │
             │                          │
┌────────────▼──────────┐    ┌─────────▼────────────┐
│     MongoDB           │    │      Qdrant          │
│  (Sessions, QA pairs, │    │  (Vector embeddings, │
│   analytics, memory)  │    │   semantic search)   │
└───────────────────────┘    └──────────────────────┘
```

## Component Breakdown

### Frontend (Next.js + TypeScript)

**Location**: `/frontend`

**Key Files**:
- `app/page.tsx` - Login page
- `app/chat/page.tsx` - Main chat interface
- `components/auth/LoginForm.tsx` - Login form component
- `components/chat/ChatMessage.tsx` - Message display with feedback
- `components/chat/ChatInput.tsx` - Message input with send button
- `components/chat/ChatSidebar.tsx` - Session list and user info
- `hooks/useChat.ts` - Chat state management
- `hooks/useSession.ts` - Session state management
- `lib/api.ts` - API client (Axios)
- `lib/types.ts` - TypeScript type definitions

**Tech Stack**:
- Next.js 14 (App Router)
- React 18
- TypeScript
- Tailwind CSS
- Axios

**Features**:
- Client-side routing
- Type-safe API calls
- Responsive design
- Real-time message display
- Session management
- Feedback system

### Backend (FastAPI + Python)

**Location**: `/backend`

**Key Files**:
- `app/main.py` - FastAPI application entry point
- `routers/auth.py` - Authentication endpoints
- `routers/chat.py` - Chat endpoints
- `routers/feedback.py` - Feedback endpoints
- `services/auth_service.py` - Authentication logic
- `services/session_service.py` - Session management
- `services/agent_service.py` - RAG agent wrapper
- `models/requests.py` - Request validation models
- `models/responses.py` - Response serialization models

**Tech Stack**:
- FastAPI
- Pydantic v2
- Uvicorn (ASGI server)

**Features**:
- Auto-generated OpenAPI docs at `/docs`
- CORS middleware for frontend
- RESTful API design
- Request/response validation
- Error handling

### Business Logic (Existing Python Modules)

**Location**: `/src` (unchanged)

**Key Modules**:
- `agent/` - LangGraph agentic RAG workflow
- `config/` - Settings and configuration
- `generation/` - LLM service (Gemini)
- `retrieval/` - Hybrid search, classification, reranking
- `storage/` - MongoDB models and session store

**Features**:
- Intent-based query routing
- Specialized RAG nodes
- Conversation memory
- Token & cost tracking
- RBAC (dealer vs internal)

## Data Flow

### 1. User Login
```
User clicks "Dealer Access"
  → Frontend: authApi.login("user@example.com", "dealer")
  → Backend: POST /api/auth/login
  → AuthService.login()
  → MongoDB: get_or_create_user()
  → Response: { user_id, username, persona, session_id }
  → Frontend: Store in localStorage, navigate to /chat
```

### 2. Send Message
```
User types message and clicks Send
  → Frontend: sendMessage(query)
  → Backend: POST /api/chat/query
  → AgentService.process_query()
  → run_agent() (LangGraph)
    → classify_node (HybridQueryClassifier)
    → route_by_intent
    → specialized RAG node (e.g., product_rag)
    → Qdrant: hybrid_search()
    → LLMService: generate_response()
  → MongoDB: store QA pair
  → Response: { response, confidence, citations, message_id }
  → Frontend: Display assistant message with citations
```

### 3. Session Management
```
User clicks "New Chat"
  → Frontend: createSession()
  → Backend: POST /api/chat/sessions
  → SessionService.create_session()
  → MongoDB: insert new session
  → Response: { session_id, ... }
  → Frontend: Update currentSessionId, clear messages
```

### 4. Feedback
```
User clicks thumbs up
  → Frontend: submitFeedback(message_id, "helpful")
  → Backend: POST /api/feedback/{message_id}
  → SessionService.update_feedback()
  → MongoDB: update QA pair with feedback
  → Frontend: Update UI to show checkmark
```

## API Endpoints

### Authentication
- `POST /api/auth/login` - User login
  - Body: `{ username, persona }`
  - Response: `{ user_id, username, persona, session_id }`

- `POST /api/auth/logout` - User logout
  - Response: `{ message }`

### Chat
- `POST /api/chat/query` - Process query
  - Query params: `user_id`, `persona`
  - Body: `{ query, session_id }`
  - Response: `{ response, confidence, citations, message_id, metadata }`

- `GET /api/chat/sessions` - Get user sessions
  - Query params: `user_id`, `limit`
  - Response: `[{ id, title, message_count, ... }]`

- `POST /api/chat/sessions` - Create session
  - Body: `{ user_id, persona }`
  - Response: `{ id, title, ... }`

- `GET /api/chat/sessions/{session_id}/messages` - Get messages
  - Response: `[{ role, content, message_id, citations, metadata }]`

- `DELETE /api/chat/sessions/{session_id}` - Archive session
  - Response: `{ message }`

### Feedback
- `POST /api/feedback/{message_id}` - Submit feedback
  - Body: `{ rating }` (helpful or not_helpful)
  - Response: `{ success, message }`

### Health
- `GET /` - API info
- `GET /health` - Health check

## Database Schema

### MongoDB Collections

**users**
```json
{
  "_id": "user_id",
  "username": "user@example.com",
  "persona": "dealer",
  "created_at": "2024-01-01T00:00:00",
  "last_active": "2024-01-01T00:00:00"
}
```

**sessions**
```json
{
  "_id": "session_id",
  "user_id": "user_id",
  "persona": "dealer",
  "title": "Product inquiry",
  "started_at": "2024-01-01T00:00:00",
  "updated_at": "2024-01-01T00:00:00",
  "is_active": true,
  "message_count": 5,
  "conversation_memory": {
    "current_product": "Calista Ever Clear",
    "product_history": ["Calista Ever Clear"],
    "last_intent": "warranty"
  }
}
```

**messages** (QA pairs)
```json
{
  "_id": "message_id",
  "session_id": "session_id",
  "user_id": "user_id",
  "persona": "dealer",
  "message_index": 0,
  "question": {
    "content": "What is the warranty?",
    "asked_at": "2024-01-01T00:00:00"
  },
  "response": {
    "content": "The warranty is...",
    "generated_at": "2024-01-01T00:00:01"
  },
  "sources": [...],
  "analytics": {
    "query_type": "warranty",
    "confidence": 0.95,
    "tokens": { "prompt": 100, "completion": 50 },
    "cost_usd": 0.001
  },
  "feedback": {
    "rating": "helpful",
    "rated_at": "2024-01-01T00:00:10"
  }
}
```

### Qdrant Collections

**acme_paints_products**
- Vectors: Gemini embeddings (3072 dims)
- Payload: Product metadata, document type, page numbers
- Used for: Semantic + keyword search

## Deployment

### Development
```bash
# Terminal 1 - Backend
cd backend
python -m uvicorn app.main:app --reload --port 8000

# Terminal 2 - Frontend
cd frontend
npm run dev
```

### Production

**Backend** (Gunicorn + Uvicorn workers):
```bash
gunicorn backend.app.main:app \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

**Frontend** (Next.js production build):
```bash
cd frontend
npm run build
npm start
```

Or deploy to Vercel (recommended).

## Security Considerations

1. **CORS**: Configured to allow frontend origin only
2. **Environment Variables**: Sensitive keys in `.env` (not committed)
3. **Input Validation**: Pydantic models validate all inputs
4. **MongoDB**: Connection string secured, no direct DB access from frontend
5. **RBAC**: Persona-based access control enforced at multiple layers

## Performance

- **Backend**: Async/await for non-blocking operations
- **Frontend**: Code splitting with Next.js dynamic imports
- **Database**: Indexed queries in MongoDB
- **Caching**: FastAPI response caching (future enhancement)
- **CDN**: Static assets served via CDN (production)

## Monitoring & Observability

Current logging:
- Backend: Python logging to console
- Frontend: Console.log for errors

Future enhancements:
- Structured logging (JSON)
- Application metrics (Prometheus)
- Error tracking (Sentry)
- Request tracing (OpenTelemetry)

## Cost Optimization

1. **LLM Costs**: Tracked per request in MongoDB
2. **Embedding Costs**: Cached in Qdrant, generated once per document
3. **Database**: MongoDB Atlas free tier sufficient for development
4. **Hosting**: Frontend on Vercel (free), backend on any VPS

## Future Enhancements

1. **Authentication**: JWT tokens, refresh tokens, password reset
2. **Real-time**: WebSocket support for streaming responses
3. **API Versioning**: `/api/v1`, `/api/v2`
4. **Rate Limiting**: Redis-based rate limiting
5. **File Upload**: Allow users to upload PDFs for Q&A
6. **Admin Dashboard**: Analytics, user management
7. **Mobile App**: React Native app using same API
8. **Export**: Export chat history as PDF/JSON
9. **Multi-language**: i18n support
10. **Voice**: Speech-to-text for voice queries
