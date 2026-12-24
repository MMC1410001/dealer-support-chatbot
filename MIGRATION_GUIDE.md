# Migration Guide: Streamlit to Full-Stack Architecture

This document explains how the application was migrated from Streamlit to a production-ready full-stack architecture.

## What Changed

### Architecture
- **Before**: Monolithic Streamlit application
- **After**: Separated FastAPI backend + Next.js frontend

### File Structure
```
Before:
  app/streamlit_app.py (everything in one file)

After:
  /backend (FastAPI REST API)
  /frontend (Next.js UI)
  /src (unchanged business logic)
```

## What Stayed the Same

All business logic remained unchanged:
- `/src/agent` - LangGraph agentic RAG workflow
- `/src/config` - Settings and configuration
- `/src/generation` - LLM service and prompts
- `/src/ingestion` - Document processing and indexing
- `/src/retrieval` - Hybrid search and classification
- `/src/storage` - MongoDB models and session store

The core RAG pipeline is identical. Only the UI layer was replaced.

## Key Benefits

1. **Separation of Concerns**
   - UI code completely separated from business logic
   - API can be consumed by multiple clients (web, mobile, CLI)
   - Easier to test and maintain

2. **Scalability**
   - Backend and frontend can scale independently
   - Can deploy to different infrastructure
   - Better caching and performance options

3. **Modern Tech Stack**
   - Next.js for better SEO and performance
   - TypeScript for type safety
   - Tailwind CSS for faster UI development
   - FastAPI for auto-generated API docs

4. **Developer Experience**
   - Hot reload for both frontend and backend
   - API documentation at `/docs`
   - Type-safe API contracts
   - Better debugging tools

## Feature Parity

All Streamlit features were migrated:

| Feature | Streamlit | Full-Stack | Notes |
|---------|-----------|------------|-------|
| User Login | ✅ | ✅ | Same personas (dealer/internal) |
| Chat Interface | ✅ | ✅ | Improved UI with Tailwind |
| Session Management | ✅ | ✅ | Same MongoDB backend |
| Message History | ✅ | ✅ | Same data structure |
| Citations Display | ✅ | ✅ | Collapsible sources |
| Feedback (👍👎) | ✅ | ✅ | Same rating system |
| Conversation Memory | ✅ | ✅ | Same entity tracking |
| Analytics | ✅ | ✅ | Same token/cost tracking |
| Agentic RAG | ✅ | ✅ | Unchanged LangGraph workflow |

## API Mapping

Here's how Streamlit actions map to API endpoints:

| Streamlit Action | API Endpoint | Method |
|------------------|--------------|--------|
| Login button click | `/api/auth/login` | POST |
| Send message | `/api/chat/query` | POST |
| New chat button | `/api/chat/sessions` | POST |
| Load session | `/api/chat/sessions/{id}/messages` | GET |
| Archive session | `/api/chat/sessions/{id}` | DELETE |
| Feedback button | `/api/feedback/{message_id}` | POST |
| Get sessions | `/api/chat/sessions` | GET |

## Data Flow Comparison

### Streamlit Flow
```
User Input → Streamlit Session State → run_agent() → MongoDB → Display
```

### Full-Stack Flow
```
User Input → Frontend State → API Request → FastAPI Router →
Service Layer → run_agent() → MongoDB → API Response → Frontend Display
```

## Running Both Versions

You can run both versions simultaneously:

### Streamlit (Original)
```bash
streamlit run app/streamlit_app.py
# Available at http://localhost:8501
```

### Full-Stack (New)
```bash
# Terminal 1 - Backend
cd backend
python -m uvicorn app.main:app --reload --port 8000

# Terminal 2 - Frontend
cd frontend
npm run dev
# Available at http://localhost:3000
```

## Migration Checklist

If you're migrating from Streamlit to the full-stack version:

- [ ] Install FastAPI dependencies: `pip install -r backend/requirements.txt`
- [ ] Install Node.js dependencies: `cd frontend && npm install`
- [ ] Copy `.env` to project root (backend uses it)
- [ ] Create `frontend/.env.local` with `NEXT_PUBLIC_API_URL=http://localhost:8000`
- [ ] Start backend: `cd backend && python -m uvicorn app.main:app --reload`
- [ ] Start frontend: `cd frontend && npm run dev`
- [ ] Test login flow
- [ ] Test chat functionality
- [ ] Verify session management works
- [ ] Check feedback system
- [ ] Confirm MongoDB connection
- [ ] Verify Qdrant connection

## Troubleshooting

### "Module not found" errors in backend
- Ensure you're running from project root
- The `backend/app/main.py` adds project root to `sys.path`

### Frontend can't connect to backend
- Check backend is running on port 8000
- Verify `NEXT_PUBLIC_API_URL` in `.env.local`
- Check browser console for CORS errors

### MongoDB errors
- Same `.env` file works for both versions
- Verify `MONGODB_URI` is set correctly

### Qdrant errors
- Same configuration as Streamlit version
- Check `QDRANT_URL` in `.env`

## Future Enhancements

With the new architecture, you can now:
- Add authentication with JWT tokens
- Implement rate limiting
- Add WebSocket support for real-time streaming
- Build mobile apps that use the same API
- Deploy backend and frontend independently
- Add CDN caching for frontend
- Implement API versioning
- Add comprehensive API tests
- Monitor with tools like Prometheus/Grafana

## Questions?

See [README_FULLSTACK.md](README_FULLSTACK.md) for detailed setup instructions.
