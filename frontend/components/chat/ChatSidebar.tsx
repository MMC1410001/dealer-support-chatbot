'use client';

import type { Session, User } from '@/lib/types';

interface ChatSidebarProps {
  user: User;
  sessions: Session[];
  currentSessionId: string | null;
  onSessionSelect: (sessionId: string) => void;
  onNewChat: () => void;
  onArchiveSession: (sessionId: string) => void;
  onLogout: () => void;
}

export default function ChatSidebar({
  user,
  sessions,
  currentSessionId,
  onSessionSelect,
  onNewChat,
  onArchiveSession,
  onLogout,
}: ChatSidebarProps) {
  const personaDisplay = user.persona === 'internal' ? 'Internal User' : 'Dealer';
  const personaColor = user.persona === 'internal' ? 'bg-green-600' : 'bg-purple-600';

  const formatDate = (dateStr: string) => {
    const date = new Date(dateStr);
    const now = new Date();
    const diff = now.getTime() - date.getTime();
    const hours = diff / (1000 * 60 * 60);

    if (hours < 1) return 'Just now';
    if (hours < 24) return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    if (hours < 48) return 'Yesterday';
    if (hours < 168) return date.toLocaleDateString([], { weekday: 'long' });
    return date.toLocaleDateString([], { month: 'short', day: 'numeric' });
  };

  return (
    <div className="w-80 bg-gray-800 border-r border-gray-700 flex flex-col h-screen">
      <div className="p-4 border-b border-gray-700">
        <div className="bg-gray-700 rounded-lg p-4 mb-4">
          <div className="text-white font-semibold mb-1">
            {user.username.split('@')[0]}
          </div>
          <div className="text-gray-400 text-sm mb-2">{user.username}</div>
          <div className={`${personaColor} text-white text-xs px-3 py-1 rounded-md inline-block`}>
            {personaDisplay}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2">
          <button
            onClick={onNewChat}
            className="px-4 py-2 bg-gradient-to-r from-purple-600 to-purple-700 hover:from-purple-500 hover:to-purple-600 text-white rounded-lg text-sm transition-all"
          >
            New Chat
          </button>
          <button
            onClick={onLogout}
            className="px-4 py-2 bg-gray-700 hover:bg-gray-600 text-white rounded-lg text-sm transition-all"
          >
            Logout
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-4">
        <h3 className="text-white font-semibold mb-3">Chat History</h3>
        {sessions.length === 0 ? (
          <p className="text-gray-500 text-sm">No chat history</p>
        ) : (
          <div className="space-y-2">
            {sessions.map((session) => (
              <div
                key={session.id}
                className={`flex items-center gap-2 p-3 rounded-lg cursor-pointer transition-colors ${
                  currentSessionId === session.id
                    ? 'bg-purple-600/20 border border-purple-500'
                    : 'bg-gray-700 hover:bg-gray-600'
                }`}
              >
                <button
                  onClick={() => onSessionSelect(session.id)}
                  disabled={currentSessionId === session.id}
                  className="flex-1 text-left"
                >
                  <div className="text-white text-sm truncate">
                    {session.title || 'New Chat'}
                  </div>
                  <div className="text-gray-400 text-xs">
                    {formatDate(session.updated_at)} • {session.message_count} messages
                  </div>
                </button>
                <button
                  onClick={() => onArchiveSession(session.id)}
                  className="text-gray-400 hover:text-red-400 text-sm px-2"
                  title="Archive chat"
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
