'use client';

import { useState, useEffect, useRef } from 'react';
import { useRouter } from 'next/navigation';
import ChatSidebar from '@/components/chat/ChatSidebar';
import ChatMessage from '@/components/chat/ChatMessage';
import ChatInput from '@/components/chat/ChatInput';
import { useChat } from '@/hooks/useChat';
import { useSession } from '@/hooks/useSession';
import { authApi } from '@/lib/api';
import type { User } from '@/lib/types';

export default function ChatPage() {
  const router = useRouter();
  const [user, setUser] = useState<User | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const {
    sessions,
    currentSessionId,
    setCurrentSessionId,
    createSession,
    archiveSession,
    loadSessions,
  } = useSession(user?.user_id || '', user?.persona || '');

  const { messages, isLoading, sendMessage, loadMessages, clearMessages } = useChat(
    user?.user_id || '',
    user?.persona || '',
    currentSessionId || ''
  );

  useEffect(() => {
    const storedUser = localStorage.getItem('user');
    if (!storedUser) {
      router.push('/');
      return;
    }

    const parsedUser: User = JSON.parse(storedUser);
    setUser(parsedUser);

    if (parsedUser.session_id) {
      setCurrentSessionId(parsedUser.session_id);
    }
  }, [router, setCurrentSessionId]);

  useEffect(() => {
    if (currentSessionId) {
      clearMessages();
      loadMessages();
    }
  }, [currentSessionId, loadMessages, clearMessages]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleNewChat = async () => {
    const newSession = await createSession();
    if (newSession) {
      clearMessages();
    }
  };

  const handleSessionSelect = (sessionId: string) => {
    setCurrentSessionId(sessionId);
  };

  const handleArchiveSession = async (sessionId: string) => {
    await archiveSession(sessionId);
  };

  const handleLogout = async () => {
    await authApi.logout();
    localStorage.removeItem('user');
    router.push('/');
  };

  if (!user) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-white">Loading...</div>
      </div>
    );
  }

  return (
    <div className="flex h-screen">
      <ChatSidebar
        user={user}
        sessions={sessions}
        currentSessionId={currentSessionId}
        onSessionSelect={handleSessionSelect}
        onNewChat={handleNewChat}
        onArchiveSession={handleArchiveSession}
        onLogout={handleLogout}
      />

      <div className="flex-1 flex flex-col">
        <div className="flex-1 overflow-y-auto p-6">
          <div className="max-w-4xl mx-auto">
            {messages.length === 0 ? (
              <div className="text-center py-12">
                <h2 className="text-3xl font-bold text-white mb-4">Welcome</h2>
                <p className="text-gray-400 mb-8">
                  Get answers about product information, specifications, applications, pricing,
                  and warranty details.
                </p>
                <div className="flex flex-wrap gap-3 justify-center">
                  <div className="bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-gray-300 text-sm">
                    "What products does Acme Paints offer?"
                  </div>
                  <div className="bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 text-gray-300 text-sm">
                    "Tell me about Calista Ever Clear"
                  </div>
                </div>
              </div>
            ) : (
              <>
                {messages.map((message, idx) => (
                  <ChatMessage
                    key={idx}
                    message={message}
                    onFeedbackUpdate={loadMessages}
                  />
                ))}
                {isLoading && (
                  <div className="flex items-center gap-3 p-4 bg-gray-800/50 border border-gray-700/50 rounded-lg mr-12">
                    <div className="w-8 h-8 rounded-full bg-gray-700 flex items-center justify-center flex-shrink-0">
                      🤖
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 bg-purple-500 rounded-full animate-pulse"></div>
                      <div
                        className="w-2 h-2 bg-purple-500 rounded-full animate-pulse"
                        style={{ animationDelay: '0.2s' }}
                      ></div>
                      <div
                        className="w-2 h-2 bg-purple-500 rounded-full animate-pulse"
                        style={{ animationDelay: '0.4s' }}
                      ></div>
                      <span className="text-gray-400 ml-2">
                        Searching knowledge base and generating response...
                      </span>
                    </div>
                  </div>
                )}
                <div ref={messagesEndRef} />
              </>
            )}
          </div>
        </div>

        <ChatInput onSend={sendMessage} disabled={isLoading} />
      </div>
    </div>
  );
}
