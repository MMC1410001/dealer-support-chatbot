import { useState, useCallback } from 'react';
import { chatApi } from '@/lib/api';
import type { Message, QueryResponse } from '@/lib/types';

export function useChat(userId: string, persona: string, sessionId: string) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadMessages = useCallback(async () => {
    if (!sessionId) return;

    try {
      const msgs = await chatApi.getSessionMessages(sessionId);
      setMessages(msgs);
    } catch (err) {
      setError('Failed to load messages');
      console.error(err);
    }
  }, [sessionId]);

  const sendMessage = useCallback(
    async (query: string) => {
      if (!query.trim() || !sessionId) return;

      const userMessage: Message = {
        role: 'user',
        content: query,
      };

      setMessages((prev) => [...prev, userMessage]);
      setIsLoading(true);
      setError(null);

      try {
        const response: QueryResponse = await chatApi.processQuery(
          query,
          sessionId,
          userId,
          persona
        );

        const assistantMessage: Message = {
          role: 'assistant',
          content: response.response,
          message_id: response.message_id || undefined,
          citations: response.citations,
          metadata: response.metadata,
        };

        setMessages((prev) => [...prev, assistantMessage]);
      } catch (err) {
        setError('Failed to send message');
        console.error(err);
        setMessages((prev) => prev.slice(0, -1));
      } finally {
        setIsLoading(false);
      }
    },
    [sessionId, userId, persona]
  );

  const clearMessages = useCallback(() => {
    setMessages([]);
  }, []);

  return {
    messages,
    isLoading,
    error,
    sendMessage,
    loadMessages,
    clearMessages,
  };
}
