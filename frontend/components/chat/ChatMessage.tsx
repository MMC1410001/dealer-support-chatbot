'use client';

import { useState } from 'react';
import { feedbackApi } from '@/lib/api';
import type { Message } from '@/lib/types';

interface ChatMessageProps {
  message: Message;
  onFeedbackUpdate?: () => void;
}

export default function ChatMessage({ message, onFeedbackUpdate }: ChatMessageProps) {
  const [feedbackRating, setFeedbackRating] = useState<string | undefined>(
    message.metadata?.feedback_rating
  );

  const handleFeedback = async (rating: 'helpful' | 'not_helpful') => {
    if (!message.message_id || feedbackRating) return;

    try {
      await feedbackApi.submitFeedback(message.message_id, rating);
      setFeedbackRating(rating);
      onFeedbackUpdate?.();
    } catch (err) {
      console.error('Failed to submit feedback:', err);
    }
  };

  return (
    <div
      className={`mb-4 p-4 rounded-lg ${
        message.role === 'user'
          ? 'bg-gradient-to-r from-purple-600/20 to-purple-700/20 border border-purple-500/30 ml-12'
          : 'bg-gray-800/50 border border-gray-700/50 mr-12'
      }`}
    >
      <div className="flex items-start gap-3">
        <div
          className={`w-8 h-8 rounded-full flex items-center justify-center flex-shrink-0 ${
            message.role === 'user' ? 'bg-purple-600' : 'bg-gray-700'
          }`}
        >
          {message.role === 'user' ? '👤' : '🤖'}
        </div>
        <div className="flex-1">
          <div className="text-white whitespace-pre-wrap">{message.content}</div>

          {message.role === 'assistant' && message.citations && message.citations.length > 0 && (
            <details className="mt-3">
              <summary className="cursor-pointer text-sm text-gray-400 hover:text-gray-300">
                View sources ({message.citations.length})
              </summary>
              <ul className="mt-2 space-y-1 text-sm text-gray-400">
                {message.citations.map((citation, idx) => (
                  <li key={idx} className="ml-4">
                    • {citation}
                  </li>
                ))}
              </ul>
            </details>
          )}

          {message.role === 'assistant' && message.message_id && (
            <div className="flex gap-2 mt-3">
              <button
                onClick={() => handleFeedback('helpful')}
                disabled={!!feedbackRating}
                className={`px-3 py-1 text-sm rounded-lg transition-colors ${
                  feedbackRating === 'helpful'
                    ? 'bg-green-600 text-white'
                    : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
                } disabled:opacity-50 disabled:cursor-not-allowed`}
              >
                {feedbackRating === 'helpful' ? '✓ 👍' : '👍'}
              </button>
              <button
                onClick={() => handleFeedback('not_helpful')}
                disabled={!!feedbackRating}
                className={`px-3 py-1 text-sm rounded-lg transition-colors ${
                  feedbackRating === 'not_helpful'
                    ? 'bg-red-600 text-white'
                    : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
                } disabled:opacity-50 disabled:cursor-not-allowed`}
              >
                {feedbackRating === 'not_helpful' ? '✓ 👎' : '👎'}
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
