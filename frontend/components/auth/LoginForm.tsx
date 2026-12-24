'use client';

import { useState } from 'react';
import { authApi } from '@/lib/api';
import type { User } from '@/lib/types';

interface LoginFormProps {
  onLogin: (user: User) => void;
}

export default function LoginForm({ onLogin }: LoginFormProps) {
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleLogin = async (persona: 'dealer' | 'internal') => {
    setIsLoading(true);
    setError(null);

    try {
      const email = persona === 'dealer' ? 'user@example.com' : 'user@example.com';
      const user = await authApi.login(email, persona);
      onLogin(user);
    } catch (err) {
      setError('Login failed. Please try again.');
      console.error(err);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-gray-900 to-gray-800">
      <div className="max-w-md w-full px-6">
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-white mb-2">
            Acme Paints Product Assistant
          </h1>
          <p className="text-gray-400 text-lg">Select your access level to continue</p>
        </div>

        {error && (
          <div className="mb-4 p-3 bg-red-500/10 border border-red-500 rounded-lg text-red-500 text-sm">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <button
            onClick={() => handleLogin('dealer')}
            disabled={isLoading}
            className="p-6 bg-gradient-to-br from-purple-600 to-purple-700 hover:from-purple-500 hover:to-purple-600 text-white rounded-xl transition-all duration-200 disabled:opacity-50 disabled:cursor-not-allowed shadow-lg hover:shadow-xl transform hover:-translate-y-1"
          >
            <div className="text-xl font-semibold mb-2">Dealer Access</div>
            <div className="text-sm text-purple-200">Product info & specifications</div>
          </button>

          <button
            onClick={() => handleLogin('internal')}
            disabled={isLoading}
            className="p-6 bg-gradient-to-br from-green-600 to-green-700 hover:from-green-500 hover:to-green-600 text-white rounded-xl transition-all duration-200 disabled:opacity-50 disabled:cursor-not-allowed shadow-lg hover:shadow-xl transform hover:-translate-y-1"
          >
            <div className="text-xl font-semibold mb-2">Internal Access</div>
            <div className="text-sm text-green-200">Full access including pricing</div>
          </button>
        </div>

        <p className="text-center text-gray-500 text-sm mt-8">
          Dealer access is limited to public product information. Internal users can access
          confidential pricing data.
        </p>
      </div>
    </div>
  );
}
