'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import LoginForm from '@/components/auth/LoginForm';
import type { User } from '@/lib/types';

export default function Home() {
  const router = useRouter();

  const handleLogin = (user: User) => {
    localStorage.setItem('user', JSON.stringify(user));
    router.push('/chat');
  };

  return <LoginForm onLogin={handleLogin} />;
}
