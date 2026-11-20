import { redirect } from '@sveltejs/kit';
import { env } from '$env/dynamic/private';

const API = env.BACKEND_URL ?? 'http://localhost:4000';

export async function load({ cookies }) {
  const token = cookies.get('session');
  if (!token) redirect(303, '/');

  const res = await fetch(`${API}/quote`, { headers: { authorization: `Bearer ${token}` } }).catch(() => null);
  if (!res) return { error: 'Backend is unreachable' };

  if (res.status === 401) {
    cookies.delete('session', { path: '/' });
    redirect(303, '/');
  }
  if (!res.ok) return { error: `Backend error (${res.status})` };

  return await res.json(); // { user, quote, quoteError, backend }
}

export const actions = {
  logout: ({ cookies }) => {
    cookies.delete('session', { path: '/' });
    redirect(303, '/');
  }
};
