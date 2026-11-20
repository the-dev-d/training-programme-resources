import { fail, redirect } from '@sveltejs/kit';
import { env } from '$env/dynamic/private';

// Server-side only: the browser never talks to the backend directly.
const API = env.BACKEND_URL ?? 'http://localhost:4000';

export function load({ cookies }) {
  if (cookies.get('session')) redirect(303, '/dashboard');
}

async function authenticate(path, { request, cookies }) {
  const data = await request.formData();
  const username = String(data.get('username') ?? '').trim();
  const password = String(data.get('password') ?? '');
  if (!username || !password) return fail(400, { username, error: 'Username and password are required' });

  let res;
  try {
    res = await fetch(`${API}/auth/${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ username, password })
    });
  } catch {
    return fail(502, { username, error: 'Backend is unreachable' });
  }

  const body = await res.json().catch(() => ({}));
  if (!res.ok) return fail(res.status, { username, error: body.message ?? 'Something went wrong' });

  cookies.set('session', body.token, {
    path: '/',
    httpOnly: true,
    sameSite: 'lax',
    secure: false, // demo runs over plain http
    maxAge: 60 * 60
  });
  redirect(303, '/dashboard');
}

export const actions = {
  login: (event) => authenticate('login', event),
  register: (event) => authenticate('register', event)
};
